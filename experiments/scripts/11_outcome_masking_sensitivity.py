from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import CONFIG, ENTITY_FIELDS, RESULTS, load_modeling_set, mask_outcome_terms, read_json, read_yaml, require_cuda, split_frames, startup, write_json
from model_utils import evaluate_and_record, maybe_lightgbm, sentence_embeddings, tfidf_logreg_pipeline, tuned_b1_hyperparameters

MASKED_SEED = 1729


def _load_ea_fusionnet_module():
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module_mask", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def masked_b2(train, val, test, tuned: dict) -> dict:
    """D17 part 2: retrains B2's actual empirically-chosen winner (read from
    baseline_b2.json) on masked text, not a fixed candidate. This previously always used the
    TF-IDF+Logistic Regression variant regardless of which B2 candidate had actually won,
    understating the masking-sensitivity evidence once the sentence-embedding+LightGBM
    candidate became the winner."""
    winner = read_json(RESULTS / "baseline_b2.json", {}).get("winner", "b2_tfidf_logistic")
    if winner == "b2_sentence_lightgbm":
        x_train = sentence_embeddings(train["ProbableCause"].astype(str).tolist())
        x_val = sentence_embeddings(val["ProbableCause"].astype(str).tolist())
        x_test = sentence_embeddings(test["ProbableCause"].astype(str).tolist())
        LGBM = maybe_lightgbm()
        clf = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=tuned["lgbm_leaves"], class_weight=tuned["lr_weight"], random_state=1729, verbose=-1)
        clf.fit(x_train, train["is_fatal"])
        val_prob = clf.predict_proba(x_val)[:, 1]
        test_prob = clf.predict_proba(x_test)[:, 1]
    else:
        pipe = tfidf_logreg_pipeline(C=tuned["lr_c"], class_weight=tuned["lr_weight"])
        pipe.fit(train["ProbableCause"], train["is_fatal"])
        val_prob = pipe.predict_proba(val["ProbableCause"])[:, 1]
        test_prob = pipe.predict_proba(test["ProbableCause"])[:, 1]
    return evaluate_and_record(f"{winner}_masked", val, test, val_prob, test_prob)


def masked_proposed_a2(ea, train, val, test, seed: int = MASKED_SEED) -> dict:
    """D17 part 2: repeats the proposed model's own A2 (text-only) branch on outcome-term
    masked ProbableCause text, mirroring masked_b2 above and 06_ea_fusionnet.py's train_one(),
    but with fresh (masked-text) sentence embeddings computed directly rather than reused from
    the unmasked cache. Single seed only, since this is a sensitivity check, not the 5-seed
    final-model protocol."""
    require_cuda()
    device = torch.device("cuda")
    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})

    xt_train = sentence_embeddings(train["ProbableCause"].astype(str).tolist()).astype("float32")
    xt_val = sentence_embeddings(val["ProbableCause"].astype(str).tolist()).astype("float32")
    xt_test = sentence_embeddings(test["ProbableCause"].astype(str).tolist()).astype("float32")

    xs_train, xs_val, xs_test = ea.dense_features(train, val, test, include_entity_frequency=False)
    maps = ea.entity_vocab_maps()
    vocab_sizes = ea.entity_vocab_sizes(maps)
    ent_train = ea.entity_index_array(train, maps)
    ent_val = ea.entity_index_array(val, maps)
    ent_test = ea.entity_index_array(test, maps)

    torch.manual_seed(seed)
    np.random.seed(seed)
    embedding_dim = int(arch.get("embedding_dim", 16))
    model = ea.FusionNet(
        xs_train.shape[1], ENTITY_FIELDS, vocab_sizes, embedding_dim, xt_train.shape[1],
        "a2", int(arch.get("hidden_width", 128)), float(arch.get("dropout", 0.25)), gated=False,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(arch.get("learning_rate", 0.001)))
    y_train = train["is_fatal"].to_numpy().astype("float32")
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    from torch.utils.data import DataLoader, TensorDataset

    ds = TensorDataset(torch.tensor(xs_train), torch.tensor(ent_train), torch.tensor(xt_train), torch.tensor(y_train))
    loader = DataLoader(ds, batch_size=int(arch.get("batch_size", 256)), shuffle=True)

    best_state, best_val, bad = None, -1.0, 0
    for _ in range(int(arch.get("max_epochs", 80))):
        model.train()
        for xb_s, xb_e, xb_t, yb in loader:
            xb_s, xb_e, xb_t, yb = xb_s.to(device), xb_e.to(device), xb_t.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb_s, xb_e, xb_t), yb)
            loss.backward()
            opt.step()
        model.eval()
        val_prob = ea.predict(model, xs_val, ent_val, xt_val)
        result = evaluate_and_record(f"ea_a2_masked_seed{seed}", val, test, val_prob, ea.predict(model, xs_test, ent_test, xt_test))
        macro = result["validation"]["macro_f1"]
        if macro > best_val:
            best_val = macro
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= int(arch.get("early_stopping_patience", 10)):
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    val_prob = ea.predict(model, xs_val, ent_val, xt_val)
    test_prob = ea.predict(model, xs_test, ent_test, xt_test)
    return evaluate_and_record(f"ea_a2_masked_seed{seed}", val, test, val_prob, test_prob)


def main() -> None:
    startup("Outcome masking sensitivity", gpu=True)
    tuned = tuned_b1_hyperparameters()
    df = load_modeling_set()
    df = df.copy()
    df["ProbableCause"] = mask_outcome_terms(df["ProbableCause"])
    train, val, test = split_frames(df)

    b2_result = masked_b2(train, val, test, tuned)

    ea = _load_ea_fusionnet_module()
    a2_result = masked_proposed_a2(ea, train, val, test)

    unmasked_path = RESULTS / "ea_fusionnet_ablations.csv"
    unmasked_test_macro_f1 = None
    drop = None
    if unmasked_path.exists():
        unmasked = pd.read_csv(unmasked_path)
        match = unmasked.loc[unmasked["model"] == f"ea_a2_seed{MASKED_SEED}", "test_macro_f1"]
        if len(match):
            unmasked_test_macro_f1 = float(match.iloc[0])
            drop = unmasked_test_macro_f1 - a2_result["test"]["macro_f1"]

    write_json(
        RESULTS / "outcome_masking_sensitivity.json",
        {
            "masked_b2": b2_result,
            "proposed_text_branch": {
                "masked": a2_result,
                "unmasked_test_macro_f1": unmasked_test_macro_f1,
                "macro_f1_drop_from_masking": drop,
            },
        },
    )
    print("Wrote", RESULTS / "outcome_masking_sensitivity.json")


if __name__ == "__main__":
    main()
