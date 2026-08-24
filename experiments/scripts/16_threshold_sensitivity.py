from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    CONFIG,
    DATA_PATH,
    ENTITY_FIELDS,
    LOW_CARD_FIELDS,
    MULTIVALUE_PRONE_FIELDS,
    RESULTS,
    add_date_features,
    build_cohort,
    clean_string_series,
    load_split_indices,
    normalize_amateur_built,
    read_raw,
    read_yaml,
    require_cuda,
    resolve_multivalue_category,
    startup,
)
from model_utils import evaluate_and_record

LOCKED_DEFAULT_THRESHOLD = 10
SENSITIVITY_THRESHOLDS = [5, 20, 50]
SENSITIVITY_SEED = 1729  # matches the primary comparison's pre-registered seed, D11/D23


def _load_ea_fusionnet_module():
    """Dynamic import: script filenames starting with a digit are not valid Python module
    names, so 06_ea_fusionnet.py cannot be imported with a normal `import` statement. This
    reuses its FusionNet/EntityEmbeddingBranch/dense_features/cached_text_embeddings/predict
    definitions rather than duplicating them, so the sensitivity run trains the exact same
    architecture as the locked-default run."""
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rebuild_cohort_before_unk_substitution() -> pd.DataFrame:
    """Reproduces 02_data_prep.py's row construction exactly, up to but not including the
    threshold-10 UNK substitution, so entity fields with a training count below 10 (which
    the locked default pipeline already collapsed to "UNK" in modeling_set.parquet) are
    still available in their original form for testing a lower threshold (5)."""
    raw = read_raw(DATA_PATH)
    df = build_cohort(raw)
    df = add_date_features(df)
    for field in ENTITY_FIELDS + LOW_CARD_FIELDS:
        if field not in df.columns:
            continue
        if field in MULTIVALUE_PRONE_FIELDS:
            df[field] = resolve_multivalue_category(df[field]).replace("", "MISSING")
        else:
            df[field] = clean_string_series(df[field]).replace("", "MISSING")
    df["AmateurBuilt"] = normalize_amateur_built(df["AmateurBuilt"])
    df = df.reset_index(drop=False).rename(columns={"index": "raw_row_index"})
    return df


def category_vocab_at_threshold(train: pd.DataFrame, fields: list[str], threshold: int) -> dict[str, dict[str, int]]:
    vocabs = {}
    for field in fields:
        counts = train[field].value_counts()
        keep = counts[counts >= threshold].index.tolist()
        vocabs[field] = {v: int(counts[v]) for v in keep}
    return vocabs


def entity_maps_from_vocab(vocab: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    maps = {}
    for field in ENTITY_FIELDS:
        categories = sorted(vocab.get(field, {}).keys())
        maps[field] = {cat: i + 1 for i, cat in enumerate(categories)}
    return maps


def entity_index_array(df: pd.DataFrame, maps: dict[str, dict[str, int]]) -> np.ndarray:
    columns = []
    for field in ENTITY_FIELDS:
        mapping = maps[field]
        columns.append(df[field].astype(str).map(lambda v: mapping.get(v, 0)).to_numpy().astype("int64"))
    return np.stack(columns, axis=1)


def selected_mode(ablation_path) -> tuple[str, bool]:
    """Determines which ablation variant was actually promoted to final model (D13): the one
    extended to all 5 seeds (screening seeds plus 5772/8119), rather than assuming A4. Returns
    (mode, gated)."""
    if not ablation_path.exists():
        return "a4", False
    prior = pd.read_csv(ablation_path)
    for mode, gated in [("a5", True), ("a4", False)]:
        has_final_seeds = any(prior["model"].eq(f"ea_{mode}_seed{s}").any() for s in (5772, 8119))
        if has_final_seeds:
            return mode, gated
    return "a4", False


def train_and_evaluate_at_threshold(ea, threshold: int, splits: dict[str, list[int]], mode: str, gated: bool) -> dict:
    require_cuda()
    torch.manual_seed(SENSITIVITY_SEED)
    np.random.seed(SENSITIVITY_SEED)

    raw_df = rebuild_cohort_before_unk_substitution()
    train_raw = raw_df.loc[splits["train"]]
    vocab = category_vocab_at_threshold(train_raw, ENTITY_FIELDS, threshold)
    allowed = {f: set(v) for f, v in vocab.items()}
    for field, allowed_set in allowed.items():
        raw_df[field] = raw_df[field].where(raw_df[field].isin(allowed_set), "UNK")
    maps = entity_maps_from_vocab(vocab)
    vocab_sizes = {f: len(m) + 1 for f, m in maps.items()}

    df = ea.load_modeling_set()
    train, val, test = ea.split_frames(df)
    xs_train, xs_val, xs_test = ea.dense_features(train, val, test, include_entity_frequency=False)
    ent_train = entity_index_array(raw_df.loc[splits["train"]], maps)
    ent_val = entity_index_array(raw_df.loc[splits["validation"]], maps)
    ent_test = entity_index_array(raw_df.loc[splits["test"]], maps)
    xt_train, xt_val, xt_test = ea.cached_text_embeddings(train, val, test)

    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})
    device = torch.device("cuda")
    embedding_dim = int(arch.get("embedding_dim", 16))
    model = ea.FusionNet(
        xs_train.shape[1], ENTITY_FIELDS, vocab_sizes, embedding_dim, xt_train.shape[1],
        mode, int(arch.get("hidden_width", 128)), float(arch.get("dropout", 0.25)), gated=gated,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(arch.get("learning_rate", 0.001)))
    y_train = train["is_fatal"].to_numpy().astype("float32")
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
        val_prob = ea.predict(model, xs_val, ent_val, xt_val)
        _, val_metrics = _quick_threshold_metrics(val["is_fatal"].to_numpy(), val_prob)
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= int(arch.get("early_stopping_patience", 10)):
            break
    if best_state:
        model.load_state_dict(best_state)
    val_prob = ea.predict(model, xs_val, ent_val, xt_val)
    test_prob = ea.predict(model, xs_test, ent_test, xt_test)
    result = evaluate_and_record(f"ea_a4_threshold{threshold}_seed{SENSITIVITY_SEED}", val, test, val_prob, test_prob)
    result["vocab_sizes"] = vocab_sizes
    return result


def _quick_threshold_metrics(y_true, prob):
    from common import select_threshold

    return select_threshold(y_true, prob)


def main() -> None:
    startup("Rare-category threshold sensitivity", gpu=True)
    locked_vocab_path = CONFIG / "entity_vocab.json"
    locked_mtime_before = locked_vocab_path.stat().st_mtime if locked_vocab_path.exists() else None

    ea = _load_ea_fusionnet_module()
    splits = load_split_indices()
    splits = {k: v for k, v in splits.items() if k in {"train", "validation", "test"}}

    ablation_path = RESULTS / "ea_fusionnet_ablations.csv"
    mode, gated = selected_mode(ablation_path)
    print(f"Threshold sensitivity is testing the promoted final model: mode={mode}, gated={gated} (D13 selection).")

    default_row = None
    if ablation_path.exists():
        prior = pd.read_csv(ablation_path)
        match = prior[prior["model"] == f"ea_{mode}_seed{SENSITIVITY_SEED}"]
        if len(match):
            default_row = match.iloc[0].to_dict()

    rows = []
    if default_row is not None:
        rows.append(
            {
                "threshold": LOCKED_DEFAULT_THRESHOLD,
                "status": "locked_default",
                "selected_mode": mode,
                "validation_macro_f1": default_row["validation_macro_f1"],
                "test_macro_f1": default_row["test_macro_f1"],
            }
        )
    for t in SENSITIVITY_THRESHOLDS:
        result = train_and_evaluate_at_threshold(ea, t, splits, mode, gated)
        rows.append(
            {
                "threshold": t,
                "status": "computed",
                "selected_mode": mode,
                "validation_macro_f1": result["validation"]["macro_f1"],
                "test_macro_f1": result["test"]["macro_f1"],
                "vocab_sizes": result["vocab_sizes"],
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "threshold_sensitivity.csv", index=False)

    # Hard guard (D7): this script must never overwrite the locked default vocabulary,
    # regardless of what the sensitivity results show.
    locked_mtime_after = locked_vocab_path.stat().st_mtime if locked_vocab_path.exists() else None
    if locked_mtime_after != locked_mtime_before:
        raise SystemExit("entity_vocab.json was modified during the threshold sensitivity run; this must never happen (D7).")

    print("Wrote", RESULTS / "threshold_sensitivity.csv")
    print(
        "Sensitivity results are descriptive only; the locked default threshold "
        f"({LOCKED_DEFAULT_THRESHOLD}) is not changed regardless of these results (D7)."
    )


if __name__ == "__main__":
    main()
