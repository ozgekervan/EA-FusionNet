from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from common import CONFIG, ENTITY_FIELDS, RESULTS, load_modeling_set, read_json, read_yaml, require_cuda, startup, write_json
from model_utils import maybe_catboost, maybe_lightgbm, sentence_embeddings, structured_preprocessor, tuned_b1_hyperparameters

N_FOLDS = 5
CV_SEED = 1729

# D22 fold-local CV is a stability/consistency check across models, not the headline metric
# pipeline (that uses D20's tuned decision threshold via common.select_threshold). Every model
# here is scored at the classifier's native 0.5 probability cutoff instead, since there is no
# further held-out partition inside a fold to tune a threshold without leaking onto the same
# fold used for evaluation. The simplification is applied uniformly, so fold-to-fold and
# model-to-model comparisons within this table remain valid; only their absolute values are
# not directly comparable to the threshold-tuned test-set metrics reported elsewhere.


def _load_ea_fusionnet_module():
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module_cv", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def build_b1_classifier(name: str, tuned: dict):
    if name == "b1_logistic_regression":
        return LogisticRegression(C=tuned["lr_c"], max_iter=2000, class_weight=tuned["lr_weight"], solver="saga", n_jobs=-1)
    if name == "b1_lightgbm":
        LGBM = maybe_lightgbm()
        return LGBM(n_estimators=600, learning_rate=0.03, num_leaves=tuned["lgbm_leaves"], class_weight=tuned["lr_weight"], random_state=1729, verbose=-1)
    if name == "b1_catboost":
        CatBoost = maybe_catboost()
        return CatBoost(iterations=800, learning_rate=0.03, depth=tuned["cat_depth"], loss_function="Logloss", auto_class_weights=tuned["cat_weight"], random_seed=1729, verbose=0)
    raise ValueError(f"Unknown B1 candidate: {name}")


def cv_b1(dev: pd.DataFrame, y: np.ndarray, tuned: dict) -> list[dict]:
    winner = read_json(RESULTS / "baseline_b1.json", {}).get("winner", "b1_logistic_regression")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(dev, y)):
        # structured_preprocessor() consumes the entity_frequency columns already baked into
        # modeling_set.parquet from the single global train split; recompute them fold-locally
        # here (D22) so B1's CV does not leak validation-fold composition through those columns.
        train_fold, val_fold = fold_local_entity_freq(dev.iloc[tr], dev.iloc[va], ENTITY_FIELDS)
        clf = build_b1_classifier(winner, tuned)
        pipe = Pipeline([("prep", structured_preprocessor()), ("clf", clf)])
        pipe.fit(train_fold, y[tr])
        pred = pipe.predict(val_fold)
        rows.append({"fold": fold, "model": f"{winner}_foldlocal", "macro_f1": macro_f1(y[va], pred)})
    return rows


def cv_b2(dev: pd.DataFrame, y: np.ndarray, tuned: dict, sentence_emb: np.ndarray) -> list[dict]:
    winner = read_json(RESULTS / "baseline_b2.json", {}).get("winner", "b2_tfidf_logistic")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(dev, y)):
        if winner == "b2_tfidf_logistic":
            pipe = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)),
                    ("clf", LogisticRegression(C=tuned["lr_c"], max_iter=2000, class_weight=tuned["lr_weight"], solver="saga", n_jobs=-1)),
                ]
            )
            pipe.fit(dev["ProbableCause"].astype(str).iloc[tr], y[tr])
            pred = pipe.predict(dev["ProbableCause"].astype(str).iloc[va])
        else:  # b2_sentence_lightgbm; sentence embeddings are a frozen pretrained encoder, no fold-fit needed
            LGBM = maybe_lightgbm()
            clf = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=tuned["lgbm_leaves"], class_weight=tuned["lr_weight"], random_state=1729, verbose=-1)
            clf.fit(sentence_emb[tr], y[tr])
            pred = clf.predict(sentence_emb[va])
        rows.append({"fold": fold, "model": f"{winner}_foldlocal", "macro_f1": macro_f1(y[va], pred)})
    return rows


def cv_b3(dev: pd.DataFrame, y: np.ndarray, tuned: dict, sentence_emb: np.ndarray) -> list[dict]:
    winner = read_json(RESULTS / "baseline_b3.json", {}).get("winner", "b3_structured_tfidf_logistic")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(dev, y)):
        train_fold, val_fold = fold_local_entity_freq(dev.iloc[tr], dev.iloc[va], ENTITY_FIELDS)
        prep = structured_preprocessor()
        x_train_s = prep.fit_transform(train_fold)
        x_val_s = prep.transform(val_fold)
        if winner == "b3_structured_tfidf_logistic":
            from scipy.sparse import hstack

            tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)
            x_train_t = tfidf.fit_transform(train_fold["ProbableCause"].astype(str))
            x_val_t = tfidf.transform(val_fold["ProbableCause"].astype(str))
            clf = LogisticRegression(C=tuned["lr_c"], max_iter=2000, class_weight=tuned["lr_weight"], solver="saga", n_jobs=-1)
            clf.fit(hstack([x_train_s, x_train_t]), y[tr])
            pred = clf.predict(hstack([x_val_s, x_val_t]))
        else:  # b3_structured_sentence_lightgbm
            x_train_e = sentence_emb[tr]
            x_val_e = sentence_emb[va]
            x_train_dense = np.hstack([x_train_s.toarray() if hasattr(x_train_s, "toarray") else x_train_s, x_train_e])
            x_val_dense = np.hstack([x_val_s.toarray() if hasattr(x_val_s, "toarray") else x_val_s, x_val_e])
            LGBM = maybe_lightgbm()
            clf = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=tuned["lgbm_leaves"], class_weight=tuned["lr_weight"], random_state=1729, verbose=-1)
            clf.fit(x_train_dense, y[tr])
            pred = clf.predict(x_val_dense)
        rows.append({"fold": fold, "model": f"{winner}_foldlocal", "macro_f1": macro_f1(y[va], pred)})
    return rows


def fold_local_entity_maps(train_fold: pd.DataFrame, fields: list[str]) -> dict[str, dict[str, int]]:
    """Index 0 reserved for anything absent from this fold's training partition (mirrors
    06_ea_fusionnet.py's global entity_vocab_maps, but fit fold-locally per D22 instead of
    reading the pre-registered global vocab)."""
    maps = {}
    for field in fields:
        categories = sorted(train_fold[field].astype(str).unique().tolist())
        maps[field] = {cat: i + 1 for i, cat in enumerate(categories)}
    return maps


def fold_local_entity_index_array(df_fold: pd.DataFrame, maps: dict[str, dict[str, int]], fields: list[str]) -> np.ndarray:
    columns = []
    for field in fields:
        mapping = maps[field]
        columns.append(df_fold[field].astype(str).map(lambda v: mapping.get(v, 0)).to_numpy().astype("int64"))
    return np.stack(columns, axis=1)


def fold_local_entity_freq(train_fold: pd.DataFrame, val_fold: pd.DataFrame, fields: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A3 uses frequency-encoded entity fields (D4, matches B1). Fold-local CV must recompute
    these frequencies from the fold's training partition only, since the precomputed
    `{field}_freq` columns in modeling_set.parquet were fit on the single global train split
    and would leak validation-fold composition into A3's fold estimates otherwise."""
    train_fold = train_fold.copy()
    val_fold = val_fold.copy()
    for field in fields:
        counts = train_fold[field].value_counts()
        total = float(counts.sum())
        freq_map = {k: float(v / total) for k, v in counts.items()}
        train_fold[f"{field}_freq"] = train_fold[field].map(freq_map).fillna(0.0)
        val_fold[f"{field}_freq"] = val_fold[field].map(freq_map).fillna(0.0)
    return train_fold, val_fold


def cv_ea_fusionnet(ea, dev: pd.DataFrame, y: np.ndarray, modes: list[str], xt_dev: np.ndarray, arch: dict, seed: int = CV_SEED) -> list[dict]:
    require_cuda()
    device = torch.device("cuda")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    rows = []
    embedding_dim = int(arch.get("embedding_dim", 16))
    hidden = int(arch.get("hidden_width", 128))
    dropout = float(arch.get("dropout", 0.25))
    batch_size = int(arch.get("batch_size", 256))
    lr = float(arch.get("learning_rate", 0.001))
    max_epochs = int(arch.get("max_epochs", 80))
    patience = int(arch.get("early_stopping_patience", 10))

    for mode in modes:
        gated = mode == "a5"
        include_freq = mode == "a3"
        for fold, (tr, va) in enumerate(skf.split(dev, y)):
            train_fold, val_fold = dev.iloc[tr].reset_index(drop=True), dev.iloc[va].reset_index(drop=True)
            if include_freq:
                train_fold, val_fold = fold_local_entity_freq(train_fold, val_fold, ENTITY_FIELDS)
            xs_train, xs_val, _ = ea.dense_features(train_fold, val_fold, val_fold, include_entity_frequency=include_freq)
            maps = fold_local_entity_maps(train_fold, ENTITY_FIELDS)
            vocab_sizes = {f: len(m) + 1 for f, m in maps.items()}
            ent_train = fold_local_entity_index_array(train_fold, maps, ENTITY_FIELDS)
            ent_val = fold_local_entity_index_array(val_fold, maps, ENTITY_FIELDS)
            xt_train, xt_val = xt_dev[tr], xt_dev[va]

            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ea.FusionNet(xs_train.shape[1], ENTITY_FIELDS, vocab_sizes, embedding_dim, xt_train.shape[1], mode, hidden, dropout, gated=gated).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr)
            y_train_fold = y[tr].astype("float32")
            pos_weight = torch.tensor([(len(y_train_fold) - y_train_fold.sum()) / max(y_train_fold.sum(), 1)], device=device)
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            from torch.utils.data import DataLoader, TensorDataset

            ds = TensorDataset(torch.tensor(xs_train), torch.tensor(ent_train), torch.tensor(xt_train), torch.tensor(y_train_fold))
            loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

            best_macro, bad, best_state = -1.0, 0, None
            for _ in range(max_epochs):
                model.train()
                for xb_s, xb_e, xb_t, yb in loader:
                    xb_s, xb_e, xb_t, yb = xb_s.to(device), xb_e.to(device), xb_t.to(device), yb.to(device)
                    opt.zero_grad()
                    loss = loss_fn(model(xb_s, xb_e, xb_t), yb)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    val_pred = ea.predict(model, xs_val, ent_val, xt_val)
                pred_label = (val_pred >= 0.5).astype(int)
                current = macro_f1(y[va], pred_label)
                if current > best_macro:
                    best_macro = current
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                if bad >= patience:
                    break
            if best_state:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                val_pred = ea.predict(model, xs_val, ent_val, xt_val)
            pred_label = (val_pred >= 0.5).astype(int)
            rows.append({"fold": fold, "model": f"ea_{mode}_foldlocal", "macro_f1": macro_f1(y[va], pred_label)})
            print(f"  ea_{mode} fold {fold}: macro_f1={rows[-1]['macro_f1']:.4f}")
    return rows


def main() -> None:
    startup("Fold-local CV protocol (D22)", gpu=True)
    df = load_modeling_set()
    dev = df[df["split"].isin(["train", "validation"])].reset_index(drop=True).copy()
    y = dev["is_fatal"].to_numpy()
    tuned = tuned_b1_hyperparameters()

    sentence_emb = sentence_embeddings(dev["ProbableCause"].astype(str).tolist())

    rows = []
    rows += cv_b1(dev, y, tuned)
    rows += cv_b2(dev, y, tuned, sentence_emb)
    rows += cv_b3(dev, y, tuned, sentence_emb)

    ea = _load_ea_fusionnet_module()
    arch = read_yaml(CONFIG / "ea_fusionnet_arch.yaml", {})
    # Reuse the sentence embeddings already computed for B2/B3 CV above (same encoder, same
    # `dev` rows/order) rather than ea.cached_text_embeddings, which would incorrectly return
    # the full pipeline's train/val/test-keyed cache file for these fold-local `dev` rows.
    xt_dev = sentence_emb.astype("float32")
    rows += cv_ea_fusionnet(ea, dev, y, ["a1", "a2", "a3", "a4", "a5"], xt_dev, arch)

    pd.DataFrame(rows).to_csv(RESULTS / "cv_results.csv", index=False)
    print("Wrote", RESULTS / "cv_results.csv")


if __name__ == "__main__":
    main()
