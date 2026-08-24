from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import CONFIG, ENTITY_FIELDS, fixed_seeds, load_modeling_set, require_cuda, select_threshold, split_frames, startup, write_json, write_yaml
from model_utils import get_prob, maybe_catboost, maybe_lightgbm, structured_preprocessor


def _load_ea_fusionnet_module():
    path = Path(__file__).parent / "06_ea_fusionnet.py"
    spec = importlib.util.spec_from_file_location("ea_fusionnet_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tune_imbalance_handling(train, val) -> dict:
    """experiments/outline.md 3.6: no-resampling-unweighted vs. class-weighting, decided
    empirically on B1's logistic-regression candidate (fixed C=1.0, reference setting) rather
    than assumed. Oversampling was dropped from consideration per the design review; only
    these two conditions are compared. The winner is applied to every B1 candidate."""
    y_train = train["is_fatal"].to_numpy()
    y_val = val["is_fatal"].to_numpy()
    scores = {}
    for label, weight in [("unweighted", None), ("class_weighted", "balanced")]:
        pipe = Pipeline([("prep", structured_preprocessor()), ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight=weight, solver="saga", n_jobs=-1))])
        pipe.fit(train, y_train)
        _, metrics = select_threshold(y_val, get_prob(pipe, val))
        scores[label] = metrics["macro_f1"]
    winner = max(scores, key=scores.get)
    return {"scores": scores, "winner": winner}


def tune_b1(train, val, class_weighted: bool) -> dict:
    """D15: an actual fixed grid search per B1 candidate, selected by validation Macro F1,
    not a manually chosen default. Grids match experiments/config/tuning_budgets.yaml. The
    imbalance-handling decision from tune_imbalance_handling() is applied uniformly here."""
    y_train = train["is_fatal"].to_numpy()
    y_val = val["is_fatal"].to_numpy()
    results = {}
    lr_weight = "balanced" if class_weighted else None

    best = None
    for C in [0.1, 1.0, 10.0]:
        pipe = Pipeline([("prep", structured_preprocessor()), ("clf", LogisticRegression(C=C, max_iter=2000, class_weight=lr_weight, solver="saga", n_jobs=-1))])
        pipe.fit(train, y_train)
        _, metrics = select_threshold(y_val, get_prob(pipe, val))
        if best is None or metrics["macro_f1"] > best["validation_macro_f1"]:
            best = {"C": C, "validation_macro_f1": metrics["macro_f1"]}
    results["logistic_regression"] = best

    LGBM = maybe_lightgbm()
    if LGBM:
        best = None
        for num_leaves in [31, 63]:
            clf = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=num_leaves, class_weight=lr_weight, random_state=1729, verbose=-1)
            pipe = Pipeline([("prep", structured_preprocessor()), ("clf", clf)])
            pipe.fit(train, y_train)
            _, metrics = select_threshold(y_val, get_prob(pipe, val))
            if best is None or metrics["macro_f1"] > best["validation_macro_f1"]:
                best = {"num_leaves": num_leaves, "validation_macro_f1": metrics["macro_f1"]}
        results["lightgbm"] = best

    CatBoost = maybe_catboost()
    if CatBoost:
        cat_weight = "Balanced" if class_weighted else None
        best = None
        for depth in [4, 6]:
            clf = CatBoost(iterations=800, learning_rate=0.03, depth=depth, loss_function="Logloss", auto_class_weights=cat_weight, random_seed=1729, verbose=0)
            pipe = Pipeline([("prep", structured_preprocessor()), ("clf", clf)])
            pipe.fit(train, y_train)
            _, metrics = select_threshold(y_val, get_prob(pipe, val))
            if best is None or metrics["macro_f1"] > best["validation_macro_f1"]:
                best = {"depth": depth, "validation_macro_f1": metrics["macro_f1"]}
        results["catboost"] = best

    return results


def tune_ea_fusionnet(ea, n_trials: int = 12, seed: int = 1729) -> dict:
    """D15: a fixed-budget random search over EA-FusionNet's shared hyperparameters, tuned
    once on the A4 architecture and frozen across every ablation variant (A1-A5). Each trial
    trains a single-seed A4 model; the winner is selected by validation Macro F1."""
    require_cuda()
    rng = np.random.default_rng(seed)
    space = {
        "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "hidden_width": [64, 128, 256],
        "dropout": [0.1, 0.2, 0.25, 0.3, 0.4],
        "embedding_dim": [8, 16, 32],
        "batch_size": [128, 256],
    }
    keys = list(space)
    all_combos = list(itertools.product(*space.values()))
    rng.shuffle(all_combos)
    trials = all_combos[:n_trials]

    df = ea.load_modeling_set()
    train, val, test = ea.split_frames(df)
    xs_train, xs_val, xs_test = ea.dense_features(train, val, test, include_entity_frequency=False)
    maps = ea.entity_vocab_maps()
    vocab_sizes = ea.entity_vocab_sizes(maps)
    ent_train = ea.entity_index_array(train, maps)
    ent_val = ea.entity_index_array(val, maps)
    xt_train, xt_val, xt_test = ea.cached_text_embeddings(train, val, test)
    device = torch.device("cuda")

    y_train = train["is_fatal"].to_numpy().astype("float32")
    y_val = val["is_fatal"].to_numpy()

    best = None
    trial_log = []
    for combo in trials:
        params = dict(zip(keys, combo))
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ea.FusionNet(
            xs_train.shape[1], ENTITY_FIELDS, vocab_sizes, params["embedding_dim"], xt_train.shape[1],
            "a4", params["hidden_width"], params["dropout"], gated=False,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
        pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        from torch.utils.data import DataLoader, TensorDataset

        ds = TensorDataset(torch.tensor(xs_train), torch.tensor(ent_train), torch.tensor(xt_train), torch.tensor(y_train))
        loader = DataLoader(ds, batch_size=params["batch_size"], shuffle=True)

        best_val_macro, bad, best_state = -1.0, 0, None
        for _ in range(40):  # shorter budget than the final 80-epoch run, tuning only needs relative ranking
            model.train()
            for xb_s, xb_e, xb_t, yb in loader:
                xb_s, xb_e, xb_t, yb = xb_s.to(device), xb_e.to(device), xb_t.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb_s, xb_e, xb_t), yb)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_prob = ea.predict(model, xs_val, ent_val, xt_val)
            _, metrics = select_threshold(y_val, val_prob)
            if metrics["macro_f1"] > best_val_macro:
                best_val_macro = metrics["macro_f1"]
                bad = 0
            else:
                bad += 1
            if bad >= 6:
                break

        trial_log.append({**params, "validation_macro_f1": best_val_macro})
        if best is None or best_val_macro > best["validation_macro_f1"]:
            best = {**params, "validation_macro_f1": best_val_macro}

    return {"winner": best, "trials": trial_log}


def main() -> None:
    startup("Hyperparameter tuning", gpu=True)
    df = load_modeling_set()
    train, val, _ = split_frames(df)

    imbalance = tune_imbalance_handling(train, val)
    b1_tuning = tune_b1(train, val, class_weighted=(imbalance["winner"] == "class_weighted"))
    write_json(CONFIG / "tuning_results.json", {"imbalance_handling": imbalance, "b1": b1_tuning})

    ea = _load_ea_fusionnet_module()
    ea_tuning = tune_ea_fusionnet(ea, n_trials=12, seed=1729)
    winner = ea_tuning["winner"]
    write_yaml(
        CONFIG / "ea_fusionnet_arch.yaml",
        {
            "learning_rate": winner["learning_rate"],
            "optimizer": "adamw",
            "hidden_width": winner["hidden_width"],
            "dropout": winner["dropout"],
            "batch_size": winner["batch_size"],
            "max_epochs": 80,
            "early_stopping_patience": 10,
            "embedding_dim": winner["embedding_dim"],
            "gate_hidden_width": 64,
            "shared_hyperparameters_frozen_from": "A4",
            "tuning_validation_macro_f1": winner["validation_macro_f1"],
        },
    )
    write_json(CONFIG / "tuning_results.json", {"imbalance_handling": imbalance, "b1": b1_tuning, "ea_fusionnet": ea_tuning})

    seeds = fixed_seeds()
    write_yaml(
        CONFIG / "tuning_budgets.yaml",
        {
            "baseline_structured": {"logistic_C": [0.1, 1.0, 10.0], "lightgbm_num_leaves": [31, 63], "catboost_depth": [4, 6]},
            "baseline_text": {"tfidf_max_features": [50000], "sentence_embedding_model": ["sentence-transformers/all-MiniLM-L6-v2"]},
            "ea_fusionnet": {"fixed_budget_trials": 12, "tuned_on": "A4", "search_space": {"learning_rate": [1e-4, 1e-2], "hidden_width": [64, 128, 256], "dropout": [0.1, 0.4], "embedding_dim": [8, 16, 32], "batch_size": [128, 256]}},
        },
    )
    write_json(
        CONFIG / "model_params.json",
        {
            "seeds": seeds,
            "imbalance_handling": imbalance["winner"],
            "imbalance_handling_scores": imbalance["scores"],
            "threshold_grid": {"start": 0.05, "stop": 0.95, "step": 0.01},
        },
    )
    print("Wrote tuned hyperparameters. Imbalance:", imbalance["winner"], "B1:", b1_tuning, "EA-FusionNet winner:", winner)


if __name__ == "__main__":
    main()
