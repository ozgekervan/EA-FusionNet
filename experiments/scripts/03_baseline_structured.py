from __future__ import annotations

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import CONFIG, MODELS, RESULTS, load_modeling_set, read_json, split_frames, startup, write_json
from model_utils import evaluate_and_record, maybe_catboost, maybe_lightgbm, structured_preprocessor


def main() -> None:
    startup("Structured baselines", gpu=False)
    df = load_modeling_set()
    train, val, test = split_frames(df)
    y_train = train["is_fatal"].to_numpy()

    # D15/3.6: hyperparameters and the class-imbalance handling come from 10_tuning.py's fixed
    # grid search and empirical unweighted-vs-weighted comparison (config/tuning_results.json),
    # not from hand-picked literals. Falls back to the pre-search defaults only if tuning has
    # not been run yet.
    tuning_results = read_json(CONFIG / "tuning_results.json", {})
    tuned = tuning_results.get("b1", {})
    lr_c = tuned.get("logistic_regression", {}).get("C", 1.0)
    lgbm_leaves = tuned.get("lightgbm", {}).get("num_leaves", 31)
    cat_depth = tuned.get("catboost", {}).get("depth", 6)
    class_weighted = tuning_results.get("imbalance_handling", {}).get("winner", "class_weighted") == "class_weighted"
    lr_weight = "balanced" if class_weighted else None
    cat_weight = "Balanced" if class_weighted else None

    candidates = {
        "b1_logistic_regression": LogisticRegression(C=lr_c, max_iter=2000, class_weight=lr_weight, solver="saga", n_jobs=-1),
    }
    LGBM = maybe_lightgbm()
    if LGBM:
        candidates["b1_lightgbm"] = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=lgbm_leaves, class_weight=lr_weight, random_state=1729, verbose=-1)
    CatBoost = maybe_catboost()
    if CatBoost:
        candidates["b1_catboost"] = CatBoost(iterations=800, learning_rate=0.03, depth=cat_depth, loss_function="Logloss", auto_class_weights=cat_weight, verbose=False, random_seed=1729)
    rows = []
    best = None
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", structured_preprocessor()), ("clf", clf)])
        pipe.fit(train, y_train)
        val_prob = pipe.predict_proba(val)[:, 1]
        test_prob = pipe.predict_proba(test)[:, 1]
        result = evaluate_and_record(name, val, test, val_prob, test_prob)
        rows.append(result)
        if best is None or result["validation"]["macro_f1"] > best["validation"]["macro_f1"]:
            best = result
            MODELS.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, MODELS / "b1_winner.joblib")
    write_json(RESULTS / "baseline_b1.json", {"candidates": rows, "winner": best["model"]})
    print("B1 winner:", best["model"])


if __name__ == "__main__":
    main()
