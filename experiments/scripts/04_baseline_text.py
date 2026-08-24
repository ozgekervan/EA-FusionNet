from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from common import MODELS, RESULTS, load_modeling_set, require_cuda, split_frames, startup, write_json
from model_utils import evaluate_and_record, maybe_lightgbm, sentence_embeddings, tfidf_logreg_pipeline, tuned_b1_hyperparameters


def main() -> None:
    startup("Text baselines", gpu=True)
    require_cuda()
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load_modeling_set()
    train, val, test = split_frames(df)
    y_train = train["is_fatal"].to_numpy()
    rows = []
    tuned = tuned_b1_hyperparameters()
    pipe = tfidf_logreg_pipeline(C=tuned["lr_c"], class_weight=tuned["lr_weight"])
    pipe.fit(train["ProbableCause"].astype(str), y_train)
    result = evaluate_and_record(
        "b2_tfidf_logistic",
        val,
        test,
        pipe.predict_proba(val["ProbableCause"].astype(str))[:, 1],
        pipe.predict_proba(test["ProbableCause"].astype(str))[:, 1],
    )
    rows.append(result)
    best_name, best_result, best_model = "b2_tfidf_logistic", result, pipe
    LGBM = maybe_lightgbm()
    if LGBM:
        x_train = sentence_embeddings(train["ProbableCause"].astype(str).tolist())
        x_val = sentence_embeddings(val["ProbableCause"].astype(str).tolist())
        x_test = sentence_embeddings(test["ProbableCause"].astype(str).tolist())
        clf = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=tuned["lgbm_leaves"], class_weight=tuned["lr_weight"], random_state=1729, verbose=-1)
        clf.fit(x_train, y_train)
        result = evaluate_and_record("b2_sentence_lightgbm", val, test, clf.predict_proba(x_val)[:, 1], clf.predict_proba(x_test)[:, 1])
        rows.append(result)
        if result["validation"]["macro_f1"] > best_result["validation"]["macro_f1"]:
            best_name, best_result, best_model = "b2_sentence_lightgbm", result, clf
            np.savez_compressed(MODELS / "b2_sentence_embeddings_cache.npz", x_train=x_train, x_val=x_val, x_test=x_test)
    joblib.dump(best_model, MODELS / "b2_winner.joblib")
    write_json(RESULTS / "baseline_b2.json", {"candidates": rows, "winner": best_name})
    print("B2 winner:", best_name)


if __name__ == "__main__":
    main()
