from __future__ import annotations

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import MODELS, RESULTS, load_modeling_set, require_cuda, split_frames, startup, write_json
from model_utils import evaluate_and_record, maybe_lightgbm, sentence_embeddings, structured_preprocessor, tuned_b1_hyperparameters


def main() -> None:
    startup("Hybrid baselines", gpu=True)
    require_cuda()
    df = load_modeling_set()
    train, val, test = split_frames(df)
    y_train = train["is_fatal"].to_numpy()
    rows = []
    tuned = tuned_b1_hyperparameters()
    from sklearn.feature_extraction.text import TfidfVectorizer

    prep = structured_preprocessor()
    x_train_s = prep.fit_transform(train)
    x_val_s = prep.transform(val)
    x_test_s = prep.transform(test)
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)
    x_train_t = tfidf.fit_transform(train["ProbableCause"].astype(str))
    x_val_t = tfidf.transform(val["ProbableCause"].astype(str))
    x_test_t = tfidf.transform(test["ProbableCause"].astype(str))
    clf = LogisticRegression(C=tuned["lr_c"], max_iter=2000, class_weight=tuned["lr_weight"], solver="saga", n_jobs=-1)
    clf.fit(hstack([x_train_s, x_train_t]), y_train)
    result = evaluate_and_record("b3_structured_tfidf_logistic", val, test, clf.predict_proba(hstack([x_val_s, x_val_t]))[:, 1], clf.predict_proba(hstack([x_test_s, x_test_t]))[:, 1])
    rows.append(result)
    best_name, best_result, best_model = "b3_structured_tfidf_logistic", result, {"prep": prep, "tfidf": tfidf, "clf": clf}
    LGBM = maybe_lightgbm()
    if LGBM:
        x_train_e = sentence_embeddings(train["ProbableCause"].astype(str).tolist())
        x_val_e = sentence_embeddings(val["ProbableCause"].astype(str).tolist())
        x_test_e = sentence_embeddings(test["ProbableCause"].astype(str).tolist())
        x_train_dense = np.hstack([x_train_s.toarray() if hasattr(x_train_s, "toarray") else x_train_s, x_train_e])
        x_val_dense = np.hstack([x_val_s.toarray() if hasattr(x_val_s, "toarray") else x_val_s, x_val_e])
        x_test_dense = np.hstack([x_test_s.toarray() if hasattr(x_test_s, "toarray") else x_test_s, x_test_e])
        clf2 = LGBM(n_estimators=600, learning_rate=0.03, num_leaves=tuned["lgbm_leaves"], class_weight=tuned["lr_weight"], random_state=1729, verbose=-1)
        clf2.fit(x_train_dense, y_train)
        result = evaluate_and_record("b3_structured_sentence_lightgbm", val, test, clf2.predict_proba(x_val_dense)[:, 1], clf2.predict_proba(x_test_dense)[:, 1])
        rows.append(result)
        if result["validation"]["macro_f1"] > best_result["validation"]["macro_f1"]:
            best_name, best_result, best_model = "b3_structured_sentence_lightgbm", result, {"prep": prep, "clf": clf2}
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS / "b3_winner.joblib")
    write_json(RESULTS / "baseline_b3.json", {"candidates": rows, "winner": best_name})
    print("B3 winner:", best_name)


if __name__ == "__main__":
    main()
