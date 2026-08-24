from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CONFIG, LOW_CARD_FIELDS, PREDICTIONS, RESULTS, metric_bundle, read_json, select_threshold, write_json


def model_params() -> dict[str, Any]:
    return read_json(CONFIG / "model_params.json", {})


def save_model_params(data: dict[str, Any]) -> None:
    write_json(CONFIG / "model_params.json", data)


def feature_list() -> dict[str, Any]:
    return read_json(CONFIG / "feature_list.json")


def structured_columns() -> tuple[list[str], list[str]]:
    fl = feature_list()
    numeric = list(fl["numeric"]) + list(fl["entity_frequency"])
    categorical = list(fl["low_cardinality"])
    return numeric, categorical


def structured_preprocessor() -> ColumnTransformer:
    numeric, categorical = structured_columns()
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical),
        ],
        sparse_threshold=0.3,
    )


def get_prob(model, x) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    pred = model.decision_function(x)
    return 1 / (1 + np.exp(-pred))


def prediction_event_ids(df: pd.DataFrame) -> pd.Series:
    audit = read_json(RESULTS / "event_identifier_audit.json", {})
    selected = audit.get("selected_event_identifier")
    candidates = [c for c in [selected, "Mkey", "NtsbNo", "EventID", "raw_row_index"] if c]
    for column in candidates:
        if column in df.columns:
            event = df[column].fillna("").astype(str).str.strip()
            if not event.eq("").all():
                return event
    return pd.Series(df.index.astype(str), index=df.index)


def save_predictions(name: str, df: pd.DataFrame, prob: np.ndarray, threshold: float) -> None:
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pred = (prob >= threshold).astype(int)
    event = prediction_event_ids(df)
    out = pd.DataFrame(
        {
            "event_id": event.to_numpy(),
            "true_label": df["is_fatal"].to_numpy(),
            "predicted_probability": prob,
            "predicted_class": pred,
            "split": df["split"].to_numpy(),
            "model_version": name,
        },
        index=df.index,
    )
    out.to_parquet(PREDICTIONS / f"{name}_test.parquet")


def evaluate_and_record(name: str, val_df: pd.DataFrame, test_df: pd.DataFrame, val_prob: np.ndarray, test_prob: np.ndarray) -> dict:
    threshold, val_metrics = select_threshold(val_df["is_fatal"].to_numpy(), val_prob)
    test_metrics = metric_bundle(test_df["is_fatal"].to_numpy(), test_prob, threshold)
    save_predictions(name, test_df, test_prob, threshold)
    return {"model": name, "threshold": threshold, "validation": val_metrics, "test": test_metrics}


def tfidf_logreg_pipeline(C: float = 1.0, class_weight: str | None = "balanced") -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)),
            ("clf", LogisticRegression(C=C, max_iter=2000, class_weight=class_weight, solver="saga", n_jobs=-1)),
        ]
    )


def tuned_b1_hyperparameters() -> dict[str, Any]:
    """Reads the D15/3.6 tuning outcome (10_tuning.py) so every baseline that reuses B1's
    classifier families (B2, B3) applies the same empirically chosen settings instead of an
    independent hardcoded default."""
    tuning_results = read_json(CONFIG / "tuning_results.json", {})
    tuned = tuning_results.get("b1", {})
    class_weighted = tuning_results.get("imbalance_handling", {}).get("winner", "class_weighted") == "class_weighted"
    return {
        "lr_c": tuned.get("logistic_regression", {}).get("C", 1.0),
        "lgbm_leaves": tuned.get("lightgbm", {}).get("num_leaves", 31),
        "cat_depth": tuned.get("catboost", {}).get("depth", 6),
        "lr_weight": "balanced" if class_weighted else None,
        "cat_weight": "Balanced" if class_weighted else None,
    }


def sentence_embeddings(texts: list[str], device: str = "cuda") -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name, device=device)
    return model.encode(texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)


def maybe_lightgbm():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    except Exception:
        return None


def maybe_catboost():
    try:
        from catboost import CatBoostClassifier

        return CatBoostClassifier
    except Exception:
        return None
