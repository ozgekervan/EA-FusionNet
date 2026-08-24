from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
DATA_PATH = ROOT / "manuscript" / "aviation_data.csv"
CONFIG = EXP / "config"
RESULTS = EXP / "results"
PREDICTIONS = EXP / "predictions"
MODELS = EXP / "models"
LOGS = EXP / "logs"
FIGURES = EXP / "figures"

LABEL_POSITIVE = "Fatal"
LABEL_NEGATIVE = {"Serious", "Minor"}
LABEL_ALLOWED = {"Fatal", "Serious", "Minor", "None", ""}
ENTITY_FIELDS = ["Make", "Model", "FAR", "PurposeOfFlight", "State"]
LOW_CARD_FIELDS = ["AirCraftCategory", "AmateurBuilt", "Scheduled", "WeatherCondition", "AirCraftDamage"]
NUMERIC_BASE_FIELDS = ["NumberOfEngines", "Latitude", "Longitude"]
DATE_FEATURES = ["event_year", "event_month", "event_dayofweek", "event_hour"]
OUTCOME_TERMS = [
    "fatal",
    "fatally",
    "fatalities",
    "fatality",
    "killed",
    "died",
    "death",
    "deaths",
    "fatal injuries",
]


def ensure_dirs() -> None:
    for path in [CONFIG, RESULTS, PREDICTIONS, MODELS, LOGS, FIGURES]:
        path.mkdir(parents=True, exist_ok=True)


def enforce_venv() -> None:
    if os.environ.get("EXPERIMENTS_ALLOW_SYSTEM_PYTHON") == "1":
        return
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    expected = (EXP / ".venv").resolve()
    current = Path(sys.prefix).resolve()
    if not in_venv or current != expected:
        raise SystemExit(
            "Experiments must run inside experiments/.venv. "
            "Activate it first, or set EXPERIMENTS_ALLOW_SYSTEM_PYTHON=1 only for inspection."
        )


def require_cuda() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"PyTorch is required for GPU experiments: {exc}") from exc
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. GPU execution is mandatory for the experiment pipeline.")
    idx = 0
    props = torch.cuda.get_device_properties(idx)
    return {
        "torch_version": torch.__version__,
        "cuda_available": True,
        "torch_cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "device_index": idx,
        "device_name": torch.cuda.get_device_name(idx),
        "total_memory_mb": int(props.total_memory / 1024 / 1024),
    }


def nvidia_smi_report() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        return {"nvidia_smi": out}
    except Exception as exc:
        return {"nvidia_smi_error": str(exc)}


def read_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    return df


def normalize_label(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_cohort(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    label = out["HighestInjuryLevel"].map(normalize_label)
    keep = label.eq(LABEL_POSITIVE) | label.isin(LABEL_NEGATIVE)
    out = out.loc[keep].copy()
    out["is_fatal"] = label.loc[keep].eq(LABEL_POSITIVE).astype(int)
    return out


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["EventDate"], errors="coerce")
    out["event_year"] = dt.dt.year
    out["event_month"] = dt.dt.month
    out["event_dayofweek"] = dt.dt.dayofweek
    out["event_hour"] = dt.dt.hour.fillna(0)
    return out


def clean_string_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


MULTIVALUE_PRONE_FIELDS = ["Make", "Model", "FAR", "PurposeOfFlight", "AirCraftCategory", "AirCraftDamage"]


def resolve_multivalue_category(s: pd.Series) -> pd.Series:
    """Fixes a raw-export artifact affecting ~1.5-1.8% of rows across several categorical
    fields (Make, Model, FAR, PurposeOfFlight, AirCraftCategory, AirCraftDamage all show the
    same pattern on essentially the same rows): the raw value is comma-joined, most often a
    trivial self-duplication ("091,091") but sometimes a genuine two-part disagreement
    ("135,091"). Trivial duplicates collapse to the single value; empty parts are dropped;
    a genuine multi-value disagreement is mapped to the reserved category "MULTI" rather than
    silently kept as its own spurious single-occurrence category (which would otherwise
    inflate entity-field cardinality with artifacts, not real category diversity)."""
    cleaned = clean_string_series(s)

    def resolve(value: str) -> str:
        if "," not in value:
            return value
        parts = [p.strip() for p in value.split(",")]
        parts = [p for p in parts if p]
        unique = sorted(set(parts))
        if len(unique) == 0:
            return ""
        if len(unique) == 1:
            return unique[0]
        return "MULTI"

    return cleaned.map(resolve)


def normalize_amateur_built(s: pd.Series) -> pd.Series:
    text = clean_string_series(s).str.upper()
    yes = text.str.contains(r"\bY(?:ES)?\b|TRUE|1", regex=True)
    no = text.str.contains(r"\bN(?:O)?\b|FALSE|0", regex=True)
    out = pd.Series("MISSING", index=s.index, dtype="object")
    out.loc[yes & ~no] = "Yes"
    out.loc[no & ~yes] = "No"
    out.loc[yes & no] = "MIXED"
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")


def read_yaml(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def fixed_seeds() -> list[int]:
    path = CONFIG / "seeds.json"
    if path.exists():
        data = read_json(path)
        return list(data["seeds"])
    seeds = [1729, 2718, 3141, 5772, 8119]
    write_json(path, {"seeds": seeds, "screening_seeds": seeds[:3], "final_seeds": seeds})
    return seeds


def metric_bundle(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    out = {
        "threshold": float(threshold),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "fatal_precision": float(precision_score(y_true, pred, zero_division=0)),
        "fatal_recall": float(recall_score(y_true, pred, zero_division=0)),
        "fatal_f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
    except ValueError:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    except ValueError:
        out["pr_auc"] = float("nan")
    return out


def select_threshold(y_true: np.ndarray, prob: np.ndarray) -> tuple[float, dict[str, float]]:
    best_t = 0.5
    best = None
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        metrics = metric_bundle(y_true, prob, float(t))
        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = metrics
            best_t = float(t)
    assert best is not None
    return best_t, best


def selected_final_model(seed: int = 1729) -> dict[str, Any]:
    """Determines which EA-FusionNet ablation variant (A4 or A5) was actually promoted to
    final model per D13's pre-registered rule, not an assumption that A4 always wins. Every
    downstream script that needs "the final model" (calibration, FAR subgroup, explainability,
    UNK-drift, threshold sensitivity, figures) must read this instead of hardcoding "a4", since
    the promoted variant can change (and has changed) as the pipeline's inputs change.

    Reads results/promotion_decision.json (written by 06_ea_fusionnet.py's
    update_promotion_decision() once both A4 and A5 have full screening coverage), which is an
    explicit decision artifact rather than an inference from which seed-5772/8119 rows happen
    to be present in ea_fusionnet_ablations.csv. The row-presence heuristic previously used
    here broke once: stale A5 seed-5772/8119 rows left over from an earlier architecture and
    feature-set revision survived a partial re-run and caused this function to report A5 as
    promoted when the fresh screening had actually selected A4. Falls back to that same
    heuristic only if the decision file does not exist yet (e.g. mid-screening)."""
    decision_path = RESULTS / "promotion_decision.json"
    if decision_path.exists():
        decision = read_json(decision_path)
        mode = decision["promoted_mode"]
        gated = decision["gated"]
    else:
        path = RESULTS / "ea_fusionnet_ablations.csv"
        mode, gated = "a4", False
        if path.exists():
            prior = pd.read_csv(path)
            for candidate_mode, candidate_gated in [("a5", True), ("a4", False)]:
                if any(prior["model"].eq(f"ea_{candidate_mode}_seed{s}").any() for s in (5772, 8119)):
                    mode, gated = candidate_mode, candidate_gated
                    break
    return {
        "mode": mode,
        "gated": gated,
        "model_name": f"ea_{mode}_seed{seed}",
        "prediction_file": f"ea_{mode}_seed{seed}_test.parquet",
        "checkpoint_file": f"ea_{mode}_seed{seed}.pt",
    }


def outcome_regex() -> re.Pattern[str]:
    return re.compile("|".join(re.escape(t) for t in OUTCOME_TERMS), flags=re.IGNORECASE)


def mask_outcome_terms(text: pd.Series) -> pd.Series:
    regex = outcome_regex()
    return text.fillna("").astype(str).map(lambda s: regex.sub("<OUTCOME>", s))


def load_modeling_set() -> pd.DataFrame:
    path = RESULTS / "modeling_set.parquet"
    if not path.exists():
        raise SystemExit("Missing experiments/results/modeling_set.parquet. Run 02_data_prep.py first.")
    return pd.read_parquet(path)


def load_split_indices() -> dict[str, list[int]]:
    data = read_json(CONFIG / "split_indices.json")
    if not data:
        raise SystemExit("Missing experiments/config/split_indices.json. Run 02_data_prep.py first.")
    return data


def split_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = load_split_indices()
    return (
        df.loc[splits["train"]].copy(),
        df.loc[splits["validation"]].copy(),
        df.loc[splits["test"]].copy(),
    )


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--allow-system-python", action="store_true", help="Bypass experiments/.venv guard.")
    parser.add_argument("--skip-gpu-check", action="store_true", help="Bypass mandatory CUDA check.")
    args, _ = parser.parse_known_args()
    if args.allow_system_python:
        os.environ["EXPERIMENTS_ALLOW_SYSTEM_PYTHON"] = "1"
    return args


def startup(description: str, gpu: bool = False) -> argparse.Namespace:
    args = parse_args(description)
    ensure_dirs()
    enforce_venv()
    if gpu and not args.skip_gpu_check:
        require_cuda()
    return args
