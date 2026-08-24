from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import PREDICTIONS, RESULTS, read_json, selected_final_model, startup, write_json


def selected_b3_prediction_file() -> str:
    """B3's winning candidate (structured+TF-IDF logistic vs. structured+sentence-embedding
    LightGBM) is decided empirically each run by 05_baseline_hybrid.py and can change, so the
    primary-comparison baseline must be read from baseline_b3.json rather than a hardcoded
    file name (which previously assumed the TF-IDF+logistic variant always wins)."""
    winner = read_json(RESULTS / "baseline_b3.json", {}).get("winner", "b3_structured_tfidf_logistic")
    return f"{winner}_test.parquet"


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def require_columns(df: pd.DataFrame, path_role: str) -> None:
    required = {"event_id", "true_label", "predicted_class"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"{path_role} prediction file is missing required columns: {missing}")


def align_predictions(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    require_columns(a, "Proposed")
    require_columns(b, "Baseline")
    a_event_unique = a["event_id"].is_unique
    b_event_unique = b["event_id"].is_unique
    if a_event_unique and b_event_unique:
        merged = a.merge(b, on="event_id", suffixes=("_a", "_b"), validate="one_to_one")
        if len(merged) != len(a) or len(merged) != len(b):
            raise SystemExit(
                "Prediction files do not contain the same event_id set "
                f"({len(a)} proposed rows, {len(b)} baseline rows, {len(merged)} matched rows)."
            )
        if not np.array_equal(merged["true_label_a"].to_numpy(), merged["true_label_b"].to_numpy()):
            raise SystemExit("Prediction files disagree on true labels after event_id alignment.")
        return (
            merged["true_label_a"].to_numpy(),
            merged["predicted_class_a"].to_numpy(),
            merged["predicted_class_b"].to_numpy(),
            {"alignment": "event_id_one_to_one", "n": int(len(merged))},
        )

    if len(a) != len(b):
        raise SystemExit(
            "Prediction files cannot be aligned: event_id is not unique and row counts differ "
            f"({len(a)} vs {len(b)})."
        )
    if not a.index.equals(b.index):
        raise SystemExit("Prediction files cannot be aligned row-wise: indexes differ.")
    if not np.array_equal(a["true_label"].to_numpy(), b["true_label"].to_numpy()):
        raise SystemExit("Prediction files cannot be aligned row-wise: true labels differ.")
    return (
        a["true_label"].to_numpy(),
        a["predicted_class"].to_numpy(),
        b["predicted_class"].to_numpy(),
        {
            "alignment": "row_order_fallback",
            "n": int(len(a)),
            "proposed_unique_event_ids": int(a["event_id"].nunique()),
            "baseline_unique_event_ids": int(b["event_id"].nunique()),
        },
    )


def bootstrap_deltas(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot, dtype="float64")
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = macro_f1(y[idx], pa[idx]) - macro_f1(y[idx], pb[idx])
    return deltas


def bootstrap_pvalue(deltas: np.ndarray) -> float:
    """Two-sided percentile-bootstrap p-value: twice the smaller tail probability of the
    delta distribution crossing zero, capped at 1.0. Standard approximation for a paired
    bootstrap when a parametric test statistic is not being assumed."""
    n = len(deltas)
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def bootstrap_delta(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 5000, seed: int = 1729) -> dict:
    y, pa, pb, alignment_info = align_predictions(a, b)
    deltas = bootstrap_deltas(y, pa, pb, n_boot, seed)
    return {
        "n": int(len(y)),
        "macro_f1_delta": float(macro_f1(y, pa) - macro_f1(y, pb)),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "p_value_raw": bootstrap_pvalue(deltas),
        "bootstrap_replicates": int(n_boot),
        **alignment_info,
    }


def holm_correct(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction (D24). Sort ascending, multiply the k-th
    smallest by (m - k + 1), enforce monotonicity by cumulative max, cap at 1.0, then
    restore original order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        raw_adj = (m - rank) * pvalues[i]
        running_max = max(running_max, raw_adj)
        adjusted[i] = min(1.0, running_max)
    return adjusted


def load_predictions(name: str) -> pd.DataFrame:
    path = PREDICTIONS / name
    if not path.exists():
        raise SystemExit(f"Missing prediction file required for significance testing: {path}")
    return pd.read_parquet(path)


def run_secondary_comparisons(seed_tag: str = "seed1729") -> pd.DataFrame:
    """Mandatory, Holm-corrected secondary comparisons (D24): A1 vs. A3 isolates the
    entity-embedding-field effect from the architecture effect, A4 vs. A1 isolates the
    text-branch contribution beyond entity embeddings alone, A5 vs. A4 isolates the gating
    fusion mechanism. All three use the same single pre-registered seed (seed 0, D23) so the
    decomposition is internally consistent with the primary comparison."""
    pairs = [
        ("A1_vs_A3", f"ea_a1_{seed_tag}_test.parquet", f"ea_a3_{seed_tag}_test.parquet"),
        ("A4_vs_A1", f"ea_a4_{seed_tag}_test.parquet", f"ea_a1_{seed_tag}_test.parquet"),
        ("A5_vs_A4", f"ea_a5_{seed_tag}_test.parquet", f"ea_a4_{seed_tag}_test.parquet"),
    ]
    rows = []
    raw_pvalues = []
    for name, a_file, b_file in pairs:
        a_path = PREDICTIONS / a_file
        b_path = PREDICTIONS / b_file
        if not a_path.exists() or not b_path.exists():
            rows.append(
                {
                    "comparison": name,
                    "correction": "holm",
                    "role": "exploratory",
                    "status": "requires_prediction_files",
                    "proposed": a_file,
                    "baseline": b_file,
                }
            )
            raw_pvalues.append(None)
            continue
        result = bootstrap_delta(pd.read_parquet(a_path), pd.read_parquet(b_path))
        rows.append(
            {
                "comparison": name,
                "correction": "holm",
                "role": "exploratory",
                "status": "computed",
                "proposed": a_file,
                "baseline": b_file,
                "n": result["n"],
                "macro_f1_delta": result["macro_f1_delta"],
                "ci_low": result["ci_low"],
                "ci_high": result["ci_high"],
                "p_value_raw": result["p_value_raw"],
            }
        )
        raw_pvalues.append(result["p_value_raw"])

    computed_idx = [i for i, p in enumerate(raw_pvalues) if p is not None]
    if computed_idx:
        adjusted = holm_correct([raw_pvalues[i] for i in computed_idx])
        for pos, i in enumerate(computed_idx):
            rows[i]["p_value_holm"] = adjusted[pos]
            rows[i]["significant_at_0.05_holm"] = bool(adjusted[pos] < 0.05)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposed", default=None, help="Defaults to the D13-promoted final model's prediction file if not given.")
    parser.add_argument("--baseline", default=None, help="Defaults to B3's empirically chosen winner's prediction file if not given.")
    parser.add_argument("--secondary-seed-tag", default="seed1729", help="Seed tag shared by all ablation prediction files used for the secondary comparisons (D23: single pre-registered seed, not an ensemble).")
    args = parser.parse_args()
    startup("Significance tests", gpu=False)

    proposed_file = args.proposed or selected_final_model()["prediction_file"]
    baseline_file = args.baseline or selected_b3_prediction_file()
    a_path = PREDICTIONS / proposed_file
    b_path = PREDICTIONS / baseline_file
    if not a_path.exists() or not b_path.exists():
        raise SystemExit(f"Missing prediction files: {a_path} or {b_path}")
    result = bootstrap_delta(pd.read_parquet(a_path), pd.read_parquet(b_path))
    result["proposed"] = proposed_file
    result["baseline"] = baseline_file
    write_json(RESULTS / "primary_comparison.json", result)

    secondary = run_secondary_comparisons(args.secondary_seed_tag)
    secondary.to_csv(RESULTS / "secondary_comparisons.csv", index=False)
    print("Wrote significance outputs.")


if __name__ == "__main__":
    main()
