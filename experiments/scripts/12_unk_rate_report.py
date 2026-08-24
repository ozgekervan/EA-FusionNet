from __future__ import annotations

import numpy as np
import pandas as pd

from common import ENTITY_FIELDS, PREDICTIONS, RESULTS, load_modeling_set, selected_final_model, split_frames, startup, write_json
from model_utils import prediction_event_ids


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, pred, average="macro", zero_division=0))


def bootstrap_delta_f1_unk(has_unk: np.ndarray, y: np.ndarray, pred: np.ndarray, n_boot: int = 5000, seed: int = 1729) -> dict:
    """delta_F1_UNK = MacroF1(zero-UNK records) - MacroF1(at-least-one-UNK records), with a
    bootstrap CI (D9, section 5.9 of text/outline.md). Resampling is over the whole test set
    with replacement so each replicate's subgroup composition varies naturally."""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    known_f1 = macro_f1(y[~has_unk], pred[~has_unk]) if (~has_unk).sum() > 0 else float("nan")
    unk_f1 = macro_f1(y[has_unk], pred[has_unk]) if has_unk.sum() > 0 else float("nan")
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb, hb = y[idx], pred[idx], has_unk[idx]
        if hb.sum() == 0 or (~hb).sum() == 0:
            continue
        deltas.append(macro_f1(yb[~hb], pb[~hb]) - macro_f1(yb[hb], pb[hb]))
    arr = np.array(deltas)
    return {
        "known_macro_f1": known_f1,
        "unk_macro_f1": unk_f1,
        "delta_f1_unk": known_f1 - unk_f1,
        "ci_low": float(np.quantile(arr, 0.025)) if len(arr) else None,
        "ci_high": float(np.quantile(arr, 0.975)) if len(arr) else None,
        "bootstrap_replicates": int(len(arr)),
        "n_known": int((~has_unk).sum()),
        "n_unk": int(has_unk.sum()),
    }


def main() -> None:
    startup("UNK rate report", gpu=False)
    df = load_modeling_set()
    _, _, test = split_frames(df)

    rows = []
    for field in ENTITY_FIELDS + ["State"]:
        if field in test.columns:
            rows.append(
                {
                    "field": field,
                    "test_n": int(len(test)),
                    "unk_count": int(test[field].eq("UNK").sum()),
                    "unk_rate": float(test[field].eq("UNK").mean()),
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS / "unk_rates.csv", index=False)

    final = selected_final_model()
    pred_path = PREDICTIONS / final["prediction_file"]
    if not pred_path.exists():
        write_json(RESULTS / "unk_delta_f1.json", {"status": "requires final model prediction files", "drift_measurement": True})
        print("Wrote UNK rate table; delta_F1_UNK skipped (final model predictions not found).")
        return

    entity_cols = [f for f in ENTITY_FIELDS + ["State"] if f in test.columns]
    has_unk_by_event = test[entity_cols].eq("UNK").any(axis=1)
    has_unk_by_event.index = prediction_event_ids(test).to_numpy()

    preds = pd.read_parquet(pred_path)
    preds = preds.drop_duplicates("event_id").set_index("event_id")
    joined = preds.join(has_unk_by_event.rename("has_unk"), how="inner")
    if joined["has_unk"].isna().any():
        raise SystemExit("Could not align every prediction row to an event-level UNK flag; check event_id construction.")

    result = bootstrap_delta_f1_unk(
        joined["has_unk"].to_numpy().astype(bool),
        joined["true_label"].to_numpy(),
        joined["predicted_class"].to_numpy(),
    )
    result["status"] = "computed"
    result["drift_measurement"] = True
    result["prediction_file"] = final["prediction_file"]
    write_json(RESULTS / "unk_delta_f1.json", result)
    print("Wrote UNK reports.")


if __name__ == "__main__":
    main()
