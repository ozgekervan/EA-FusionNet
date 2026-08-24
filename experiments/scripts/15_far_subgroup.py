from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import f1_score, recall_score

from common import PREDICTIONS, RESULTS, load_modeling_set, selected_final_model, split_frames, startup


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-file", default=None, help="Defaults to the D13-promoted final model's prediction file if not given.")
    args = parser.parse_args()
    startup("FAR subgroup analysis", gpu=False)
    prediction_file = args.prediction_file or selected_final_model()["prediction_file"]
    path = PREDICTIONS / prediction_file
    if not path.exists():
        pd.DataFrame([{"status": "missing_prediction_file", "prediction_file": prediction_file}]).to_csv(RESULTS / "far_subgroup.csv", index=False)
        return
    _, _, test = split_frames(load_modeling_set())
    preds = pd.read_parquet(path)
    data = test.join(preds[["predicted_class"]])
    rows = []
    for far, part in data.groupby("FAR"):
        fatal = int(part["is_fatal"].sum())
        neg = int((1 - part["is_fatal"]).sum())
        if fatal >= 10 and neg >= 10:
            rows.append({"FAR": far, "n": int(len(part)), "fatal": fatal, "serious_minor": neg, "fatal_recall": recall_score(part["is_fatal"], part["predicted_class"], zero_division=0), "macro_f1": f1_score(part["is_fatal"], part["predicted_class"], average="macro", zero_division=0)})
    pd.DataFrame(rows).to_csv(RESULTS / "far_subgroup.csv", index=False)
    print("Wrote", RESULTS / "far_subgroup.csv")


if __name__ == "__main__":
    main()
