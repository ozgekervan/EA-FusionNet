from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from common import FIGURES, PREDICTIONS, RESULTS, selected_final_model, startup, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-file", default=None, help="Defaults to the D13-promoted final model's prediction file if not given.")
    args = parser.parse_args()
    startup("Calibration assessment", gpu=False)
    prediction_file = args.prediction_file or selected_final_model()["prediction_file"]
    path = PREDICTIONS / prediction_file
    if not path.exists():
        write_json(RESULTS / "calibration.json", {"status": "missing_prediction_file", "prediction_file": prediction_file})
        return
    df = pd.read_parquet(path)
    y = df["true_label"].to_numpy()
    p = df["predicted_probability"].to_numpy()
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(mean_pred, frac_pos, marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fatal fraction")
    plt.tight_layout()
    plt.savefig(FIGURES / "reliability_diagram.png", dpi=200)
    write_json(RESULTS / "calibration.json", {"brier_score": float(brier_score_loss(y, p)), "prediction_file": prediction_file})
    print("Wrote calibration outputs.")


if __name__ == "__main__":
    main()
