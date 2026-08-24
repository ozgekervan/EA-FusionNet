from __future__ import annotations

import pandas as pd
from sklearn.metrics import confusion_matrix

from common import PREDICTIONS, RESULTS, startup, write_json


def main() -> None:
    startup("Prediction artifact and confusion matrix check", gpu=False)
    rows = []
    matrices = {}
    for path in PREDICTIONS.glob("*_test.parquet"):
        df = pd.read_parquet(path)
        rows.append(
            {
                "file": path.name,
                "rows": int(len(df)),
                "unique_event_ids": int(df["event_id"].nunique()) if "event_id" in df.columns else 0,
                "duplicate_event_id_rows": int(df["event_id"].duplicated().sum()) if "event_id" in df.columns else 0,
                "model_version": str(df["model_version"].iloc[0]) if len(df) else "",
            }
        )
        matrices[path.stem] = confusion_matrix(df["true_label"], df["predicted_class"]).tolist()
    write_json(RESULTS / "prediction_artifact_manifest.json", {"files": rows})
    write_json(RESULTS / "confusion_matrices.json", matrices)
    print("Wrote prediction artifact manifest and confusion matrices.")


if __name__ == "__main__":
    main()
