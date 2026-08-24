from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from common import DATA_PATH, LABEL_ALLOWED, RESULTS, read_raw, startup, write_json


def main() -> None:
    startup("Data integrity audit", gpu=False)
    df = read_raw(DATA_PATH)
    labels = df["HighestInjuryLevel"].fillna("").astype(str).str.strip()
    dates = pd.to_datetime(df["EventDate"], errors="coerce")
    lat = pd.to_numeric(df["Latitude"], errors="coerce")
    lon = pd.to_numeric(df["Longitude"], errors="coerce")
    engines = pd.to_numeric(df["NumberOfEngines"], errors="coerce")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(DATA_PATH),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "missingness_rate": {c: float(df[c].isna().mean()) for c in df.columns},
        "empty_string_rate": {
            c: float(df[c].fillna("").astype(str).str.strip().eq("").mean()) for c in df.columns
        },
        "label_counts": labels.value_counts(dropna=False).to_dict(),
        "unexpected_labels": sorted(set(labels.unique()) - LABEL_ALLOWED),
        "malformed_or_missing_event_date": int(dates.isna().sum()),
        "implausible_latitude_count": int((lat.notna() & ~lat.between(-90, 90)).sum()),
        "implausible_longitude_count": int((lon.notna() & ~lon.between(-180, 180)).sum()),
        "implausible_number_of_engines_count": int((engines.notna() & ~engines.between(0, 16)).sum()),
    }
    write_json(RESULTS / "data_quality_report.json", report)
    print("Wrote", RESULTS / "data_quality_report.json")


if __name__ == "__main__":
    main()
