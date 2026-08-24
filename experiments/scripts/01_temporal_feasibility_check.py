from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from common import DATA_PATH, RESULTS, build_cohort, read_raw, startup, write_json


def class_counts(df: pd.DataFrame) -> dict:
    return {
        "records": int(len(df)),
        "fatal": int(df["is_fatal"].sum()),
        "serious_minor": int((1 - df["is_fatal"]).sum()),
        "years": sorted(int(y) for y in df["event_year"].dropna().unique()),
    }


def pick_window(df: pd.DataFrame, max_year: int, min_pct: float, max_pct: float, min_each: int, min_years: int):
    total = len(df)
    years = sorted(int(y) for y in df["event_year"].dropna().unique())
    feasible = []
    for start in years:
        if start > max_year:
            continue
        cand = df[df["event_year"].between(start, max_year)]
        pct = len(cand) / total
        counts = class_counts(cand)
        if min_pct <= pct <= max_pct and counts["fatal"] >= min_each and counts["serious_minor"] >= min_each and len(counts["years"]) >= min_years:
            feasible.append((start, counts))
    if not feasible:
        return None
    feasible.sort(key=lambda x: (x[0], -len(x[1]["years"])))
    return feasible[0]


def main() -> None:
    startup("Temporal feasibility check", gpu=False)
    df = build_cohort(read_raw(DATA_PATH))
    df["event_year"] = pd.to_datetime(df["EventDate"], errors="coerce").dt.year
    years = sorted(int(y) for y in df["event_year"].dropna().unique())
    max_year = max(years)
    test = pick_window(df, max_year, 0.15, 0.30, 500, 3)
    if test is None:
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "split_strategy": "stratified_random_70_15_15",
            "temporal_feasible": False,
            "reason": "No whole-year test window satisfied 15-30%, >=500 per class, and >=3 years.",
        }
    else:
        test_start, test_counts = test
        pre_test = df[df["event_year"] < test_start]
        validation_max = test_start - 1
        validation = pick_window(pre_test, validation_max, 0.10, 0.20, 250, 1)
        if validation is None:
            report = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "split_strategy": "stratified_random_70_15_15",
                "temporal_feasible": False,
                "reason": "Test window feasible but no validation window satisfied the pre-registered stability rule.",
                "test_candidate": {"start_year": int(test_start), **test_counts},
            }
        else:
            val_start, val_counts = validation
            report = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "split_strategy": "temporal_three_block",
                "temporal_feasible": True,
                "train": {"end_year": int(val_start - 1)},
                "validation": {"start_year": int(val_start), "end_year": int(validation_max), **val_counts},
                "test": {"start_year": int(test_start), "end_year": int(max_year), **test_counts},
            }
    write_json(RESULTS / "temporal_feasibility.json", report)
    print("Wrote", RESULTS / "temporal_feasibility.json")


if __name__ == "__main__":
    main()
