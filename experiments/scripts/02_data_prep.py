from __future__ import annotations

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from common import (
    CONFIG,
    DATA_PATH,
    DATE_FEATURES,
    ENTITY_FIELDS,
    LOW_CARD_FIELDS,
    MULTIVALUE_PRONE_FIELDS,
    NUMERIC_BASE_FIELDS,
    RESULTS,
    add_date_features,
    build_cohort,
    clean_string_series,
    normalize_amateur_built,
    read_json,
    read_raw,
    resolve_multivalue_category,
    sha256_file,
    startup,
    write_json,
)


def assign_random_split(df: pd.DataFrame, group_col: str | None) -> dict[str, list[int]]:
    y = df["is_fatal"].to_numpy()
    idx = np.arange(len(df))
    if group_col:
        groups = df[group_col].fillna("").astype(str).to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=1729)
        train_idx, temp_idx = next(gss.split(idx, y, groups))
        temp = df.iloc[temp_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=2718)
        val_rel, test_rel = next(gss2.split(np.arange(len(temp)), temp["is_fatal"], temp[group_col].fillna("").astype(str)))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=1729)
        train_idx, temp_idx = next(sss.split(idx, y))
        temp_y = y[temp_idx]
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=2718)
        val_rel, test_rel = next(sss2.split(np.arange(len(temp_idx)), temp_y))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
    return {
        "train": df.index[train_idx].astype(int).tolist(),
        "validation": df.index[val_idx].astype(int).tolist(),
        "test": df.index[test_idx].astype(int).tolist(),
    }


def assign_temporal_split(df: pd.DataFrame, feasibility: dict, group_col: str | None) -> dict[str, list[int]]:
    train_mask = df["event_year"] <= feasibility["train"]["end_year"]
    val_mask = df["event_year"].between(feasibility["validation"]["start_year"], feasibility["validation"]["end_year"])
    test_mask = df["event_year"].between(feasibility["test"]["start_year"], feasibility["test"]["end_year"])
    split = {
        "train": df.index[train_mask].astype(int).tolist(),
        "validation": df.index[val_mask].astype(int).tolist(),
        "test": df.index[test_mask].astype(int).tolist(),
    }
    if group_col:
        membership = {}
        for name, indices in split.items():
            for gid in df.loc[indices, group_col].fillna("").astype(str):
                if gid and gid in membership and membership[gid] != name:
                    raise SystemExit(f"Temporal split would split event identifier {gid!r} across partitions.")
                membership[gid] = name
    return split


def category_vocab(train: pd.DataFrame, fields: list[str], threshold: int) -> dict[str, dict[str, int]]:
    vocabs = {}
    for field in fields:
        counts = train[field].fillna("MISSING").astype(str).value_counts()
        keep = counts[counts >= threshold].index.tolist()
        vocabs[field] = {v: int(counts[v]) for v in keep}
    return vocabs


def apply_category_rules(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for field in ENTITY_FIELDS + LOW_CARD_FIELDS:
        if field not in out.columns:
            continue
        if field in MULTIVALUE_PRONE_FIELDS:
            # Fixes a raw-export artifact (comma-joined values, e.g. "091,091" or the
            # genuinely disagreeing "135,091") that affects ~1.5-1.8% of rows across Make,
            # Model, FAR, PurposeOfFlight, AirCraftCategory, and AirCraftDamage, largely the
            # same underlying rows. See common.resolve_multivalue_category for the exact rule.
            out[field] = resolve_multivalue_category(out[field]).replace("", "MISSING")
        else:
            out[field] = clean_string_series(out[field]).replace("", "MISSING")
    out["AmateurBuilt"] = normalize_amateur_built(out["AmateurBuilt"])
    out["ProbableCause"] = out["ProbableCause"].fillna("").astype(str).replace("", "<MISSING_TEXT>")
    return out


def main() -> None:
    startup("Data preparation", gpu=False)
    raw = read_raw(DATA_PATH)
    df = build_cohort(raw)
    df = add_date_features(df)
    df = apply_category_rules(df)
    df = df.reset_index(drop=False).rename(columns={"index": "raw_row_index"})
    event_audit = read_json(RESULTS / "event_identifier_audit.json", {})
    group_col = event_audit.get("selected_event_identifier") if event_audit.get("group_aware_split_required") else None
    feasibility = read_json(RESULTS / "temporal_feasibility.json", {})
    if feasibility.get("split_strategy") == "temporal_three_block":
        split = assign_temporal_split(df, feasibility, group_col)
        split_strategy = "temporal_three_block"
    else:
        split = assign_random_split(df, group_col)
        split_strategy = "stratified_random_70_15_15"
    train = df.loc[split["train"]].copy()
    all_cat_fields = [f for f in ENTITY_FIELDS + LOW_CARD_FIELDS if f in df.columns]
    vocabs = category_vocab(train, all_cat_fields, threshold=10)
    for field, vocab in vocabs.items():
        allowed = set(vocab)
        df[field] = df[field].where(df[field].isin(allowed), "UNK")
    numeric_fields = [f for f in NUMERIC_BASE_FIELDS + DATE_FEATURES if f in df.columns]
    medians = {}
    for field in numeric_fields:
        df[field] = pd.to_numeric(df[field], errors="coerce")
        med = float(df.loc[split["train"], field].median())
        medians[field] = med
        df[f"{field}_missing"] = df[field].isna().astype(int)
        df[field] = df[field].fillna(med)
    numeric_with_indicators = numeric_fields + [f"{f}_missing" for f in numeric_fields]
    scaler = StandardScaler()
    scaler.fit(df.loc[split["train"], numeric_with_indicators])
    frequency_maps = {}
    for field in ENTITY_FIELDS:
        counts = df.loc[split["train"], field].value_counts()
        total = float(counts.sum())
        frequency_maps[field] = {k: float(v / total) for k, v in counts.items()}
        df[f"{field}_freq"] = df[field].map(frequency_maps[field]).fillna(0.0)
    df["split"] = ""
    for name, indices in split.items():
        df.loc[indices, "split"] = name
    feature_list = {
        "numeric": numeric_with_indicators,
        "low_cardinality": LOW_CARD_FIELDS,
        "entity": ENTITY_FIELDS,
        "entity_frequency": [f"{f}_freq" for f in ENTITY_FIELDS],
        "text": "ProbableCause",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RESULTS / "modeling_set.parquet", index=True)
    write_json(CONFIG / "split_indices.json", {"strategy": split_strategy, **split})
    write_json(CONFIG / "entity_vocab.json", {"rare_threshold": 10, "vocabs": vocabs})
    write_json(CONFIG / "feature_list.json", feature_list)
    write_json(
        CONFIG / "data_manifest.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(DATA_PATH),
            "sha256": sha256_file(DATA_PATH),
            "raw_rows": int(len(raw)),
            "raw_columns": int(len(raw.columns)),
            "analytical_rows": int(len(df)),
            "split_counts": {k: len(v) for k, v in split.items()},
            "group_col": group_col,
        },
    )
    joblib.dump({"scaler": scaler, "medians": medians, "frequency_maps": frequency_maps}, CONFIG / "preprocessing.pkl")
    print("Wrote modeling set and preprocessing config.")


if __name__ == "__main__":
    main()
