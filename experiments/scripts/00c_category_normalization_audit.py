from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from common import DATA_PATH, ENTITY_FIELDS, RESULTS, clean_string_series, read_raw, startup, write_json


def canonical(v: str) -> str:
    return "".join(ch for ch in v.lower().strip() if ch.isalnum())


def main() -> None:
    startup("Near-duplicate category audit", gpu=False)
    df = read_raw(DATA_PATH)
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "fields": {}}
    for field in ENTITY_FIELDS:
        groups = defaultdict(set)
        for value in clean_string_series(df[field]).unique():
            if value:
                groups[canonical(value)].add(value)
        variants = {
            k: sorted(v)[:25]
            for k, v in groups.items()
            if len(v) > 1 and k
        }
        report["fields"][field] = {
            "unique_raw": int(clean_string_series(df[field]).nunique()),
            "near_duplicate_groups": variants,
            "near_duplicate_group_count": int(len(variants)),
        }
    write_json(RESULTS / "category_normalization_audit.json", report)
    print("Wrote", RESULTS / "category_normalization_audit.json")


if __name__ == "__main__":
    main()
