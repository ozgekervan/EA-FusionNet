from __future__ import annotations

from datetime import datetime, timezone

from common import DATA_PATH, RESULTS, read_raw, startup, write_json


def id_stats(df, column: str) -> dict:
    s = df[column].fillna("").astype(str).str.strip()
    nonempty = s[s.ne("")]
    counts = nonempty.value_counts()
    return {
        "column": column,
        "nonempty_count": int(nonempty.shape[0]),
        "unique_count": int(nonempty.nunique()),
        "duplicate_identifier_count": int((counts > 1).sum()),
        "rows_in_duplicate_identifiers": int(counts[counts > 1].sum()),
        "max_rows_per_identifier": int(counts.max()) if not counts.empty else 0,
    }


def select_identifier(stats: list[dict]) -> tuple[str, str]:
    unique_nonempty = [s for s in stats if s["nonempty_count"] > 0 and s["duplicate_identifier_count"] == 0]
    if unique_nonempty:
        best = max(unique_nonempty, key=lambda s: (s["nonempty_count"], s["unique_count"]))
        return best["column"], "nonempty_unique"

    nonempty = [s for s in stats if s["nonempty_count"] > 0]
    if nonempty:
        best = max(
            nonempty,
            key=lambda s: (s["nonempty_count"], -s["rows_in_duplicate_identifiers"], s["unique_count"]),
        )
        return best["column"], "nonempty_best_available"

    return stats[0]["column"], "all_candidates_empty"


def main() -> None:
    startup("Event identifier audit", gpu=False)
    df = read_raw(DATA_PATH)
    candidates = [c for c in ["Mkey", "EventID", "NtsbNo"] if c in df.columns]
    stats = [id_stats(df, c) for c in candidates]
    preferred, selection_reason = select_identifier(stats)
    pref_stats = next(s for s in stats if s["column"] == preferred)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_stats": stats,
        "selected_event_identifier": preferred,
        "selection_reason": selection_reason,
        "group_aware_split_required": bool(pref_stats["duplicate_identifier_count"] > 0),
    }
    write_json(RESULTS / "event_identifier_audit.json", report)
    print("Wrote", RESULTS / "event_identifier_audit.json")


if __name__ == "__main__":
    main()
