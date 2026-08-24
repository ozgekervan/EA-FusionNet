from __future__ import annotations

from common import OUTCOME_TERMS, RESULTS, load_modeling_set, outcome_regex, startup, write_json


def main() -> None:
    startup("Outcome term audit", gpu=False)
    df = load_modeling_set()
    train = df[df["split"] == "train"].copy()
    regex = outcome_regex()
    train["has_outcome_term"] = train["ProbableCause"].fillna("").astype(str).str.contains(regex)
    by_class = {}
    for label, part in train.groupby("is_fatal"):
        by_class[str(int(label))] = {
            "n": int(len(part)),
            "with_outcome_term": int(part["has_outcome_term"].sum()),
            "prevalence": float(part["has_outcome_term"].mean()),
        }
    write_json(RESULTS / "outcome_term_audit.json", {"terms": OUTCOME_TERMS, "training_partition": by_class})
    print("Wrote", RESULTS / "outcome_term_audit.json")


if __name__ == "__main__":
    main()
