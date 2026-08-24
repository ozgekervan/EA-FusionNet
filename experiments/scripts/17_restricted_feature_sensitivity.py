from __future__ import annotations

from common import RESULTS, startup, write_json


def main() -> None:
    startup("Restricted feature sensitivity", gpu=False)
    write_json(RESULTS / "restricted_feature_sensitivity.json", {"status": "optional_not_run", "excluded_feature": "AirCraftDamage"})
    print("Wrote optional restricted-feature marker.")


if __name__ == "__main__":
    main()
