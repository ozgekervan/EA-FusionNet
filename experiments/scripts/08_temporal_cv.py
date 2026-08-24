from __future__ import annotations

import pandas as pd

from common import RESULTS, startup, write_json


def main() -> None:
    startup("Optional temporal CV marker", gpu=False)
    write_json(RESULTS / "temporal_cv_results.json", {"status": "not_run", "reason": "Optional; run only after yearly distribution review."})
    pd.DataFrame([]).to_csv(RESULTS / "temporal_cv_results.csv", index=False)
    print("Wrote optional temporal CV marker.")


if __name__ == "__main__":
    main()
