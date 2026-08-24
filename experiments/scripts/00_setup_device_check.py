from __future__ import annotations

from datetime import datetime, timezone

from common import CONFIG, RESULTS, ensure_dirs, enforce_venv, nvidia_smi_report, require_cuda, write_json


def main() -> None:
    ensure_dirs()
    enforce_venv()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **nvidia_smi_report(),
        **require_cuda(),
    }
    write_json(RESULTS / "device_report.json", report)
    write_json(CONFIG / "device.json", report)
    print("GPU device check passed:", report["device_name"])


if __name__ == "__main__":
    main()
