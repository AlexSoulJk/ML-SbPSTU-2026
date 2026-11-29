from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = PROJECT_ROOT / "Scripts"
RESEARCH_SCRIPTS_ROOT = SCRIPTS_ROOT / "ResearchScripts"
for path in (SCRIPTS_ROOT, RESEARCH_SCRIPTS_ROOT):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)

from ml_tests.stage_c import run_stage_c


# Keep False for ordinary inspection. Stage C was applied only after an isolated
# rehearsal; changing this flag repeats the same idempotent materialization.
APPLY_TO_WORKING_DATABASE = False


def main() -> None:
    result = run_stage_c(apply_to_working_database=APPLY_TO_WORKING_DATABASE)
    print(f"Stage C status: {result['status']}")
    print(f"Run ID: {result['t12']['run_id']}")
    print(f"Working DB apply: {result['apply_to_working_database']}")
    print(f"Backup: {result.get('backup_path')}")


if __name__ == "__main__":
    main()
