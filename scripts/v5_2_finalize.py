"""One-command regeneration of every V5.2 downstream deliverable.

Safe to run at any time: it rebuilds from whatever raw runs have completed and
marks the rest pending.  Run it again when the sequential rerun finishes.

    OMP_NUM_THREADS=1 PYTHONPATH="$PWD" python3 scripts/v5_2_finalize.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("Phase 5  raw V5.2 rebuild",          "scripts/build_v5_2_comparisons.py"),
    ("Phase 6  change attribution",        "scripts/v5_2_change_attribution.py"),
    ("Phase 7+8  transfer test and refit", "scripts/v5_2_calibrate.py"),
    ("Phase 8  calibration tables",        "scripts/v5_2_calibration_tables.py"),
    ("Phase 9  model comparison",          "scripts/v5_2_model_comparison.py"),
]


def main() -> int:
    failures = []
    for label, script in STEPS:
        print(f"\n=== {label} :: {script} ===", flush=True)
        r = subprocess.run([sys.executable, script], cwd=ROOT)
        if r.returncode != 0:
            failures.append((label, r.returncode))
    if failures:
        print("\nIncomplete steps (expected while the rerun is still in progress):")
        for label, rc in failures:
            print(f"  {label}: exit {rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
