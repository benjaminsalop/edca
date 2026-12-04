#!/usr/bin/env python3
"""Rerun every non-Hart run found under outputs/summaries/*/runs/* with the current code.

Each run is matched to setup/control_files/control_file_<variant>.yaml and written to
outputs/rerun_check/<group>/runs/<variant> so the existing outputs are never overwritten.
Uses the same command as scripts/run_final_manifests.py. Failures are logged and the loop continues.

Usage: python scripts/rerun_nonhart_summaries.py [--skip-existing] [--only SUBSTR]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "outputs" / "rerun_check"
SYSTEMS = [f"inputs/canonical/{p}_variants.parquet" for p in ("floor", "beam", "column", "lateral")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-existing", action="store_true", help="skip runs whose summary_assemblies_ranked_mass.csv already exists")
    ap.add_argument("--only", default="", help="only run variants containing this substring")
    args = ap.parse_args()

    jobs = []
    for run in sorted((ROOT / "outputs" / "summaries").glob("*/runs/*")):
        group, variant = run.parent.parent.name, run.name
        if group == "hart" or args.only not in variant:
            continue
        control = ROOT / "setup" / "control_files" / f"control_file_{variant}.yaml"
        jobs.append((group, variant, control))

    failures = []
    for i, (group, variant, control) in enumerate(jobs, 1):
        out = OUT_ROOT / group / "runs" / variant
        if args.skip_existing and (out / "summary_assemblies_ranked_mass.csv").exists():
            print(f"[{i}/{len(jobs)}] skip {variant}")
            continue
        if not control.exists():
            print(f"[{i}/{len(jobs)}] MISSING control for {variant}")
            failures.append((variant, "missing control file"))
            continue
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "edca_code/scripts/run_edca.py", "--control", str(control.relative_to(ROOT)),
               "--systems", *SYSTEMS,
               "--materials", "inputs/canonical/materials.csv", "--occupancies", "inputs/canonical/occupancies.csv",
               "--no-sweep", "--summary-only", "--out", str(out.relative_to(ROOT))]
        t0 = time.time()
        with open(out / "run.log", "w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[{i}/{len(jobs)}] {variant}: rc={rc} {time.time() - t0:.0f}s", flush=True)
        if rc != 0:
            failures.append((variant, f"rc={rc}"))

    print(f"\nDone. {len(jobs) - len(failures)}/{len(jobs)} ok.")
    for v, why in failures:
        print(f"  FAILED {v}: {why}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
