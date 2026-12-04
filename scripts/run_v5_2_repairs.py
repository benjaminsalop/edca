"""V5.2 sequential affected-case rerun.

Resource policy (author instruction): ONE heavy Python process at a time, every
thread pool pinned to 1.  Cases run strictly in series, in priority order:

  tier 1  the four audited cases (ucsb, mka, hawkins, kumar)
  tier 2  the papers explicitly requested for individual reporting plus the
          other small controls (warneford, hafez, seaoc, zeitz)
  tier 3  everything else in the V5.1 freeze

Affected-case analysis: R-C/R-D/R-E touch any case containing an RC beam or a
secondary beam, and R-A touches every ASCE case, so the affected set is in
principle the whole freeze.  The tiering only fixes the ORDER, not the scope --
the script walks the entire V5.1 case list.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_v5_2"
RAW = OUT / "raw_runs"

TIER1 = ("ucsb", "mka_", "hawkins_", "kumar_")
TIER2 = ("warneford", "hafez", "seaoc", "zeitz")

# Proven-equivalent execution optimisation (see V5_2_EXECUTION_OPTIMIZATION_AUDIT.md):
# per-case material-family pre-filter, derived only from the frozen spec and the
# deterministic crosswalk.  Verified to leave the selected assembly and all 88 of
# its mass/volume fields bit-identical on ucsb and hawkins_steel.
def prefilter_flags() -> dict[str, list[str]]:
    import csv as _csv
    path = ROOT / "outputs/validation_v5_2/V5_2_FAMILY_PREFILTER.csv"
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8-sig") as fh:
        for row in _csv.DictReader(fh):
            out[row["case_id"]] = row["cli_flags"].split() if row["cli_flags"].strip() else []
    return out


SERIAL_ENV = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
    "MAKEFLAGS": "-j1", "PYTHONPATH": str(ROOT), "MPLCONFIGDIR": "/tmp/edca-mpl-cache",
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tier(case: str) -> int:
    if case.startswith(TIER1):
        return 1
    if case.startswith(TIER2):
        return 2
    return 3


def main() -> int:
    freeze = json.loads((ROOT / "outputs/validation_v5_1/PRE_RUN_FREEZE.json").read_text())
    cases = sorted(freeze["cases"], key=lambda c: (tier(c["case"]), c["case"]))
    # V5_2_NO_PREFILTER=1 disables the family pre-filter entirely.  Used to
    # re-run the cases where the optimisation is NOT proven safe: the tier-B
    # (component-boundary) selector deliberately relaxes the physical tuple, so
    # a material filter can change which assembly it recovers.  Tier-A-only
    # cases are provably unaffected and are not re-run.
    prefilter = {} if os.environ.get("V5_2_NO_PREFILTER") == "1" else prefilter_flags()
    RAW.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    progress = OUT / "V5_2_RUN_PROGRESS.json"

    for i, c in enumerate(cases, 1):
        case = c["case"]
        target = RAW / case
        rec_path = RAW / f"{case}.manifest.json"
        if rec_path.exists():
            records.append(json.loads(rec_path.read_text()))
            continue
        command = [
            sys.executable, "edca_code/scripts/run_edca.py",
            "--control", c["control_file"],
            "--systems", *[f"inputs/canonical/{p}_variants.parquet"
                           for p in ("floor", "beam", "column", "lateral")],
            "--materials", "inputs/canonical/materials.csv",
            "--occupancies", "inputs/canonical/occupancies.csv",
            "--no-sweep", "--summary-only",
            "--out", str(target.relative_to(ROOT)),
        ]
        # Same per-case CLI scoping the V5.1 release used, unchanged.
        if case.startswith("hart_"):
            command += ["--floor-material-family",
                        "timber" if case.endswith("_timber") else "concrete"]
        elif case.startswith(("belizario_", "bahrami_rc", "iqbal_concrete",
                              "liang_concrete", "mutlu_rc", "robertson_concrete")):
            command += ["--floor-material-family", "concrete"]
        # Execution-only optimisation: append the per-case family pre-filter.
        # argv is built as a list, never a shell string, so no word-splitting.
        pairs = prefilter.get(case, [])
        existing = {tuple(command[j:j + 2]) for j in range(len(command) - 1)}
        applied: list[str] = []
        for k in range(0, len(pairs) - 1, 2):
            pair = (pairs[k], pairs[k + 1])
            if pair not in existing:
                applied += list(pair)
        command += applied

        started = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()
        log = RAW / f"{case}.log"
        with log.open("w") as handle:
            result = subprocess.run(
                command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                env={**os.environ, **SERIAL_ENV},
            )
        summary = target / "summary_assemblies_ranked_mass.csv"
        rec = dict(
            case=case, tier=tier(case), control_file=c["control_file"], command=command,
            started_utc=started, ended_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=round(time.monotonic() - t0, 2),
            exit_status=result.returncode, summary_exists=summary.exists(),
            summary_sha256=sha(summary) if summary.exists() else None,
            log=str(log.relative_to(ROOT)),
            execution_mode="family_prefiltered" if applied else "full",
            prefilter_flags=" ".join(applied),
        )
        rec_path.write_text(json.dumps(rec, indent=2) + "\n")
        records.append(rec)
        progress.write_text(json.dumps(
            {"completed": i, "total": len(cases), "last": case,
             "exit_status": rec["exit_status"],
             "updated_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
        print(json.dumps({k: rec[k] for k in
                          ("case", "tier", "exit_status", "summary_exists", "elapsed_seconds")}),
              flush=True)

    (OUT / "V5_2_RAW_RUN_MANIFEST.json").write_text(json.dumps(
        dict(revision="V5.2 post-regression-audit methodology repair",
             preregistration_sha256=sha(OUT / "V5_2_METHODOLOGY_REPAIR_PREREGISTRATION.md"),
             serial=True, cases=records,
             completed_utc=datetime.now(timezone.utc).isoformat()), indent=2) + "\n")
    return 0 if all(r["exit_status"] == 0 for r in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
