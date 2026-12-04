"""Run the frozen full affected dependency set, without calibration options."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_v5_1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    freeze_path = OUT / "PRE_RUN_FREEZE.json"
    freeze = json.loads(freeze_path.read_text())
    for name, expected in freeze["sha256"].items():
        if sha(ROOT/name) != expected:
            raise RuntimeError(f"Frozen input/code changed: {name}")
    for c in freeze["cases"]:
        if sha(ROOT/c["control_file"]) != c["control_sha256"]:
            raise RuntimeError(f"Frozen control changed: {c['case']}")
    root_out = OUT/"raw_runs"
    root_out.mkdir(exist_ok=True)
    records = []
    def run(c):
        case = c["case"]
        target = root_out/case
        # Never overwrite a completed attempt; resume only completed hashes.
        record_path = root_out/f"{case}.manifest.json"
        if record_path.exists():
            prior = json.loads(record_path.read_text())
            if prior["freeze_sha256"] != sha(freeze_path):
                raise RuntimeError(f"Different freeze already ran {case}")
            for name, expected in prior["outputs_sha256"].items():
                if sha(ROOT/name) != expected:
                    raise RuntimeError(f"Completed output changed: {name}")
            return prior
        if target.exists():
            raise RuntimeError(f"Partial run directory requires investigation: {target}")
        command = [sys.executable, "edca_code/scripts/run_edca.py", "--control", c["control_file"],
                   "--systems", *[f"inputs/canonical/{part}_variants.parquet" for part in ("floor","beam","column","lateral")],
                   "--materials", "inputs/canonical/materials.csv", "--occupancies", "inputs/canonical/occupancies.csv",
                   "--no-sweep", "--summary-only", "--out", str(target.relative_to(ROOT))]
        if case.startswith("hart_"):
            command += ["--floor-material-family", "timber" if case.endswith("_timber") else "concrete"]
        elif case.startswith(("belizario_", "bahrami_rc", "iqbal_concrete", "liang_concrete", "mutlu_rc", "robertson_concrete")):
            command += ["--floor-material-family", "concrete"]
        started = datetime.now(timezone.utc).isoformat()
        t = time.monotonic()
        log = root_out/f"{case}.log"
        with log.open("w") as handle:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                env={**os.environ,"PYTHONPATH":str(ROOT),"MPLCONFIGDIR":"/tmp/edca-mpl-cache",
                     "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
        summary = target/"summary_assemblies_ranked_mass.csv"
        hashes = {str(p.relative_to(ROOT)):sha(p) for p in target.rglob("*.csv")}
        rec = dict(case=case, control_file=c["control_file"], command=command,
                   started_utc=started, ended_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=round(time.monotonic()-t,2), exit_status=result.returncode,
                   summary_exists=summary.exists(), summary_sha256=sha(summary) if summary.exists() else None,
                   log=str(log.relative_to(ROOT)), log_sha256=sha(log), outputs_sha256=hashes,
                   freeze_sha256=sha(freeze_path), calibration_requested=False)
        record_path.write_text(json.dumps(rec,indent=2)+"\n")
        print(json.dumps({k:rec[k] for k in ("case","exit_status","summary_exists","elapsed_seconds")}),flush=True)
        return rec
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for rec in pool.map(run, freeze["cases"]):
            records.append(rec)
    manifest = dict(revision="V5.1 raw analytical", freeze_sha256=sha(freeze_path), cases=records,
                    calibration_requested=False, completed_utc=datetime.now(timezone.utc).isoformat())
    (OUT/"RAW_RUN_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return 0 if all(r["exit_status"]==0 for r in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
