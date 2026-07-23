#!/usr/bin/env python3
"""Run all 8 case-study manifests from the current committed code/catalogue state
into a persistent, hash-tracked output directory (outputs/final_runs/<case>).

Writes outputs/final_runs/run_manifest.json recording, per run: git commit hash,
exact command, start/end timestamps, exit status, and sha256 hashes of the
control file and every catalogue/input file used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CASES = [
    "warneford_6.6", "warneford_7.5", "warneford_9.0",
    "ucsb",
    "hawkins", "hawkins_concrete", "hawkins_steel", "hawkins_timber",
    "mka", "mka_A", "mka_B", "mka_C", "mka_D",
    "kumar", "kumar_mt", "kumar_rc", "kumar_steel",
    "zeitz", "zeitz_cellular_steel", "zeitz_mass_timber", "zeitz_precast",
    "zeitz_pt", "zeitz_steel", "zeitz_timber",
    "hafez",
]
SYSTEMS = [
    "inputs/canonical/floor_variants.parquet",
    "inputs/canonical/beam_variants.parquet",
    "inputs/canonical/column_variants.parquet",
    "inputs/canonical/lateral_variants.parquet",
]
MATERIALS = "inputs/canonical/materials.csv"
OCCUPANCIES = "inputs/canonical/occupancies.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root", default="outputs/final_runs",
        help="Output directory (relative to repo root) for the 8 case manifests. "
             "Defaults to outputs/final_runs (the frozen release location).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove --out-root before running so stale files cannot satisfy the audit.",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = REPO / out_root
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    input_hashes = {p: sha256(REPO / p) for p in SYSTEMS + [MATERIALS, OCCUPANCIES]}

    manifest_records = []
    for case in CASES:
        control_file = f"setup/control_files/control_file_{case}.yaml"
        control_hash = sha256(REPO / control_file)
        out_dir = out_root / case
        cmd = [
            sys.executable, "edca_code/scripts/run_edca.py",
            "--control", control_file,
            "--systems", *SYSTEMS,
            "--materials", MATERIALS,
            "--occupancies", OCCUPANCIES,
            "--no-sweep",
            "--out", str(out_dir.relative_to(REPO)),
        ]
        start = time.time()
        start_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))
        log_path = out_root / f"{case}.log"
        with open(log_path, "w") as logf:
            result = subprocess.run(
                cmd, cwd=REPO, stdout=logf, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": str(REPO)},
            )
        end = time.time()
        end_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(end))
        summary_path = out_dir / "summary_assemblies_ranked_mass.csv"
        record = {
            "case": case,
            "git_commit": commit,
            "command": " ".join(cmd),
            "start_iso_utc": start_iso,
            "end_iso_utc": end_iso,
            "duration_s": round(end - start, 1),
            "exit_status": result.returncode,
            "control_file": control_file,
            "control_file_sha256": control_hash,
            "input_hashes_sha256": input_hashes,
            "summary_exists": summary_path.exists(),
            "log_path": str(log_path.relative_to(REPO)),
        }
        manifest_records.append(record)
        print(f"{case}: exit={result.returncode} summary_exists={summary_path.exists()} ({record['duration_s']}s)")

    manifest_path = out_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest_records, indent=2))
    print(f"Wrote {manifest_path}")

    failed = [r["case"] for r in manifest_records if not r["summary_exists"]]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
