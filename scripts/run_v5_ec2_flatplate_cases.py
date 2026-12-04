#!/usr/bin/env python3
"""Rerun every frozen V4.1 case capable of selecting an EC2 flat plate.

This is a raw analytical rerun. It never supplies a mass-calibration option.
The frozen case list comes from the V4.1 summary population and includes both
reinforced-punching and bare-concrete controls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "validation_v5" / "raw_runs"
SYSTEMS = [
    "inputs/canonical/floor_variants.parquet",
    "inputs/canonical/beam_variants.parquet",
    "inputs/canonical/column_variants.parquet",
    "inputs/canonical/lateral_variants.parquet",
]
MATERIALS = "inputs/canonical/materials.csv"
OCCUPANCIES = "inputs/canonical/occupancies.csv"

CASES = [
    "bahrami_rc_provisional",
    "belizario_2025_a_5p0", "belizario_2025_a_7p5",
    "belizario_2025_b_5p0", "belizario_2025_b_7p5",
    "belizario_2025_c_5p0", "belizario_2025_c_7p5",
    "belizario_2025_d_5p0", "belizario_2025_d_7p5",
    "belizario_2025_e_5p0", "belizario_2025_e_7p5",
    "belizario_2025_f_5p0", "belizario_2025_f_7p5",
    "belizario_2025_g_5p0", "belizario_2025_g_7p5",
    "hafez_10st_5m_flatslab", "hafez_10st_7p5m_flatslab",
    "hafez_5st_5m_flatslab", "hafez_5st_7p5m_flatslab",
    "hart_001_rc", "hart_002_rc", "hart_004_rc", "hart_005_rc",
    "hart_006_rc", "hart_008_rc", "hart_009_rc", "hart_010_rc",
    "hart_011_rc", "hart_014_rc", "hart_116_rc", "hart_117_rc",
    "hart_118_rc", "hart_119_rc", "hart_120_rc", "hart_121_rc",
    "hart_122_rc", "hart_123_rc", "hart_124_rc", "hart_125_rc",
    "hart_126_rc", "hart_127_rc",
    "iqbal_concrete", "liang_concrete_provisional", "mutlu_rc_provisional",
    "robertson_concrete_provisional", "warneford_6.6", "warneford_7.5",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def control_for(case: str) -> Path:
    if case.startswith("hart_") and case.endswith("_rc"):
        stem = case[:-3]
        return ROOT / "setup" / "control_files" / "hart" / f"control_file_{stem}_PROVISIONAL.yaml"
    if case.startswith("belizario_"):
        return ROOT / "setup" / "control_files" / "belizario" / f"control_file_{case}_PROVISIONAL.yaml"
    controls_root = ROOT / "setup" / "control_files"
    candidates = [
        path for path in controls_root.glob("control_file_*.yaml")
        if path.stem.lower() == f"control_file_{case}".lower()
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one control for {case}, found {candidates}")
    return candidates[0]


def run_case(case: str) -> dict[str, object]:
    control = control_for(case)
    out_dir = OUT_ROOT / case
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "edca_code/scripts/run_edca.py",
        "--control", str(control.relative_to(ROOT)),
        "--systems", *SYSTEMS,
        "--materials", MATERIALS,
        "--occupancies", OCCUPANCIES,
        "--no-sweep",
        "--summary-only",
        "--out", str(out_dir.relative_to(ROOT)),
    ]
    if case.startswith((
        "belizario_", "hart_", "bahrami_rc", "iqbal_concrete",
        "liang_concrete", "mutlu_rc", "robertson_concrete",
    )):
        command.extend(["--floor-material-family", "concrete"])

    started = time.time()
    log_path = OUT_ROOT / f"{case}.log"
    with log_path.open("w") as log:
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": str(ROOT), "MPLCONFIGDIR": "/tmp/edca-mpl-cache"},
        )
    summary = out_dir / "summary_assemblies_ranked_mass.csv"
    detail = out_dir / "summary_assemblies_ranked_mass_calibration_detail.csv"
    record: dict[str, object] = {
        "case": case,
        "control_file": str(control.relative_to(ROOT)),
        "control_sha256": sha256(control),
        "command": command,
        "exit_status": result.returncode,
        "duration_s": round(time.time() - started, 1),
        "summary_exists": summary.exists(),
        "summary_sha256": sha256(summary) if summary.exists() else None,
        "calibration_detail_exists": detail.exists(),
        "calibration_detail_sha256": sha256(detail) if detail.exists() else None,
        "log": str(log_path.relative_to(ROOT)),
    }
    print(json.dumps({k: record[k] for k in ("case", "exit_status", "duration_s", "summary_exists")}), flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case", action="append", choices=CASES, dest="selected_cases")
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    selected_cases = args.selected_cases or CASES
    for case in selected_cases:
        control_for(case)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        records = list(pool.map(run_case, selected_cases))

    manifest_path = OUT_ROOT.parent / "raw_run_manifest.json"
    if args.selected_cases and manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        by_case = {record["case"]: record for record in prior.get("cases", [])}
        by_case.update({record["case"]: record for record in records})
        records = [by_case[case] for case in CASES if case in by_case]

    manifest = {
        "revision": "V5 raw analytical",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "calibration_requested": False,
        "scope": "all 47 frozen V4.1 cases capable of selecting an EC2 flat plate",
        "production_file_sha256": {
            path: sha256(ROOT / path)
            for path in [
                "edca_code/scripts/code_checks/ec2_flatplate.py",
                "edca_code/scripts/core/takeoff.py",
                "edca_code/scripts/code_checks/pt_slab.py",
                "edca_code/scripts/run_edca.py",
            ]
        },
        "input_sha256": {
            path: sha256(ROOT / path) for path in SYSTEMS + [MATERIALS, OCCUPANCIES]
        },
        "cases": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    failures = [record["case"] for record in records if record["exit_status"] != 0 or not record["summary_exists"]]
    print(f"manifest={manifest_path.relative_to(ROOT)} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
