#!/usr/bin/env python3
"""Freeze the exact corrected analytical state without running EDCA.

This script is intentionally read-only with respect to production methodology.
It writes a reproducibility manifest and the current tracked working-tree patch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, text=True, capture_output=True
    ).stdout


def _files(patterns: list[str]) -> list[Path]:
    found: set[Path] = set()
    for pattern in patterns:
        found.update(path for path in ROOT.glob(pattern) if path.is_file())
    return sorted(found)


def _record_files(paths: list[Path]) -> list[dict[str, str]]:
    return [
        {"path": str(path.relative_to(ROOT)), "sha256": _sha256(path)}
        for path in paths
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "diagnostics" / "corrected_analytical_baseline_v2",
    )
    parser.add_argument(
        "--run-command",
        default=None,
        help="Exact command used for the pipeline, if known. It is recorded only.",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    patch = _git("diff", "--binary")
    status = _git("status", "--short")
    commit = _git("rev-parse", "HEAD").strip()
    commit_meta = _git("log", "-1", "--format=%aI%n%s").splitlines()
    patch_path = out / "working_tree.patch"
    patch_path.write_text(patch)

    production_files = _files([
        "edca_code/scripts/run_edca.py",
        "edca_code/scripts/core/design_loads.py",
        "edca_code/scripts/core/loads.py",
        "edca_code/scripts/core/assembly_summary.py",
        "edca_code/scripts/core/takeoff.py",
        "edca_code/scripts/code_checks/*.py",
        "edca_code/scripts/early_design_assumptions/*.py",
    ])
    validation_files = _files([
        "scripts/freeze_corrected_analytical_baseline_v2.py",
        "scripts/postprocess_corrected_baseline_v2.py",
        "PRODUCTION_REACHABILITY_20260825.md",
        "STRUCTURAL_METHODOLOGY_AUDIT.md",
        "STRUCTURAL_IMPLEMENTATION_20260825.md",
    ])
    configuration_files = _files([
        "setup/control_files/*.yaml",
        "inputs/source/presets/loads/*.yaml",
        "inputs/canonical/*systems.csv",
        "inputs/canonical/materials.csv",
    ])
    entry = ROOT / "edca_code/scripts/run_edca.py"
    entry_text = entry.read_text()
    calibration_disabled = "_mass_calibration_config = None" in entry_text

    manifest = {
        "baseline_name": "Corrected Analytical Baseline V2",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(ROOT),
        "production_entry_point": "edca_code/scripts/run_edca.py::main",
        "pipeline_command_recorded": args.run_command,
        "git": {
            "commit": commit,
            "commit_timestamp": commit_meta[0] if commit_meta else None,
            "commit_subject": commit_meta[1] if len(commit_meta) > 1 else None,
            "working_tree_status": status.splitlines(),
            "working_tree_patch": str(patch_path),
            "working_tree_patch_sha256": _sha256(patch_path),
        },
        "calibration": {
            "fitted_numeric_mass_calibration_enabled": False,
            "verified_by_source": calibration_disabled,
            "production_behavior": (
                "run_edca.main sets _mass_calibration_config=None and logs a warning "
                "when empirical calibration is requested."
            ),
        },
        "important_enabled_design_assumptions": {
            "gravity_load_ownership": "Characteristic G/Q held separately; EC 1.35G+1.5Q and ASCE 1.2D+1.6L.",
            "floor_self_weight": "Added once as a permanent action in assembly design loads.",
            "steel_scope": "AISC/ASCE is not checked with EC3; EC steel needs verified full restraint; Class 4 and unrestrained members fail closed.",
            "columns": "EC2 first-order non-slender domain; ACI tied gravity axial-only domain; staged detailing allowance fields.",
            "flat_plate": "Preliminary coefficient/depth envelope is labelled early-design assumption; EC2 resistance/punching remains separate.",
            "legacy_slab_diagnostics": "Dimensionally corrected and screed excluded from structural effective depth; not in default selection path.",
            "validation_leakage": "Fixed-condition cellular/composite catalog generators are disabled.",
        },
        "production_file_hashes": _record_files(production_files),
        "validation_tool_file_hashes": _record_files(validation_files),
        "configuration_file_hashes": _record_files(configuration_files),
    }
    manifest_path = out / "baseline_v2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "README.md").write_text(
        "# Corrected Analytical Baseline V2\n\n"
        "This directory freezes the analytical state used by the corrected pipeline. "
        "`working_tree.patch` plus the file hashes in `baseline_v2_manifest.json` are required "
        "to reproduce it. It does not contain validation metrics or fitted calibration.\n"
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
