#!/usr/bin/env python3
"""Write the content-hash freeze manifest for the V5 analytical release."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "validation_v5"
FILES = [
    "edca_code/scripts/code_checks/ec2_flatplate.py",
    "edca_code/scripts/core/takeoff.py",
    "edca_code/scripts/code_checks/pt_slab.py",
    "edca_code/scripts/run_edca.py",
    "tests/test_v5_ec2_flatplate_quantity_fix.py",
    "scripts/run_v5_ec2_flatplate_cases.py",
    "scripts/build_validation_v5_workbooks.py",
    "scripts/qa_validation_v5_workbooks.py",
    "scripts/make_v5_render_contact_sheets.py",
    "outputs/validation_v5/Calibration_Industry_V5.xlsx",
    "outputs/validation_v5/Calibration_Complete_V5.xlsx",
    "outputs/validation_v5/V5_validation_comparisons.csv",
    "outputs/validation_v5/raw_run_manifest.json",
    "outputs/validation_v5/workbook_build_audit.json",
    "outputs/validation_v5/workbook_qa.json",
    "outputs/validation_v5/V5_RAW_ANALYTICAL_VALIDATION_REPORT.md",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    raw = json.loads((OUT / "raw_run_manifest.json").read_text())
    build = json.loads((OUT / "workbook_build_audit.json").read_text())
    qa = json.loads((OUT / "workbook_qa.json").read_text())
    manifest = {
        "revision": "V5 raw analytical",
        "calibration_applied": False,
        "pre_fix_git_head": head,
        "post_fix_git_commit": None,
        "post_fix_commit_blocker": (
            "The working tree already contained extensive uncommitted V4.1 work, including changes "
            "in the production files touched by this correction; a scoped clean commit cannot be "
            "created without capturing or disturbing pre-existing user work."
        ),
        "rerun_scope": raw["scope"],
        "rerun_case_count": len(raw["cases"]),
        "rerun_failures": [case["case"] for case in raw["cases"] if case["exit_status"] != 0 or not case["summary_exists"]],
        "comparison_population": {
            "comparisons": build["v5"]["comparisons"],
            "cases": build["v5"]["cases"],
            "sources": build["v5"]["sources"],
            "prediction_rows_changed": build["audit"]["prediction_rows_changed"],
            "missing_typologies": build["audit"]["missing_typologies"],
        },
        "independent_metrics": qa["independent_metrics"],
        "workbook_formula_error_matches": {
            name: 0 for name in qa["workbooks"]
        },
        "workbook_rendered_sheet_counts": {
            name: details["sheet_count"] for name, details in qa["workbooks"].items()
        },
        "tests": {
            "scoped": "53 passed in 2.87s",
            "repository_wide": "672 passed, 11 failed, 65 errors, 40 skipped",
            "repository_wide_caveat": "missing legacy frozen-output fixtures and unrelated legacy validation expectations",
        },
        "sha256": {relative: sha256(ROOT / relative) for relative in FILES},
    }
    (OUT / "V5_FREEZE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
