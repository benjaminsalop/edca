"""Record a synthetic (not validation) admission preflight and partial hashes.

This is NOT a validation runner or a release-freeze script. Exit 2 means the
required PT transfer/final-deflection capability has not been demonstrated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edca_code.scripts.code_checks.aci_rc_beam import check_aci_rc_beam
from edca_code.scripts.code_checks.pt_slab import check_pt_slab
from edca_code.scripts.early_design_assumptions.independent_rc_pt_space import (
    enumerate_rc_geometry, enumerate_pt_thickness_in,
)


def main() -> int:
    rc_inputs = dict(h_m=.2, b_m=.3, L_m=6., g_k=3., q_k=1.)
    pt_inputs = dict(h_m=.15, L_m=6., w_self_kpa=3.54, w_sdl_kpa=1., code_family="ACI")
    rc = check_aci_rc_beam(**rc_inputs, log_messages=False)
    pt = check_pt_slab(**pt_inputs, log_messages=False)
    paths = [
        "outputs/validation_v5_1/INDEPENDENT_ACI_RC_PT_DESIGN_SPACE_SPECIFICATION.md",
        "outputs/validation_v5_1/AUTHOR_DECISIONS_AND_IMPLEMENTATION_RECORD.md",
        "edca_code/scripts/run_edca.py",
        "edca_code/scripts/code_checks/aci_rc_beam.py",
        "edca_code/scripts/code_checks/pt_slab.py",
        "edca_code/scripts/core/component_summary_io.py",
        "edca_code/scripts/early_design_assumptions/independent_rc_pt_space.py",
        "tests/test_v5_1_component_summary_io.py",
        "tests/test_v5_1_independent_design_space.py",
        "outputs/validation_v5_1/implementation_tests.xml",
        "scripts/check_v5_1_admission_readiness.py",
    ]
    missing_pt = [key for key in ("initial_transfer_stress_pass", "final_deflection_pass") if key not in pt]
    record = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "status": "BLOCKED_ADMISSION_CAPABILITY",
        "is_production_freeze": False,
        "is_run_manifest": False,
        "validation_runs_started": 0,
        "candidate_generation_connected_to_production": False,
        "synthetic_probe_not_a_validation_case": True,
        "rc": {"inputs": rc_inputs, "result": rc},
        "pt": {"inputs": pt_inputs, "result": pt, "required_result_fields_absent": missing_pt},
        "synthetic_geometry_example_not_case_candidate_freeze": {
            "span_m": 6.096, "tributary_width_m": 1.2192,
            "rc": [vars(row) for row in enumerate_rc_geometry(span_m=6.096, tributary_width_m=1.2192)],
            "pt_thicknesses_in": enumerate_pt_thickness_in(span_m=6.096),
        },
        "sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths},
    }
    out = ROOT / "outputs/validation_v5_1/ADMISSION_PREFLIGHT_AND_PARTIAL_HASHES.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({
        "status": record["status"], "record": str(out),
        "rc_success": rc["success"], "rc_deflection_pass": rc["deflection_pass"],
        "pt_success": pt["success"], "pt_checks_absent": missing_pt,
    }, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
