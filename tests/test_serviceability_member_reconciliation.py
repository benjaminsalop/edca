from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.build_serviceability_member_results import aggregate_member_results, build


ROOT = Path(__file__).parents[1]
DIAGNOSTICS = ROOT / "diagnostics/secondary_member_takeoff_audit_20260726"


def test_member_level_sweep_reproduces_published_189_case_aggregate():
    properties = pd.read_csv(DIAGNOSTICS / "ub_properties_candidate.csv")
    cols = ["ub_designation", "mass_kg_m", "iy_m4", "wpl_y_m3", "depth_m", "web_thickness_m"]
    detailed = build(properties[cols].sort_values("mass_kg_m").to_dict("records"))
    actual = aggregate_member_results(detailed).sort_values(
        ["family", "nominal_span_m", "lines", "rule_set"]
    ).reset_index(drop=True)
    expected = pd.read_csv(DIAGNOSTICS / "serviceability_layout_sweep.csv").drop(columns="error_pct").sort_values(
        ["family", "nominal_span_m", "lines", "rule_set"]
    ).reset_index(drop=True)
    assert_frame_equal(actual, expected, check_exact=False, rtol=1e-12, atol=1e-10)
