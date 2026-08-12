import pandas as pd

from scripts.observation_mapping.build_integrated_validation_metrics import _metrics_row
from scripts.observation_mapping.validation_exclusions import EXCLUDED_STATUS, apply_exclusions, calibration_observations


def _mapping():
    return pd.DataFrame([{"case_id": "Warneford_6.6/Steel with Hollow slabs", "component": "secondary_beam_steel", "boundary_classification": "E_UNRESOLVED_COMBINED_PACKAGE", "calibration_eligible": False, "pass_fail_eligible": False, "exclusion_reason": "unresolved package", "mapping_version": "2026-07-28"}])


def _observations(value=100.0, reference=100.0):
    return pd.DataFrame([
        {"case_id": "Warneford_6.6/Steel with Hollow slabs", "component": "secondary_beam_steel", "modeled_quantity": value, "reference_quantity": reference, "signed_error_pct": (value/reference-1)*100, "acceptance_status": "in_band"},
        {"case_id": "Comparable/A", "component": "floor_concrete", "modeled_quantity": 90., "reference_quantity": 100., "signed_error_pct": -10., "acceptance_status": "in_band"},
    ])


def test_category_e_remains_visible_but_is_not_pass_fail_eligible():
    result = apply_exclusions(_observations(), _mapping())
    row = result.iloc[0]
    assert len(result) == 2
    assert row["acceptance_status"] == EXCLUDED_STATUS
    assert not row["calibration_eligible"] and not row["pass_fail_eligible"]


def test_category_e_values_do_not_change_metrics_or_calibration_population():
    a = apply_exclusions(_observations(100., 100.), _mapping())
    b = apply_exclusions(_observations(10000., 1.), _mapping())
    assert _metrics_row("x", a) == _metrics_row("x", b)
    assert _metrics_row("x", a)["n_scored_components"] == 1
    assert _metrics_row("x", a)["n_within_10_pct"] == 1
    assert _metrics_row("x", a)["n_within_20_pct"] == 1


def test_comparable_observation_still_affects_metrics():
    result = apply_exclusions(_observations(), _mapping())
    result.loc[1, "signed_error_pct"] = 25.
    result.loc[1, "acceptance_status"] = "out_of_band"
    metrics = _metrics_row("x", result)
    assert metrics["n_scored_components"] == 1
    assert metrics["mae_pct"] == 25.0


def test_excluded_observation_cannot_enter_factor_fitting_population():
    result = apply_exclusions(_observations(), _mapping())
    fitting = calibration_observations(result)
    assert len(fitting) == 1
    assert fitting.iloc[0]["case_id"] == "Comparable/A"


def test_overlay_preserves_the_input_file_byte_for_byte(tmp_path):
    source = tmp_path / "raw.csv"
    _observations().to_csv(source, index=False)
    before = source.read_bytes()
    apply_exclusions(pd.read_csv(source), _mapping()).to_csv(tmp_path / "annotated.csv", index=False)
    assert source.read_bytes() == before
