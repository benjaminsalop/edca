"""Hand-checkable regressions for the implemented methodology corrections."""
from __future__ import annotations

import inspect
import math

import pandas as pd

from edca_code.scripts.code_checks import ec2_flatplate
from edca_code.scripts.early_design_assumptions import flat_plate as flat_plate_assumptions
from edca_code.scripts.code_checks.cellular_beam import check_cellular_beam
from edca_code.scripts.code_checks.continuousslab import Material, flexural_design, slab_dimensions
from edca_code.scripts.code_checks.rc_column import check_rc_column
from edca_code.scripts.code_checks.steel_beam import check_steel_beam
from edca_code.scripts.core.assembly_summary import _column_raw_quantity_per_m2
from edca_code.scripts import run_edca


def test_legacy_slab_rebar_matches_dimensional_equilibrium():
    material = Material(material_id="hand-check", f_ck_MPa=30.0, f_yk_MPa=500.0, gamma_s=1.15)
    result = flexural_design(
        ultimate_load_kN_m2=10.0,
        span_m=5.0,
        effective_depth_m=0.17,
        material=material,
    )
    moment_nmm = result["end_moment_kNm_per_m"] * 1e6
    expected_as_mm2 = moment_nmm / (result["z_mm"] * (500.0 / 1.15))
    assert math.isclose(result["required_ext_reinforcement"], expected_as_mm2, rel_tol=1e-12)


def test_proposed_slab_rebar_hand_check_has_consistent_units():
    moment_knm = 20.0
    z_mm = 150.0
    fyd_mpa = 500.0 / 1.15
    expected_as_mm2 = moment_knm * 1e6 / (z_mm * fyd_mpa)
    assert math.isclose(expected_as_mm2, 306.6666666666667, rel_tol=1e-12)


def test_nonstructural_screed_does_not_increase_effective_depth():
    without = slab_dimensions(0.20, 0.0, 0.012, 0.025, 0.010, 5.0, 0.20)
    with_screed = slab_dimensions(0.20, 0.05, 0.012, 0.025, 0.010, 5.0, 0.20)
    assert math.isclose(with_screed["effective_depth_m"], without["effective_depth_m"], rel_tol=1e-12)
    proposed_effective_depth = 0.20 - max(0.012, 0.025) - 0.010 - 0.012 / 2.0
    assert math.isclose(without["effective_depth_m"], proposed_effective_depth, rel_tol=1e-12)


def test_column_takeoff_does_not_apply_a_second_detailing_multiplier():
    row = pd.Series({"rebar_volume": 0.01, "rebar_volume_analytical": 0.016, "unit": "metric"})
    actual = _column_raw_quantity_per_m2(
        row, "rebar", storey_height_m=3.0, column_density_per_m2=0.10
    )
    expected_if_input_is_already_detailed = 0.016 * 3.0 * 0.10
    assert math.isclose(actual, expected_if_input_is_already_detailed, rel_tol=1e-12)


def _steel_beam(fully_restrained: bool):
    return check_steel_beam(
        section_name="hand-check",
        A_cm2=69.0,
        h_mm=402.6,
        b_mm=177.7,
        t_w_mm=7.7,
        t_f_mm=10.9,
        I_y_cm4=18700.0,
        W_pl_y_cm3=1050.0,
        L_m=9.0,
        g_k_kNm=8.0,
        q_k_kNm=4.0,
        fully_restrained=fully_restrained,
    )


def test_unrestrained_steel_beam_fails_closed_without_ltb_inputs():
    restrained = _steel_beam(True)
    unrestrained = _steel_beam(False)
    assert restrained["success"] is True
    assert unrestrained["success"] is False
    assert unrestrained["M_b_Rd_kNm"] == 0.0
    assert "LTB" in unrestrained["error"]


def test_cellular_deflection_uses_explicit_sls_not_uls_action():
    base = dict(
        parent_depth_mm=700.0,
        parent_web_thickness_mm=12.0,
        parent_flange_width_mm=300.0,
        parent_flange_thickness_mm=20.0,
        parent_Zx_mm3=8.0e6,
        parent_Ix_mm4=2.0e9,
        L_m=12.0,
        log_messages=False,
    )
    one = check_cellular_beam(**base, w_uls_kN_per_m=10.0, w_sls_kN_per_m=8.0)
    two = check_cellular_beam(**base, w_uls_kN_per_m=20.0, w_sls_kN_per_m=8.0)
    assert math.isclose(two["deflection_mm"], one["deflection_mm"], rel_tol=1e-12)
    assert math.isclose(two["Mu_kNm"], 2.0 * one["Mu_kNm"], rel_tol=1e-12)


def test_slender_rc_column_is_rejected_until_second_order_design_exists():
    result = check_rc_column(
        h_m=0.20,
        b_m=0.20,
        clear_height_m=5.0,
        N_Ed_kN=250.0,
        M_02_kNm=10.0,
        log_messages=False,
    )
    assert result["is_slender"] is True
    assert result["success"] is False


def test_flatplate_coefficients_are_owned_by_explicit_assumption_layer():
    source = inspect.getsource(ec2_flatplate._ddm_one_direction_ec2)
    assert "0.26 * Mo" not in source
    assert "preliminary_longitudinal_moment_envelope" in source
    assert "not_an_ec2_analysis_provision" in flat_plate_assumptions.ANALYSIS_BASIS
    result = ec2_flatplate.check_ec2_flat_plate(
        h_m=0.25, l1_m=6.0, l2_m=7.0, c1_m=0.4, c2_m=0.5,
        g_k_kPa=4.0, q_k_kPa=3.0, log_messages=False,
    )
    assert result["analysis_layer"] == "early_design_engineering_assumptions"
    assert result["analysis_basis"] == flat_plate_assumptions.ANALYSIS_BASIS


def test_fixed_condition_derived_beam_generators_are_disabled_and_leak_free():
    cellular = inspect.getsource(run_edca._add_cellular_beam_options)
    composite = inspect.getsource(run_edca._add_composite_primary_beam_options)
    assert "35.959182336" not in cellular
    assert "69.003" not in composite
    for forbidden in ("Zeitz", "Warneford", "MKA", "Hawkins", "Kumar"):
        assert forbidden not in cellular
        assert forbidden not in composite
    seed = pd.DataFrame([{"system_variant": "plain"}])
    assert run_edca._add_cellular_beam_options(seed).equals(seed)
    assert run_edca._add_composite_primary_beam_options(seed).equals(seed)


def test_production_entry_disables_numeric_mass_calibration():
    source = inspect.getsource(run_edca.main)
    assert "_mass_calibration_config = None" in source
    assert "load_mass_calibration_config" not in source
