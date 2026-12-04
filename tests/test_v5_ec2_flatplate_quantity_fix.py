"""V5 regressions for the scoped EC2 flat-plate quantity corrections."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from edca_code.scripts.code_checks.aci_flatplate import check_aci_flat_plate_ddm
from edca_code.scripts.code_checks.ec2_flatplate import check_ec2_flat_plate
from edca_code.scripts.code_checks.ec2_two_way_slab import check_ec2_two_way_slab
from edca_code.scripts.code_checks.pt_slab import check_pt_slab
from edca_code.scripts.core.carbon import load_materials_table
from edca_code.scripts.core.takeoff import bom_per_m2_from_system_row
from edca_code.scripts.run_edca import (
    _enforce_rebar_physical_limits,
    _evaluate_component_carbon,
)


def _ec2_plate(*, sdl_kpa: float, ll_kpa: float) -> dict:
    return check_ec2_flat_plate(
        h_m=0.300,
        l1_m=6.6,
        l2_m=6.6,
        c1_m=0.4572,
        c2_m=0.4572,
        g_k_kPa=0.300 * 24.0 + sdl_kpa,
        q_k_kPa=ll_kpa,
        f_ck_MPa=30.0,
        f_yk_MPa=500.0,
        log_messages=False,
    )


def test_outer_control_perimeter_is_converted_from_mm_to_m_before_radial_spacing():
    result = _ec2_plate(sdl_kpa=2.5, ll_kpa=4.0)
    expected_mm = result["qEd_kPa"] * (
        6.6 * 6.6
        - (0.4572**2 + 4.0 * result["d_m"] * (2.0 * 0.4572) + 4.0 * math.pi * result["d_m"] ** 2)
    ) * 1000.0 / (result["vRd_c_MPa"] * result["d_m"] * 1000.0)
    assert result["punching_u_out_eff_mm"] == pytest.approx(expected_mm)
    assert result["punching_u_out_eff_m"] == pytest.approx(expected_mm / 1000.0)


def test_former_thousands_of_perimeters_are_now_geometry_scale():
    result = _ec2_plate(sdl_kpa=2.5, ll_kpa=4.0)
    sr_m = 0.75 * result["d_m"]
    expected = max(
        2,
        math.ceil((result["punching_u_out_eff_m"] / (2.0 * math.pi) - 1.5 * result["d_m"]) / sr_m),
    )
    assert result["punching_n_perimeters"] == expected
    assert 2 <= result["punching_n_perimeters"] <= 20


def test_punching_steel_mass_includes_physical_vertical_leg_length():
    result = _ec2_plate(sdl_kpa=2.5, ll_kpa=4.0)
    expected_volume = (
        result["punching_Asw_mm2_per_perimeter"]
        * 1e-6
        * result["punching_leg_length_m"]
        * result["punching_n_perimeters"]
    )
    assert result["punching_leg_length_m"] == pytest.approx(result["d_m"] - 2.0 * 0.025)
    assert result["punching_steel_volume_m3_per_column"] == pytest.approx(expected_volume)
    assert result["punching_steel_kg_per_column"] == pytest.approx(expected_volume * 7850.0)


def test_extreme_flat_plate_path_now_has_plausible_total_reinforcement_fraction():
    materials = load_materials_table("inputs/canonical/materials.csv").set_index("material_id")
    row = pd.DataFrame([{
        "component": "floor",
        "component_type": "floor",
        "system_variant": "ec_cip_flatplate_300_v5_test",
        "system_family": "ec_cip_flatplate_300",
        "floor_type": "flat_slab",
        "beam_requirements": "none",
        "unit": "metric",
        "slab_depth": 300.0,
        "overall_depth": 300.0,
        "concrete_volume": 0.300,
        "rebar_volume": 0.003262,
        "material_concrete_id": "concrete",
        "material_rebar_id": "rebar",
    }])
    evaluated, _ = _evaluate_component_carbon(
        row,
        materials,
        span_x_m=6.6,
        span_y_m=6.6,
        required_loads={"max_sdl": 2.5, "max_ll": 4.0},
        trib_width_m=6.6,
    )
    result = evaluated.iloc[0]
    assert result["ec2_punching_reinforcement_kg_per_m2"] > 0.0
    assert result["rebar_volume_per_m2"] / result["concrete_volume_per_m2"] < 0.04


def test_lighter_bare_concrete_plate_is_numerically_unchanged():
    result = _ec2_plate(sdl_kpa=1.0, ll_kpa=2.5)
    assert result["punching_pass"] is True
    assert result["punching_n_perimeters"] == 0
    assert result["punching_steel_kg_per_column"] == 0.0
    assert result["rebar_volume_m3_per_m2"] == pytest.approx(0.0019756391791527542)


def test_non_flat_plate_reinforcement_is_unchanged():
    result = check_ec2_two_way_slab(
        h_m=0.275, lx_m=6.6, ly_m=6.6, g_k=1.0, q_k=5.0,
        f_ck_MPa=30.0, f_yk_MPa=500.0,
    )
    assert result["rebar_volume_m3_per_m2"] == pytest.approx(0.0009555100863263458)


def test_aci_flat_plate_reinforcement_is_unchanged():
    result = check_aci_flat_plate_ddm(
        h_m=0.300,
        l1_m=6.6,
        l2_m=6.6,
        c1_m=0.4572,
        c2_m=0.4572,
        g_k_kPa=0.300 * 24.0 + 2.5,
        q_k_kPa=4.0,
        f_ck_MPa=30.0,
        f_yk_MPa=420.0,
        log_messages=False,
    )
    assert result["rebar_volume_m3_per_m2"] == pytest.approx(0.0028254289458164604)


@pytest.mark.parametrize("fraction", [0.14, 0.28])
def test_floor_reinforcement_guard_rejects_impossible_volume_fraction(fraction):
    with pytest.raises(ValueError, match="Physically impossible floor reinforcement"):
        _enforce_rebar_physical_limits({
            "component_type": "floor",
            "system_variant": "impossible_floor",
            "concrete_volume_per_m2": 0.25,
            "rebar_volume_per_m2": 0.25 * fraction,
            "rebar_mass_per_m2": 0.25 * fraction * 7850.0,
        })


def test_floor_reinforcement_guard_permits_plausible_floor():
    _enforce_rebar_physical_limits({
        "component_type": "floor",
        "system_variant": "plausible_floor",
        "concrete_volume_per_m2": 0.25,
        "rebar_volume_per_m2": 0.25 * 0.02,
        "rebar_mass_per_m2": 0.25 * 0.02 * 7850.0,
    })


def test_floor_reinforcement_guard_permits_heavy_but_sub_limit_floor():
    _enforce_rebar_physical_limits({
        "component_type": "floor",
        "system_variant": "aci_heavy_floor_control",
        "concrete_volume_per_m2": 0.2032,
        "rebar_volume_per_m2": 0.01262,
        "rebar_mass_per_m2": 99.0,
    })


def test_authoritative_rebar_volume_precedes_stale_mass():
    bom = bom_per_m2_from_system_row(pd.Series({
        "component": "floor",
        "floor_type": "two_way_slab",
        "concrete_volume": 0.20,
        "rebar_volume": 0.002,
        "rebar_mass_per_m2": 999.0,
        "material_concrete_id": "concrete",
        "material_rebar_id": "rebar",
        "unit": "metric",
    }))
    assert bom["rebar_m3:rebar"] == pytest.approx(0.002)
    assert "rebar_kg:rebar" not in bom


def test_pt_per_square_metre_name_and_legacy_alias_are_identical():
    result = check_pt_slab(
        h_m=0.20, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5,
        code_family="EC", log_messages=False,
    )
    expected = result["A_p_mm2_per_m"] * 1e-6
    assert result["pt_volume_m3_per_m2"] == pytest.approx(expected)
    assert result["pt_volume_m3_per_m"] == pytest.approx(expected)
