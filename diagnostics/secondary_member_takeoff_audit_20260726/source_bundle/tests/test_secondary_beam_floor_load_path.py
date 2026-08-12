import math
from pathlib import Path

import pandas as pd
import pytest

from edca_code.scripts.core.assembly_summary import (
    _filter_beams_sw,
    _floor_self_weight_kpa,
    build_assembly_rankings,
)


def _floor(**overrides):
    row = {
        "system_variant": "clt_test",
        "system_family": "clt_test_family",
        "floor_category": "timber",
        "category": "timber",
        "floor_type": "clt_floor",
        "type": "clt_floor",
        "material_family": "timber",
        "unit": "metric",
        "max_span": 3.0,
        "secondary_beam_spacing_m": 2.0,
        "beam_requirements": "secondary",
        "needs_secondary_beam": False,
        "pass_overall": True,
        "carbon_per_m2": 10.0,
        "demand_factored_load_kpa": 10.0,
        "demand_total_unfactored_kpa": 8.0,
        "demand_span_m": 6.0,
        "demand_trib_width_m": 6.0,
        "demand_storeys": 2,
        "overall_depth": 0.12,
        "timber_volume": 0.12,
        "material_timber_id": "klh_clt",
    }
    row.update(overrides)
    return pd.Series(row)


def _beams():
    return pd.DataFrame(
        [
            {
                "system_variant": "light_steel",
                "system_family": "steel",
                "material_family": "steel",
                "pass_overall": True,
                "pass_overall_secondary": True,
                "can_be_primary": True,
                "can_be_secondary": True,
                "carbon_per_m2": 1.0,
                "moment_capacity": 91.0,
                "shear_capacity": 9999.0,
                "beam_depth": 0.5,
                "steel_volume": 0.001,
                "eval_span_x_m": 6.0,
                "eval_span_y_m": 6.0,
                "demand_span_m": 6.0,
                "demand_trib_width_m": 6.0,
            },
            {
                "system_variant": "heavy_steel",
                "system_family": "steel",
                "material_family": "steel",
                "pass_overall": True,
                "pass_overall_secondary": True,
                "can_be_primary": True,
                "can_be_secondary": True,
                "carbon_per_m2": 2.0,
                "moment_capacity": 500.0,
                "shear_capacity": 9999.0,
                "beam_depth": 0.5,
                "steel_volume": 0.002,
                "eval_span_x_m": 6.0,
                "eval_span_y_m": 6.0,
                "demand_span_m": 6.0,
                "demand_trib_width_m": 6.0,
            },
        ]
    )


def _columns():
    return pd.DataFrame(
        [
            {
                "system_variant": "steel_column",
                "system_family": "steel_column",
                "material_family": "steel",
                "carbon_per_m2": 1.0,
                "pass_overall": True,
                "axial_capacity": 999999.0,
                "maximum_story_count": 20,
                "steel_volume": 0.01,
            }
        ]
    )


def _rank_one(floor_row, **kwargs):
    result = build_assembly_rankings(
        pd.DataFrame([floor_row]),
        _beams(),
        _columns(),
        None,
        total_gfa_m2=720.0,
        passing_only=True,
        steel_beam_sls_checks=False,
        **kwargs,
    )
    assert not result.empty
    complete = result[result["assembly_complete"].fillna(False)]
    assert not complete.empty
    return complete.iloc[0]


def test_hc_swt_reaches_secondary_beam_without_deriving_again():
    row = _floor(
        floor_category="precast",
        category="precast",
        floor_type="hollowcore",
        type="hollowcore",
        material_family="precast",
        swt=249.830472,
        floor_load_unit="kg/m2",
        concrete_volume=0.102083,
        material_concrete_id="concrete",
        max_span=2.55,
        secondary_beam_spacing_m=1.65,
    )
    swt, source = _floor_self_weight_kpa(row)
    assert source == "swt_kg_per_m2"
    assert math.isclose(swt, 249.830472 * 9.81 / 1000.0, rel_tol=1e-9)


def test_clt_missing_swt_is_derived_from_canonical_timber_density():
    swt, source = _floor_self_weight_kpa(_floor(swt=0.0))
    assert source == "derived_from_material_volume:klh_clt"
    assert math.isclose(swt, 0.12 * 480.0 * 9.81 / 1000.0, rel_tol=1e-9)


def test_zero_or_missing_slab_self_weight_is_explicitly_zero():
    swt, source = _floor_self_weight_kpa(_floor(timber_volume=0.0, swt=0.0))
    assert swt == 0.0
    assert source == "missing_or_zero_swt"


def test_secondary_load_is_applied_exactly_once():
    row = _rank_one(_floor(swt=249.830472, floor_load_unit="kg/m2", timber_volume=0.0))
    expected_swt = 249.830472 * 9.81 / 1000.0
    expected_uls = 10.0 + 1.35 * expected_swt
    assert math.isclose(row["beam_design_uls_load_kpa"], expected_uls, rel_tol=1e-9)
    assert math.isclose(row["secondary_beam_design_line_load_kn_m"], expected_uls * 2.0, rel_tol=1e-9)


def test_unrelated_beamless_floor_has_no_secondary_beam():
    row = _floor(
        beam_requirements="none",
        floor_type="flat_slab",
        type="flat_slab",
        floor_category="rc",
        category="rc",
        material_family="concrete",
        concrete_volume=0.2,
        material_concrete_id="concrete",
        timber_volume=0.0,
        swt=0.0,
        max_span=8.0,
    )
    result = build_assembly_rankings(
        pd.DataFrame([row]),
        _beams(),
        _columns(),
        None,
        total_gfa_m2=720.0,
        passing_only=True,
    )
    complete = result[result["assembly_complete"].fillna(False)]
    assert not complete.empty
    assert complete.iloc[0]["secondary_beam_required"] == False


def test_secondary_tributary_width_and_span_are_preserved():
    row = _rank_one(_floor(secondary_beam_spacing_m=2.0, demand_span_m=6.0, demand_trib_width_m=7.5))
    assert row["secondary_beam_design_tributary_width_m"] == 2.0
    assert row["secondary_beam_span_m"] == 7.5


def test_increasing_slab_dead_load_cannot_select_lighter_section():
    light = _rank_one(_floor(swt=0.0, timber_volume=0.0))
    heavy = _rank_one(_floor(swt=249.830472, floor_load_unit="kg/m2", timber_volume=0.0))
    assert light["secondary_beam_variant"] == "light_steel"
    assert heavy["secondary_beam_variant"] == "heavy_steel"


def test_filter_line_load_includes_clt_slab_self_weight_once():
    floor_row = _floor()
    swt, _ = _floor_self_weight_kpa(floor_row)
    base = _filter_beams_sw(_beams(), 10.0, secondary=True, floor_row=floor_row, steel_sls_checks=False)
    with_clt = _filter_beams_sw(_beams(), 10.0 + 1.35 * swt, secondary=True, floor_row=floor_row, steel_sls_checks=False)
    assert "light_steel" in set(base["system_variant"])
    assert "light_steel" not in set(with_clt["system_variant"])


def test_secondary_takeoff_defaults_to_normalized_and_opt_in_is_explicit():
    default = _rank_one(_floor())
    normalized = _rank_one(_floor(), secondary_beam_takeoff_mode="normalized")
    explicit = _rank_one(_floor(), secondary_beam_takeoff_mode="explicit_fixed_area")

    pd.testing.assert_series_equal(default, normalized, check_names=False)
    assert default["secondary_beam_takeoff_mode"] == "normalized"
    assert explicit["secondary_beam_takeoff_mode"] == "explicit_fixed_area"
    assert explicit["secondary_beam_variant"] == normalized["secondary_beam_variant"]
    assert explicit["secondary_beam_physical_segments_per_floor"] > 0
    assert explicit["secondary_beam_physical_length_m_per_floor"] > 0


def test_no_released_warneford_control_opts_into_explicit_takeoff():
    root = Path(__file__).resolve().parents[1]
    for span in ("6.6", "7.5", "9.0"):
        text = (root / "setup" / "control_files" / f"control_file_warneford_{span}.yaml").read_text()
        assert "SECONDARY_BEAM_TAKEOFF_MODE" not in text


def test_invalid_secondary_takeoff_mode_fails_clearly():
    with pytest.raises(ValueError, match="secondary_beam_takeoff_mode"):
        _rank_one(_floor(), secondary_beam_takeoff_mode="silently_wrong")
