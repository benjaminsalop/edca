"""Hand-checkable V3 preregistered quantity tests; no calibration inputs."""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.code_checks.ec2_flatplate import check_ec2_flat_plate
from edca_code.scripts.core.carbon import load_materials_table
from edca_code.scripts.core.physical_quantity_provisions import floor_physical_quantity_status
from edca_code.scripts.core.takeoff import bom_per_m2_from_system_row
from edca_code.scripts.run_edca import _component_pass_flags, _evaluate_component_carbon


def test_legacy_composite_scalar_is_explicitly_unsupported_not_reused():
    status = floor_physical_quantity_status(pd.Series({
        "floor_type": "composite_deck", "concrete_volume": 0.12, "steel_volume": 0.001,
    }))
    assert status.supported is False
    assert status.status == "COMPOSITE_DECK_PROFILE_REQUIRED"
    with pytest.raises(ValueError, match="COMPOSITE_DECK_PROFILE_REQUIRED"):
        bom_per_m2_from_system_row(pd.Series({"floor_type": "composite_deck", "concrete_volume": 0.12}))


def test_selection_gate_cannot_pick_legacy_composite_scalar():
    catalog = pd.DataFrame([{
        "floor_type": "composite_deck", "system_variant": "legacy", "max_span": 12.0,
        "sdl": 20.0, "ll": 20.0, "concrete_volume": 0.12, "steel_volume": 0.001,
    }])
    class Controls:
        resolved_code_family = "EC"
        num_floors = 1
        fire_resistance_period = 60
    result = _component_pass_flags(
        catalog, "floor", Controls(), [6.0], {"max_sdl": 3.0, "max_ll": 3.0, "max_total": 6.0},
        fire_resistance_minima=False,
    ).iloc[0]
    assert bool(result["pass_physical_quantity"]) is False
    assert bool(result["pass_overall"]) is False


def test_composite_manufacturer_fill_table_hand_calculation():
    # h=120 mm, 60 mm deck: 60 mm above + 29 mm manufacturer CF60 flute fill.
    bom = bom_per_m2_from_system_row(pd.Series({
        "floor_type": "composite_deck", "deck_profile_id": "P60", "deck_gauge_mm": 1.0,
        "deck_sheet_mass_kg_per_m2": 12.0, "slab_depth": 0.060, "deck_depth": 0.060, "overall_depth": 0.120,
        "deck_flute_fill_m3_per_m2": 0.029,
        "material_concrete_id": "concrete", "material_steel_id": "steel",
    }))
    assert bom["concrete:concrete"] == pytest.approx(0.089)
    assert bom["steel_kg:steel"] == pytest.approx(12.0)


def test_composite_above_deck_is_legacy_slab_depth_not_overall_minus_profile():
    row = pd.Series({
        "floor_type": "composite_deck", "unit": "metric", "deck_profile_id": "CF60",
        "deck_gauge_mm": 1.0, "deck_sheet_mass_kg_per_m2": 11.0,
        "slab_depth": .060, "overall_depth": .140, "deck_profile_depth_m": .060,
        "deck_flute_fill_m3_per_m2": .029, "material_concrete_id": "concrete",
        "material_steel_id": "steel",
    })
    assert bom_per_m2_from_system_row(row)["concrete:concrete"] == pytest.approx(.089)


def test_composite_gauge_is_explicit_mm_sanity_checked():
    status = floor_physical_quantity_status(pd.Series({
        "floor_type": "composite_deck", "deck_profile_id": "CF60", "deck_gauge_mm": .001,
        "deck_sheet_mass_kg_per_m2": 11.0, "slab_depth": .060, "overall_depth": .140,
        "deck_profile_depth_m": .060, "deck_flute_fill_m3_per_m2": .029,
    }))
    assert status.status == "COMPOSITE_DECK_GAUGE_OUT_OF_RANGE"


def test_waffle_solid_zone_uses_frozen_drop_panel_rule():
    # 6.6m square, 0.6m mould bays: ceil((6.6/3)/.6)*.6=2.4m;
    # f=2.4²/6.6²=0.13223.  The ribbed volume is 0.19167; solid is 0.400.
    row = pd.Series({
        "floor_type": "waffle_slab", "top_slab_depth": 0.10, "rib_width": 0.10,
        "rib_spacing_x": 0.6, "rib_spacing_y": 0.6, "overall_depth": 0.40,
        "project_span_x_m": 6.6, "project_span_y_m": 6.6,
        "project_floor_area_m2": 6.6**2, "project_interior_column_count": 1,
        "material_concrete_id": "concrete",
    })
    f = 2.4**2 / 6.6**2
    expected = (1.0 - f) * (0.1 + .1*.3/.6 + .1*.3/.6 - .1**2*.3/.6**2) + f * .4
    bom = bom_per_m2_from_system_row(row)
    assert bom["concrete:concrete"] == pytest.approx(expected)


def test_waffle_without_rib_geometry_uses_trusted_catalogue_concrete_volume():
    # Decision (2026-10-04): catalogue-provided concrete volume is trusted; a
    # waffle row lacking rib geometry is no longer rejected for that alone.
    status = floor_physical_quantity_status(pd.Series({
        "floor_type": "waffle_slab", "solid_zone_fraction": 0.25,
        "concrete_volume": 0.20,
    }))
    assert status.supported is True
    assert status.evidence == "catalogue_concrete_volume"


def test_waffle_with_neither_geometry_nor_concrete_volume_is_still_unsupported():
    status = floor_physical_quantity_status(pd.Series({"floor_type": "waffle_slab"}))
    assert status.supported is False
    assert status.status == "WAFFLE_GEOMETRY_AND_COLUMN_LAYOUT_REQUIRED"


def test_waffle_uses_published_product_volume_and_derives_total_depth():
    # ATEX 600 x 150: published ribbed-field volume is 0.28 ft3/ft2.
    # With no columns in the project state, no solid-zone replacement applies.
    row = pd.Series({
        "floor_type": "waffle_slab", "top_slab_depth": .0508,
        "mould_depth_m": .1492256, "overall_depth": .2000256,
        "rib_width": .079375, "rib_spacing_x": .6, "rib_spacing_y": .6,
        "waffle_published_concrete_volume_m3_per_m2": .28 * .3048,
        "material_concrete_id": "concrete", "project_floor_area_m2": 36.0,
        "project_span_x_m": 6.0, "project_span_y_m": 6.0,
        "project_interior_column_count": 0, "project_edge_column_count": 0,
    })
    assert row["overall_depth"] == pytest.approx(row["mould_depth_m"] + row["top_slab_depth"])
    assert bom_per_m2_from_system_row(row)["concrete:concrete"] == pytest.approx(.28 * .3048)


def test_ec2_punching_crushing_failure_is_hard_failure():
    result = check_ec2_flat_plate(
        h_m=0.18, l1_m=8.0, l2_m=8.0, c1_m=0.40, c2_m=0.40,
        g_k_kPa=6.0, q_k_kPa=8.0, log_messages=False,
    )
    assert result["punching_pass"] is False
    assert result["punching_reinforcement_status"] == "EC2_6.4.5(3)_CRUSHING_FAIL"


def test_production_ec2_flat_plate_reports_preliminary_integrity_not_schedule_claim():
    materials = load_materials_table("inputs/canonical/materials.csv").set_index("material_id")
    row = pd.DataFrame([{
        "component": "floor", "system_variant": "hand_ec2_flat", "floor_type": "flat_slab",
        "beam_requirements": "none", "unit": "metric", "slab_depth": 220.0,
        "overall_depth": 220.0, "concrete_volume": 0.22, "rebar_volume": 0.001,
        "material_concrete_id": "concrete_30mpa", "material_rebar_id": "rebar",
    }])
    evaluated, _ = _evaluate_component_carbon(
        row, materials, span_x_m=7.0, span_y_m=7.0,
        required_loads={"max_sdl": 3.0, "max_ll": 3.0}, trib_width_m=7.0,
    )
    result = evaluated.iloc[0]
    assert result["ec2_integrity_reinforcement_status"] in {
        "SATISFIED_BY_CONTINUITY_OF_EXISTING_BOTTOM_REINFORCEMENT", "PRELIMINARY_CONTINUITY_DEFICIT_ADDED",
    }
    assert result["ec2_integrity_code_complete_status"] == "DETAILED_BAR_SCHEDULE_NOT_CLAIMED"


def test_candidate_evaluation_emits_unsupported_status_without_zero_quantity_fallback():
    materials = load_materials_table("inputs/canonical/materials.csv").set_index("material_id")
    row = pd.DataFrame([{
        "component": "floor", "system_variant": "legacy_hollowcore", "floor_type": "hollowcore",
        "unit": "metric", "concrete_volume": 0.20, "material_concrete_id": "concrete_30mpa",
    }])
    evaluated, takeoff = _evaluate_component_carbon(row, materials, span_x_m=6.0, span_y_m=6.0)
    result = evaluated.iloc[0]
    assert result["physical_quantity_status"] == "HOLLOWCORE_MANUFACTURER_MASS_REQUIRED"
    assert bool(result["pass_overall"]) is False
    assert pd.isna(result["carbon_per_m2"])
    assert takeoff.empty


def test_clt_mass_uses_preregistered_product_density_not_material_table_density():
    # 0.12 m panel x 470 kg/m3 = 56.4 kg/m2.
    bom = bom_per_m2_from_system_row(pd.Series({
        "floor_type": "clt_floor", "timber_volume": 0.12, "material_timber_id": "clt",
    }))
    assert bom["timber_kg:clt"] == pytest.approx(56.4)


def test_timber_screed_cannot_be_inferred_from_overall_depth():
    status = floor_physical_quantity_status(pd.Series({
        "floor_type": "clt_floor", "requires_screed": "yes", "overall_depth": 0.20,
        "slab_depth": 0.12,
    }))
    assert status.status == "TIMBER_SCREED_DEPTH_OR_VOLUME_REQUIRED"
