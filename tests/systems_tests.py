import math

import pandas as pd

from edca_code.scripts.core.assembly_summary import (
    _beam_layout_factors,
    _select_column_schedule,
    _steel_column_buckling_capacity_kn,
    build_assembly_rankings,
)
from edca_code.scripts.setup.loaders import (
    normalize_lateral_rebar_quantities,
    normalize_linear_timber_quantities,
)
from edca_code.scripts.run_edca import _scale_row_to_per_m2


def test_explicit_grid_controls_beam_layout_factors():
    floor = pd.Series({
        "eval_span_x_m": 9.0,
        "eval_span_y_m": 6.0,
        "demand_storeys": 3,
        "max_span": 3.0,
        "material_family": "composite",
    })

    layout = _beam_layout_factors(
        floor,
        total_gfa_m2=9.0 * 6.0 * 12 * 3,
        needs_primary=True,
        needs_secondary=True,
        grid_config={
            "bays_x": 12,
            "bays_y": 3,
            "secondary_beams_per_bay": 2,
            "include_primary_perimeter_beams": True,
        },
    )

    assert layout["beam_bays_x"] == 12
    assert layout["beam_bays_y"] == 3
    assert layout["n_secondary_beams"] == 2
    assert layout["primary_beam_layout_factor"] == 4 / 3


def test_column_schedule_filters_light_buckling_failure():
    floor = pd.Series({
        "eval_span_x_m": 6.0,
        "eval_span_y_m": 6.0,
        "demand_storeys": 4,
    })
    columns = pd.DataFrame([
        {
            "system_family": "too_light",
            "system_variant": "too_light",
            "material_family": "steel",
            "carbon_per_m2": 1.0,
            "steel_volume": 0.001,
            "column_width": 0.04,
            "column_depth": 0.04,
            "structural_steel_volume_per_m2": 0.001,
        },
        {
            "system_family": "feasible",
            "system_variant": "feasible",
            "material_family": "steel",
            "carbon_per_m2": 10.0,
            "steel_volume": 0.02,
            "column_width": 0.30,
            "column_depth": 0.30,
            "structural_steel_volume_per_m2": 0.02,
        },
    ])

    selected = _select_column_schedule(
        columns,
        uls_area_load_kpa=10.0,
        best_floor=floor,
        total_gfa_m2=6.0 * 6.0 * 4,
        columns_by_floor=False,
        storey_height_m_override=3.5,
    )

    assert selected["representative"]["system_variant"] == "feasible"


def test_imperial_steel_column_buckling_converts_dimensions_and_area():
    imperial = pd.Series({
        "material_family": "steel",
        "unit_system": "imperial",
        "section_dim_unit": "ft",
        "volume_unit": "ft3",
        "steel_volume": 1.0,
        "column_width": 1.0,
        "column_depth": 2.0,
    })
    metric_equivalent = pd.Series({
        "material_family": "steel",
        "unit_system": "metric",
        "section_dim_unit": "m",
        "volume_unit": "m3",
        "steel_volume": 0.09290304,
        "column_width": 0.3048,
        "column_depth": 0.6096,
    })

    imperial_capacity = _steel_column_buckling_capacity_kn(imperial, 3.5)
    metric_capacity = _steel_column_buckling_capacity_kn(metric_equivalent, 3.5)

    assert imperial_capacity is not None
    assert math.isclose(imperial_capacity, metric_capacity, rel_tol=1e-12)
    assert imperial_capacity < _steel_column_buckling_capacity_kn(
        pd.Series({
            "material_family": "steel",
            "unit_system": "metric",
            "section_dim_unit": "m",
            "volume_unit": "m3",
            "steel_volume": 1.0,
            "column_width": 1.0,
            "column_depth": 2.0,
        }),
        3.5,
    )


def test_metric_timber_beam_volume_normalized_to_section_area():
    rows = pd.DataFrame([
        {
            "material_family": "timber",
            "unit": "metric",
            "beam_width": 0.36,
            "beam_depth": 0.60,
            "timber_volume": 4.2984,
        }
    ])

    normalized = normalize_linear_timber_quantities(rows, "beam")

    assert normalized.loc[0, "timber_volume"] == 0.36 * 0.60


def test_metric_timber_column_volume_normalized_to_section_area():
    rows = pd.DataFrame([
        {
            "material_family": "timber",
            "unit": "metric",
            "column_width": 0.384,
            "column_depth": 0.30,
            "timber_volume": 0.384 * 0.30 * 3.0,
        }
    ])

    normalized = normalize_linear_timber_quantities(rows, "column")

    assert normalized.loc[0, "timber_volume"] == 0.384 * 0.30


def test_imperial_timber_beam_missing_volume_derived_from_section():
    row = pd.Series({
        "component": "beam",
        "quantity_basis": "per_linear_m",
        "material_family": "timber",
        "unit": "imperial",
        "section_dim_unit": "ft",
        "volume_unit": "ft3",
        "beam_width": 0.4375,
        "beam_depth": 1.3333333333,
        "timber_volume": None,
    })

    scaled = _scale_row_to_per_m2(row, span_x_m=9.0, span_y_m=6.6, storey_height_m=4.0)

    assert scaled["timber_volume"] > 0
    assert scaled["volume_unit"] == "m3"


def test_lateral_rebar_volume_filled_when_material_is_present():
    rows = pd.DataFrame([
        {
            "material_family": "concrete",
            "material_rebar_id": "rebar_60ksi",
            "concrete_volume": 0.555556,
            "rebar_volume": None,
        }
    ])

    normalized = normalize_lateral_rebar_quantities(rows, "lateral")

    assert normalized.loc[0, "rebar_volume"] == 0.555556 * 0.006


def test_assembly_can_exclude_lateral_system_for_gravity_validation():
    floor = pd.DataFrame([{
        "pass_overall": True,
        "carbon_per_m2": 10.0,
        "floor_category": "timber",
        "floor_type": "clt_floor",
        "material_family": "timber",
        "beam_requirements": "none",
        "system_variant": "floor",
        "system_family": "floor",
        "demand_storeys": 3,
        "demand_span_m": 6.0,
        "demand_trib_width_m": 6.0,
        "demand_factored_load_kpa": 5.0,
        "timber_volume_per_m2": 0.1,
        "carbon_timber_per_m2": 10.0,
    }])
    column = pd.DataFrame([{
        "pass_overall": True,
        "carbon_per_m2": 1.0,
        "material_family": "timber",
        "system_variant": "column",
        "system_family": "column",
        "timber_volume": 0.1,
        "column_width": 0.3,
        "column_depth": 0.3,
        "axial_capacity": 9999.0,
    }])
    lateral = pd.DataFrame([{
        "pass_overall": True,
        "carbon_per_m2": 100.0,
        "system_variant": "lateral",
        "system_family": "lateral",
        "concrete_volume_per_m2": 0.5,
        "carbon_concrete_per_m2": 100.0,
    }])

    with_lateral = build_assembly_rankings(
        floor, pd.DataFrame(), column, lateral,
        total_gfa_m2=108.0,
        include_lateral_system=True,
    )
    no_lateral = build_assembly_rankings(
        floor, pd.DataFrame(), column, lateral,
        total_gfa_m2=108.0,
        include_lateral_system=False,
    )

    assert with_lateral.iloc[0]["lateral_carbon_per_m2"] == 100.0
    assert no_lateral.iloc[0]["lateral_carbon_per_m2"] == 0.0
    assert no_lateral.iloc[0]["lateral_variant"] is None
