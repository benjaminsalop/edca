from __future__ import annotations

import math

import numpy as np
import pandas as pd

from scripts.reference_boundary_aggregation import aggregate_reference_aligned_quantities


def _summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "assembly_id": 0,
                "case_id": "case_a",
                "structural_class": "Steel frame",
                "assembly_family": "steel",
                "primary_beam_steel_mass_kg": 1000.0,
                "secondary_beam_steel_mass_kg": 250.0,
                "column_steel_mass_kg": 500.0,
                "floor_concrete_mass_kg": 2400.0,
                "floor_rebar_mass_kg": 120.0,
                "floor_concrete_volume_m3": 1.0,
                "primary_beam_steel_volume_m3": 0.13,
                "secondary_beam_steel_volume_m3": np.nan,
            },
            {
                "assembly_id": 1,
                "case_id": "case_b",
                "structural_class": "Concrete frame",
                "assembly_family": "concrete",
                "primary_beam_steel_mass_kg": 0.0,
                "secondary_beam_steel_mass_kg": 0.0,
                "column_steel_mass_kg": 0.0,
                "floor_concrete_mass_kg": 1800.0,
                "floor_rebar_mass_kg": 90.0,
                "floor_concrete_volume_m3": 0.75,
                "primary_beam_steel_volume_m3": 0.0,
                "secondary_beam_steel_volume_m3": 0.0,
            },
        ]
    )


def _mapping(**overrides: object) -> pd.DataFrame:
    row = {
        "mapping_id": "m1",
        "case_study": "Case A",
        "design_option": "Steel option",
        "reference_category": "frame steel",
        "reference_quantity": 1500.0,
        "reference_unit": "kg",
        "reference_area": np.nan,
        "reference_area_scope": "",
        "comparison_unit": "kg",
        "assembly_id": 0,
        "reference_component_scope": "primary_beam + secondary_beam + column",
        "source_columns": (
            "primary_beam_steel_mass_kg;"
            "secondary_beam_steel_mass_kg;"
            "column_steel_mass_kg"
        ),
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_combined_beams_and_columns_are_summed_with_formula() -> None:
    out = aggregate_reference_aligned_quantities(_summary(), _mapping())
    row = out.iloc[0]

    assert row["calculation status"] == "CALCULATED"
    assert row["tool absolute quantity"] == 1750.0
    assert math.isnan(row["tool normalized quantity"])
    assert row["signed error"] == 250.0
    assert row["percentage error"] == 250.0 / 1500.0 * 100.0
    assert row["tool aggregation formula"] == (
        "primary_beam_steel_mass_kg + "
        "secondary_beam_steel_mass_kg + "
        "column_steel_mass_kg"
    )
    assert row["source columns used"] == (
        '["primary_beam_steel_mass_kg","secondary_beam_steel_mass_kg","column_steel_mass_kg"]'
    )


def test_absolute_to_area_normalized_conversion_uses_explicit_area() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(
            reference_quantity=35.0,
            reference_unit="kg/m2",
            reference_area=50.0,
            reference_area_scope="partial_frame_area",
            comparison_unit="kg/m2",
        ),
    )
    row = out.iloc[0]

    assert row["calculation status"] == "CALCULATED"
    assert row["tool absolute quantity"] == 1750.0
    assert row["tool normalized quantity"] == 35.0
    assert row["signed error"] == 0.0
    assert row["reference area"] == 50.0
    assert row["reference area scope"] == "partial_frame_area"


def test_partial_reference_area_is_not_replaced_by_total_gfa() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(
            reference_quantity=70.0,
            reference_unit="kg/m2",
            reference_area=25.0,
            reference_area_scope="bay_only",
            comparison_unit="kg/m2",
        ),
    )

    assert out.iloc[0]["tool normalized quantity"] == 70.0


def test_missing_area_refuses_normalized_comparison() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(reference_quantity=35.0, reference_unit="kg/m2", comparison_unit="kg/m2"),
    )

    assert out.iloc[0]["calculation status"] == "REFUSED"
    assert out.iloc[0]["refusal reason"] == "reference_area_missing"
    assert math.isnan(out.iloc[0]["tool absolute quantity"])


def test_component_scope_mismatch_refuses_calculation() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(reference_component_scope="floor", source_columns="column_steel_mass_kg"),
    )

    assert out.iloc[0]["calculation status"] == "REFUSED"
    assert out.iloc[0]["refusal reason"] == "component_scope_mismatch"


def test_material_filtering_uses_only_requested_material_columns() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(
            reference_category="floor concrete only",
            reference_quantity=2400.0,
            reference_unit="kg",
            reference_component_scope="floor",
            source_columns="floor_concrete_mass_kg",
        ),
    )

    assert out.iloc[0]["calculation status"] == "CALCULATED"
    assert out.iloc[0]["tool absolute quantity"] == 2400.0


def test_nan_source_quantity_refuses_without_zero_fill() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(
            reference_category="secondary beam steel volume",
            reference_quantity=0.05,
            reference_unit="m3",
            comparison_unit="m3",
            reference_component_scope="secondary_beam",
            source_columns="secondary_beam_steel_volume_m3",
        ),
    )

    assert out.iloc[0]["calculation status"] == "REFUSED"
    assert out.iloc[0]["refusal reason"] == "source_quantity_nan"
    assert math.isnan(out.iloc[0]["tool absolute quantity"])


def test_absolute_kg_is_not_compared_directly_with_kg_per_m2() -> None:
    out = aggregate_reference_aligned_quantities(
        _summary(),
        _mapping(reference_quantity=1750.0, reference_unit="kg", comparison_unit="kg/m2", reference_area=50.0),
    )

    assert out.iloc[0]["calculation status"] == "REFUSED"
    assert out.iloc[0]["refusal reason"] == "absolute_reference_to_normalized_comparison_disallowed"
