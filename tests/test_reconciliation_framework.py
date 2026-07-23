"""Unit tests for the generic component-boundary reconciliation framework.

Synthetic/generic -- not tied to any specific case study, since the module
itself must be reusable across all of them.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.core.reconciliation import (
    ComponentSpec,
    CombinedSpec,
    build_component_reconciliation,
)


def test_in_band_and_out_of_band_are_classified_correctly():
    row = pd.Series({"floor_concrete_mass_kg": 110.0, "beam_concrete_mass_kg": 500.0})
    specs = [
        ComponentSpec(
            component="floor_concrete", reference_value=100.0, reference_unit="kg",
            reference_boundary="whole-building floor concrete",
            model_value_fn=lambda r: r["floor_concrete_mass_kg"],
            model_boundary="floor takeoff concrete mass",
        ),
        ComponentSpec(
            component="beam_concrete", reference_value=100.0, reference_unit="kg",
            reference_boundary="whole-building beam concrete",
            model_value_fn=lambda r: r["beam_concrete_mass_kg"],
            model_boundary="beam takeoff concrete mass",
        ),
    ]
    out = build_component_reconciliation(case_id="synthetic", modeled_row=row, specs=specs)
    floor = out[out["component"] == "floor_concrete"].iloc[0]
    beam = out[out["component"] == "beam_concrete"].iloc[0]
    assert floor["signed_error_pct"] == pytest.approx(10.0)
    assert floor["acceptance_status"] == "in_band"
    assert beam["signed_error_pct"] == pytest.approx(400.0)
    assert beam["acceptance_status"] == "out_of_band"


def test_unknown_boundary_is_never_silently_compared():
    """A component whose reference document doesn't state its scope must be
    reported as unknown_boundary, never given a computed signed_error_pct --
    this is the mechanism guarding against e.g. silently assuming mild
    reinforcement includes PT tendon steel."""
    row = pd.Series({"pt_mass_kg": 50.0})
    specs = [
        ComponentSpec(
            component="pt_tendon_steel", reference_value=1000.0, reference_unit="kg",
            reference_boundary="reference total reinforcement figure of unstated composition",
            model_value_fn=lambda r: r["pt_mass_kg"],
            model_boundary="PT tendon takeoff mass",
            boundary_known=False,
            boundary_mismatch_reason="Reference does not state whether its reinforcement total includes PT strand.",
        ),
    ]
    out = build_component_reconciliation(case_id="synthetic", modeled_row=row, specs=specs)
    r = out.iloc[0]
    assert r["acceptance_status"] == "unknown_boundary"
    assert pd.isna(r["signed_error_pct"])
    assert r["boundary_mismatch_reason"]


def test_missing_reference_value_reports_no_reference_value_not_a_crash():
    row = pd.Series({"x": 5.0})
    specs = [
        ComponentSpec(
            component="c", reference_value=None, reference_unit="kg",
            reference_boundary="not reported by the source",
            model_value_fn=lambda r: r["x"], model_boundary="modeled quantity",
        ),
    ]
    out = build_component_reconciliation(case_id="synthetic", modeled_row=row, specs=specs)
    assert out.iloc[0]["acceptance_status"] == "no_reference_value"
    assert out.iloc[0]["modeled_quantity"] == 5.0


def test_combined_spec_is_additional_never_a_replacement():
    """Combined quantities must appear ALONGSIDE the disaggregated rows, not
    instead of them -- both must be present in the output."""
    row = pd.Series({"floor_c": 100.0, "beam_c": 50.0})
    specs = [
        ComponentSpec(component="floor_concrete", reference_value=90.0, reference_unit="kg",
                      reference_boundary="floor", model_value_fn=lambda r: r["floor_c"], model_boundary="floor"),
        ComponentSpec(component="beam_concrete", reference_value=45.0, reference_unit="kg",
                      reference_boundary="beam", model_value_fn=lambda r: r["beam_c"], model_boundary="beam"),
    ]
    combined = [
        CombinedSpec(component="combined_concrete", source_components=["floor_concrete", "beam_concrete"],
                     reference_value=135.0, reference_unit="kg", reference_boundary="combined slab+beam"),
    ]
    out = build_component_reconciliation(case_id="synthetic", modeled_row=row, specs=specs, combined_specs=combined)
    components = set(out["component"])
    assert {"floor_concrete", "beam_concrete", "combined_concrete"} == components
    combined_row = out[out["component"] == "combined_concrete"].iloc[0]
    assert combined_row["modeled_quantity"] == pytest.approx(150.0)
    assert combined_row["signed_error_pct"] == pytest.approx((150.0 - 135.0) / 135.0 * 100.0)


def test_per_component_acceptance_band_override():
    row = pd.Series({"x": 130.0})
    specs = [
        ComponentSpec(component="loose_tolerance_component", reference_value=100.0, reference_unit="kg",
                      reference_boundary="b", model_value_fn=lambda r: r["x"], model_boundary="m",
                      acceptance_band_pct=50.0),
    ]
    out = build_component_reconciliation(case_id="synthetic", modeled_row=row, specs=specs)
    # +30% error would be out_of_band at the default 20% threshold but is
    # in_band under this component's own wider declared tolerance.
    assert out.iloc[0]["acceptance_status"] == "in_band"
