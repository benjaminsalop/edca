"""Regression guard for the flat-plate span-gate code-check rescue in
`_component_pass_flags` (run_edca.py).

Root cause this repairs: `aci_cip_flatplate_*` / `ec_cip_flatplate_*` catalog
rows carry a single static `max_span` bracket per depth, baked in for one
specific reference bay. That static number can be more conservative than
the code-agnostic span/depth serviceability screen this codebase already
trusts elsewhere (`ec2_min_flat_plate_thickness_m` / `check_ec2_flat_plate`,
reused by the thinning-only override in `_evaluate_component_carbon`).
Confirmed directly (2026-07-21) against Hawkins' 9.0m/5kPa case: `ec_cip_
flatplate_300` (300mm) is tagged `max_span=8.0m` in the catalog, yet EC2
7.4.2's own l/d~=31.2 span/depth screen allows a 300mm flat plate up to
ln/31.2<=0.3 => ln<=9.36m -- comfortably covering the 9.0m demand on that
screen alone. Genuine punching shear at that specific bay size/load still
governs and correctly rejects it (confirmed separately, not asserted here
-- see VALIDATION_CLOSURE_REPORT.md), so this rescue does not by itself fix
Hawkins; it is tested here in isolation with a synthetic case where the
real check should legitimately accept a row the static metadata alone would
have rejected, and a synthetic case where it should not (to prove the
rescue is a genuine calculation, not a bypass).
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _component_pass_flags


def _control_file(num_floors=1, resolved_code_family="EC"):
    return SimpleNamespace(
        resolved_code_family=resolved_code_family,
        num_floors=num_floors,
        fire_resistance_period=60,
    )


def _flat_plate_row(*, max_span, slab_depth_mm, unit="metric"):
    return {
        "component": "floor",
        "floor_type": "flat_slab",
        "beam_requirements": "none",
        "material_family": "concrete",
        "max_span": max_span,
        "length_unit": "m",
        "slab_depth": slab_depth_mm,
        "overall_depth": slab_depth_mm,
        "depth_unit": "mm",
        "unit": unit,
        "sdl": 1.5,
        "ll": 3.0,
    }


def test_rescue_accepts_row_where_static_metadata_is_more_conservative_than_the_real_check():
    """A modest 6.0m bay at light load: the real EC2 screen + punching shear
    both genuinely pass at 300mm depth (verified directly against
    check_ec2_flat_plate: vEd=0.421MPa < vRd,c=0.488MPa), but the row's own
    static max_span (5.5m) is slightly short of the 6.0m demand -- exactly
    the "conservative static bracket" scenario this rescue targets."""
    df = pd.DataFrame([_flat_plate_row(max_span=5.5, slab_depth_mm=300.0)])
    out = _component_pass_flags(
        df, "floor", _control_file(), [6.0],
        {"max_sdl": 1.5, "max_ll": 3.0, "max_total": 4.5, "max_factored_total": 6.5},
        trib_width_m=6.0, bay_area_m2=36.0,
    )
    assert bool(out.loc[0, "pass_span"]) is True
    assert bool(out.loc[0, "diag_span_rescued_by_code_check"]) is True


def test_rescue_does_not_bypass_genuine_punching_shear_failure():
    """A large 18x18m bay: no plausible flat-plate depth clears EC2 punching
    shear (confirmed directly for Hawkins' smaller 9x9m case in the closure
    report) -- the rescue must not force pass_span=True here regardless of
    the row's static max_span metadata."""
    df = pd.DataFrame([_flat_plate_row(max_span=5.5, slab_depth_mm=200.0)])
    out = _component_pass_flags(
        df, "floor", _control_file(), [18.0],
        {"max_sdl": 1.5, "max_ll": 3.0, "max_total": 4.5, "max_factored_total": 6.5},
        trib_width_m=18.0, bay_area_m2=324.0,
    )
    assert bool(out.loc[0, "pass_span"]) is False


def test_rescue_is_scoped_to_flat_slab_floor_type_only():
    """A non-flat-slab floor_type failing span_too_short must not be rescued
    -- this mechanism is scoped to flat plates with a real, applicable code
    check, not a general span-gate override."""
    row = _flat_plate_row(max_span=5.5, slab_depth_mm=300.0)
    row["floor_type"] = "hollowcore"
    df = pd.DataFrame([row])
    out = _component_pass_flags(
        df, "floor", _control_file(), [6.0],
        {"max_sdl": 1.5, "max_ll": 3.0, "max_total": 4.5, "max_factored_total": 6.5},
        trib_width_m=6.0, bay_area_m2=36.0,
    )
    assert bool(out.loc[0, "pass_span"]) is False
    assert "diag_span_rescued_by_code_check" not in out.columns or not bool(
        out.loc[0].get("diag_span_rescued_by_code_check", False)
    )
