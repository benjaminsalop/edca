"""Regression guard for the RC two-way slab pass_span rescue (2026-07-22).

Context: ec_cip_twoway_*/aci_cip_twoway_* catalog max_span tops out at 8.5m
(200-300mm depths give max_span 4.5-8.5m in a straight-line +25mm=+1.0m
progression -- the same kind of simple, non-per-section-derived static
rating pattern as the already-confirmed AISC beam max_span defect, see
tests/test_aisc_max_span_catalog_defect.py). No depth reaches a 9.0m span,
so every beam-supported two-way slab was rejected on pass_span alone even
though _rc_slab_code_check_rows (a real EC2 flexural+deflection check) was
already eligible for this exact scope and already rescued pass_total_load --
it was just never wired to also rescue pass_span. This directly unblocked
MKA Design D's correct structural class (see validation_final_results.csv
MK06/MK07, outputs/resync_20260721/targeted_aisc_fix/mka_D/).
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _component_pass_flags


def _two_way_row(max_span_m: float = 8.5, overall_depth_mm: float = 300.0) -> dict:
    return {
        "floor_type": "two_way_slab",
        "beam_requirements": "primary",
        "material_family": "concrete",
        "max_span": max_span_m,
        "slab_depth": overall_depth_mm,
        "overall_depth": overall_depth_mm,
        "pt_volume": 0.0,
        "sdl": 2.0,
        "ll": 4.0,
        "unit": "metric",
    }


def _stub_cf(num_floors: int = 7) -> SimpleNamespace:
    return SimpleNamespace(num_floors=num_floors, resolved_code_family="ASCE")


def test_two_way_slab_pass_span_rescued_beyond_static_catalog_max_span():
    """A 300mm two-way slab genuinely adequate at 9.0m per a real EC2 check
    must have pass_span rescued to True even though its static catalog
    max_span (8.5m) falls short -- the exact defect this pass fixed."""
    d = pd.DataFrame([_two_way_row(max_span_m=8.5, overall_depth_mm=300.0)])
    out = _component_pass_flags(
        d, component="floor", cf=_stub_cf(), span_values=[9.0],
        required_loads={"max_total": 6.0, "max_sdl": 2.0, "max_ll": 4.0},
        beam_span_m=9.0,
    )
    assert out.loc[0, "pass_span"] == True  # noqa: E712


def test_two_way_slab_pass_span_still_false_when_genuinely_too_thin():
    """A depth too thin for a heavy load/long span must remain rejected --
    the rescue must not blanket-approve every two-way row regardless of
    adequacy (same 180mm/9.0m/3.3+5.0kPa combination already established as
    a genuine reject in test_rc_slab_code_check.py)."""
    row = _two_way_row(max_span_m=4.5, overall_depth_mm=180.0)
    row["sdl"], row["ll"] = 3.3, 5.0
    d = pd.DataFrame([row])
    out = _component_pass_flags(
        d, component="floor", cf=_stub_cf(), span_values=[9.0],
        required_loads={"max_total": 8.3, "max_sdl": 3.3, "max_ll": 5.0},
        beam_span_m=9.0,
    )
    assert out.loc[0, "pass_span"] == False  # noqa: E712


def test_beamless_flat_plate_pass_span_not_rescued_by_this_path():
    """Flat-plate/drop-panel (beamless) rows must not be rescued via
    rc_slab_pass -- _rc_slab_code_check_rows itself already excludes
    beam_requirements == 'none' (no punching-shear check), and this test
    guards that the pass_span wiring respects the same exclusion."""
    row = _two_way_row(max_span_m=8.5, overall_depth_mm=300.0)
    row["floor_type"] = "flat_slab"
    row["beam_requirements"] = "none"
    d = pd.DataFrame([row])
    out = _component_pass_flags(
        d, component="floor", cf=_stub_cf(), span_values=[9.0],
        required_loads={"max_total": 6.0, "max_sdl": 2.0, "max_ll": 4.0},
        beam_span_m=9.0,
    )
    assert out.loc[0, "pass_span"] == False  # noqa: E712
