"""Regression guard for the generic floor-side minimum-span eligibility gate.

Context: `max_span >= required` is a ceiling-only eligibility check. A family
designed for a much longer span than the actual demand is technically
"eligible" but structurally inappropriate -- this is exactly the defect that
let UCSB's 13.42ft grid select a 22-26ft-rated beam family. The beam side
already had an equivalent floor (`assembly_summary._filter_beams_sw` rejects
a beam whose own `intended_span_min_m` exceeds the actual structural span),
but there was no floor-side equivalent at all. This test pins the generic
fix added to `_component_pass_flags` (run_edca.py): it applies to any
component that declares `intended_span_min_m`, is not tied to any specific
case study, and must leave existing rows (which never declare the field)
completely unaffected.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _component_pass_flags


def _cf(**overrides):
    base = dict(num_floors=2, resolved_code_family="ASCE", unit="imperial")
    base.update(overrides)
    return SimpleNamespace(**base)


_REQUIRED_LOADS = {"max_sdl": 1.0, "max_ll": 2.0, "max_total": 3.0, "max_factored_total": 4.0}


def test_family_rated_far_above_demand_span_is_rejected_as_oversized():
    df = pd.DataFrame([{
        "system_variant": "oversized_family_1", "system_family": "oversized_family",
        "max_span": 8.0, "intended_span_min_m": 6.5, "unit": "imperial",
    }])
    out = _component_pass_flags(df, "floor", _cf(), span_values=[4.09], required_loads=_REQUIRED_LOADS)
    assert out["pass_span_min"].iloc[0] == False
    assert out["pass_span"].iloc[0] == False
    assert out["diag_rejection_reason"].iloc[0] == "span_too_long_for_family"


def test_family_whose_intended_min_is_at_or_below_demand_still_passes():
    df = pd.DataFrame([{
        "system_variant": "right_sized_family_1", "system_family": "right_sized_family",
        "max_span": 8.0, "intended_span_min_m": 3.0, "unit": "imperial",
    }])
    out = _component_pass_flags(df, "floor", _cf(), span_values=[4.09], required_loads=_REQUIRED_LOADS)
    assert out["pass_span_min"].iloc[0] == True
    assert out["pass_span"].iloc[0] == True


def test_legacy_family_with_no_intended_span_min_is_completely_unaffected():
    """The overwhelming majority of existing catalog rows never declare
    intended_span_min_m -- this must be a strictly additive gate, never a
    regression for rows that predate it."""
    df = pd.DataFrame([{
        "system_variant": "legacy_family_1", "system_family": "legacy_family",
        "max_span": 8.0, "unit": "imperial",
    }])
    out = _component_pass_flags(df, "floor", _cf(), span_values=[4.09], required_loads=_REQUIRED_LOADS)
    assert out["pass_span_min"].iloc[0] == True
    assert out["pass_span"].iloc[0] == True


def test_gate_also_applies_to_beam_component_generically():
    """Not floor-specific -- any component declaring intended_span_min_m is
    covered, matching the existing beam-side _filter_beams_sw mechanism
    rather than duplicating a parallel, floor-only concept."""
    df = pd.DataFrame([{
        "system_variant": "oversized_beam_1", "system_family": "oversized_beam",
        "max_span": 8.0, "intended_span_min_m": 6.5, "unit": "imperial",
    }])
    out = _component_pass_flags(df, "beam", _cf(), span_values=[4.09], required_loads=_REQUIRED_LOADS)
    assert out["pass_span_min"].iloc[0] == False
