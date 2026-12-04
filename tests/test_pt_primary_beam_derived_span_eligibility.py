"""Regression guard for the derived PT-primary-beam floor family's span check.

Root cause: `_add_pt_slab_primary_beam_options` (run_edca.py) clones a
column-supported (beamless) PT flat plate into a "beam-supported" family
(beam_requirements="primary", family/variant id suffixed "_primary_beams")
that is meant to span only to an INTERMEDIATE primary beam line, not the full
bay -- physically the same load-path shortening a secondary beam gives a
composite deck. Before this fix, the derivation's own 0.80 depth-ratio
heuristic reduced `max_span` (correctly reflecting a thinner slab) but
nothing reduced the REQUIRED span to match -- the row was still checked
against the full bay dimension, making the derived family fail almost
universally and defeating the purpose of deriving it. Confirmed directly
against Zeitz PT (2026-07-21): `ec_pt_flatplate_300_primary_beams`
(max_span=9.6m) now correctly passes at half of an 18.5m bay (9.25m) where
it previously failed against the full 18.5m requirement.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _component_pass_flags


def _control_file(resolved_code_family="EC"):
    # V5.2 repair R-A: the fixture family is an EC2 catalogue row
    # (``ec_pt_flatplate_300_primary_beams``), so the project code family must
    # be EC for it to be admissible at all.  The subject of this test is
    # half-span eligibility, not code-family admission; the original "ASCE"
    # value was incidental and is corrected here so the two rules do not
    # interfere.  Cross-code admission itself is covered by
    # tests/test_v5_2_methodology_repairs.py::test_RA_*.
    return SimpleNamespace(resolved_code_family=resolved_code_family,
                           num_floors=4, fire_resistance_period=60)


def _derived_pt_primary_beam_row(*, max_span, floor_type="pt_slab"):
    return {
        "component": "floor",
        "floor_type": floor_type,
        "beam_requirements": "primary",
        "system_family": "ec_pt_flatplate_300_primary_beams",
        "material_family": "concrete",
        "max_span": max_span,
        "length_unit": "m",
        "slab_depth": 240.0,
        "overall_depth": 240.0,
        "depth_unit": "mm",
        "unit": "metric",
        "sdl": 0.96,
        "ll": 1.92,
    }


def test_derived_pt_primary_beam_family_gets_half_span_eligibility():
    """max_span=9.6m must pass against an 18.5m bay (half-span 9.25m <= 9.6m),
    where a plain "primary"-beam floor family (not PT-derived) must NOT."""
    df = pd.DataFrame([_derived_pt_primary_beam_row(max_span=9.6)])
    out = _component_pass_flags(
        df, "floor", _control_file(), [18.5],
        {"max_sdl": 0.96, "max_ll": 1.92, "max_total": 2.88, "max_factored_total": 4.176},
        trib_width_m=18.5, bay_area_m2=342.25,
    )
    assert bool(out.loc[0, "pass_span"]) is True


def test_ordinary_primary_beam_floor_still_requires_full_span():
    """A non-PT-derived "primary"-beam floor system (e.g. an ordinary two-way
    slab on primary beams) must NOT get the half-span treatment -- this
    rescue is scoped to the PT-derived family only, not every "primary"-beam
    floor system."""
    row = _derived_pt_primary_beam_row(max_span=9.6)
    row["system_family"] = "ordinary_two_way_slab_on_beams"  # no "_primary_beams" suffix
    row["floor_type"] = "two_way_slab"
    df = pd.DataFrame([row])
    out = _component_pass_flags(
        df, "floor", _control_file(), [18.5],
        {"max_sdl": 0.96, "max_ll": 1.92, "max_total": 2.88, "max_factored_total": 4.176},
        trib_width_m=18.5, bay_area_m2=342.25,
    )
    assert bool(out.loc[0, "pass_span"]) is False
