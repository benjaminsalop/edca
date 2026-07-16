"""Regression guard for the RC slab load-pass rescue's millimetre/metre
depth-unit bug in _rc_slab_code_check_rows (run_edca.py).

Root cause: identical in kind to the two-way-slab rebar-override bug fixed
in commit 096074f, but in the sibling "rescue" that feeds pass_total_load
(floor feasibility) rather than a reported quantity. The catalog's
slab_depth/overall_depth field is recorded in millimetres (e.g. 275 for a
275mm slab); this function read it with no unit conversion and passed it
directly to check_rc_beam's h_m (metres) argument, so e.g. a 180mm slab
was checked as if it were 180 metres thick.

Because check_rc_beam's shear demand (V_Ed) and deflection ratio (L/d)
both depend on effective depth, a depth inflated by ~1000x drives shear
demand to zero and the deflection ratio to near-zero, making the check
trivially pass regardless of whether the genuine (correctly-dimensioned)
section could actually carry the load. Confirmed independently: at commit
941f693 (pre-fix), 324/324 real catalog rows (two_way_slab + solid_slab
families, metric) pass this rescue at a 9.0m span/Assembly_EC load
regardless of depth -- a 100% pass rate, i.e. the rescue currently rejects
nothing. Converting slab_depth from millimetres first drops that to
72/324 (22%), the expected behavior of a genuine, depth-discriminating
check.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _rc_slab_code_check_rows


def _slab_row(depth, material_family="concrete", beam_requirements="primary", pt_volume=0.0):
    return pd.Series({
        "material_family": material_family,
        "slab_depth": depth,
        "beam_requirements": beam_requirements,
        "pt_volume": pt_volume,
    })


def test_genuinely_thin_slab_at_raw_catalog_mm_depth_is_correctly_rejected():
    """The codebase's own existing fixture (test_rc_slab_code_check.py::
    test_thin_slab_correctly_rejected_for_long_span_high_load) already
    established that a 180mm slab cannot span 9.0m under a heavy load --
    but that test passes depth pre-converted to metres (0.18), which never
    exercises the real catalog's millimetre convention (180). This is the
    same physical case using the raw catalog-scale value.

    On the pre-fix parent (941f693), this FAILS: raw h_m=180.0 (interpreted
    as 180 metres) trivially passes shear and deflection regardless of
    span/load, so the rescue wrongly returns True.
    """
    d = pd.DataFrame([_slab_row(180.0)])   # raw catalog value, millimetres
    result = _rc_slab_code_check_rows(d, span_m=9.0, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == False  # noqa: E712


def test_millimetre_and_prenormalized_metre_depth_agree():
    """A depth already expressed in metres (<=10, the same magnitude
    threshold used elsewhere in this file) and the equivalent raw
    millimetre catalog value must give the identical pass/fail result --
    confirming the fix is a real unit detection, not a special case."""
    d_mm = pd.DataFrame([_slab_row(180.0)])
    d_m = pd.DataFrame([_slab_row(0.18)])
    result_mm = _rc_slab_code_check_rows(d_mm, span_m=9.0, sdl_kpa=3.3, ll_kpa=5.0)
    result_m = _rc_slab_code_check_rows(d_m, span_m=9.0, sdl_kpa=3.3, ll_kpa=5.0)
    assert result_mm.iloc[0] == result_m.iloc[0]

    d_mm_ok = pd.DataFrame([_slab_row(300.0)])
    d_m_ok = pd.DataFrame([_slab_row(0.30)])
    result_mm_ok = _rc_slab_code_check_rows(d_mm_ok, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    result_m_ok = _rc_slab_code_check_rows(d_m_ok, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result_mm_ok.iloc[0] == result_m_ok.iloc[0] == True  # noqa: E712


def test_real_catalog_depths_no_longer_universally_pass():
    """Direct reproduction of the diagnosis: a real sample of the eligible
    catalog (two_way_slab + solid_slab, several depths) at a 9.0m
    governing span must NOT universally pass -- pre-fix, this rescue
    passed 324/324 (100%) of such rows at every depth tested, which is the
    signature of a non-discriminating (broken) check, not a genuine
    engineering rescue."""
    depths_mm = [200.0, 225.0, 250.0, 275.0]
    rows = [_slab_row(d) for d in depths_mm for _ in range(3)]
    d = pd.DataFrame(rows)
    result = _rc_slab_code_check_rows(d, span_m=9.0, sdl_kpa=1.0, ll_kpa=5.0)
    pass_rate = result.mean()
    assert pass_rate < 0.9, (
        f"pass rate {pass_rate:.2f} at 9.0m span across a range of shallow-to-moderate "
        "depths is not physically plausible -- indicates the check is not depth-discriminating"
    )


def test_still_rescues_genuinely_adequate_depth_below_static_rating():
    """Regression guard against over-correcting: an adequately deep slab
    within a plausible engineering range must still pass -- this rescue's
    original purpose (see test_rc_slab_code_check.py::
    test_adequate_slab_rescued_when_static_rating_is_too_low) must remain
    intact for genuinely adequate depths, using the real catalog mm scale."""
    d = pd.DataFrame([_slab_row(300.0)])  # 300mm, raw catalog value
    result = _rc_slab_code_check_rows(d, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == True  # noqa: E712
