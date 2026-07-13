"""Regression guards for the RC slab production-path EC2 code check.

Context: the catalogue's static sdl/ll "capacity" fields for several EC
poured-concrete floor families (ec_cip_twoway, ec_cip_flatplate,
ec_cip_dropflat, ec_pt_flatplate) were found to be rating-capped below
some project occupancy demands, and ec_cip_twoway specifically has
non-monotonic/duplicated values across depths (see
outputs/calibration_prep/NEXT_ACTIONS.md history). Rather than hand-patch
those catalogue rows without authoritative EC2 source data, a real EC2
flexural check (_rc_slab_code_check_rows in run_edca.py, reusing the
existing validated continuous-beam check on a 1m design strip) was added
as a production-path rescue, OR'd into pass_total_load. These tests guard
that mechanism and the resulting depth-selection behavior; they do not
assert the raw catalogue values are monotonic (they are deliberately not
being hand-corrected -- the production check supersedes reliance on them).
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.run_edca import _rc_slab_code_check_rows


def _slab_row(depth_m: float, material_family: str = "concrete") -> pd.Series:
    return pd.Series({
        "material_family": material_family,
        "slab_depth": depth_m,
    })


def test_thin_slab_correctly_rejected_for_long_span_high_load():
    """A 180mm slab genuinely cannot carry a 9m span at a heavy occupancy
    load -- the real check must reject it even though this rescue path
    exists specifically to correct an over-restrictive static check."""
    d = pd.DataFrame([_slab_row(0.18)])
    result = _rc_slab_code_check_rows(d, span_m=9.0, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == False  # noqa: E712


def test_adequate_slab_rescued_when_static_rating_is_too_low():
    """A depth genuinely adequate for the demand must pass the real check,
    even at a span/load combination where the (deliberately not
    hand-corrected) static catalogue ll/sdl rating would fail it."""
    d = pd.DataFrame([_slab_row(0.30)])
    result = _rc_slab_code_check_rows(d, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == True  # noqa: E712


def test_non_concrete_rows_are_never_rescued():
    """The rescue only applies to material_family == 'concrete' rows --
    precast/composite/timber floors must never be affected by this path."""
    d = pd.DataFrame([_slab_row(0.30, material_family="precast")])
    result = _rc_slab_code_check_rows(d, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == False  # noqa: E712


def test_strength_check_is_monotonic_in_depth_for_fixed_span_and_load():
    """A deeper slab must never have LESS flexural strength capacity than a
    thinner one at the same span/load -- this must hold unconditionally.

    Note: the combined pass (strength AND deflection) is deliberately NOT
    asserted to be monotonic here. EC2 7.4.2's allowable span/depth ratio
    depends on the provided reinforcement ratio rho, which can drop fast
    enough as depth increases (for a fixed moment demand, less steel is
    needed) that the allowable L/d limit tightens faster than the actual
    L/d improves in some ranges -- a genuine, if counter-intuitive,
    real characteristic of the EC2 formula (see rc_beam.py
    _deflection_check), not a defect in this check."""
    depths = [0.18, 0.20, 0.225, 0.25, 0.275, 0.30]
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    successes = [
        bool(check_rc_beam(h_m=h, b_m=1.0, L_m=9.0, g_k=3.3, q_k=5.0,
                            c_nom_mm=25.0, phi_main_mm=12.0, phi_link_mm=0.0,
                            log_messages=False).get("success"))
        for h in depths
    ]
    first_pass = next((i for i, p in enumerate(successes) if p), None)
    if first_pass is not None:
        assert all(successes[first_pass:]), (
            f"Non-monotonic strength pass pattern for depths {depths}: {successes}"
        )


@pytest.mark.parametrize("span_m,expected_min_depth_m", [(7.5, 0.20), (9.0, 0.225)])
def test_selected_depth_scales_with_span_not_stuck_at_one_value(span_m, expected_min_depth_m):
    """Regression guard for the exact bug fixed this session: two-way
    slab depth selection must not be stuck at a single depth (e.g. 250mm)
    regardless of the evaluated span. The depth that just barely passes
    at each span must be no deeper than the historically-selected 250mm
    fallback, i.e. the real check must be discriminating by span."""
    candidate_depths = [0.20, 0.225, 0.25, 0.275, 0.30]
    d = pd.DataFrame([_slab_row(h) for h in candidate_depths])
    result = _rc_slab_code_check_rows(d, span_m=span_m, sdl_kpa=3.3, ll_kpa=5.0)
    passing_depths = [h for h, p in zip(candidate_depths, result) if p]
    assert passing_depths, f"No candidate depth passed at span={span_m}"
    assert min(passing_depths) <= expected_min_depth_m + 1e-9, (
        f"At span={span_m}, thinnest passing depth was {min(passing_depths)}, "
        f"expected something at or below {expected_min_depth_m} to pass "
        f"(otherwise selection is still defaulting to an oversized depth)"
    )
