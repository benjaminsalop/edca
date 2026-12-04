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


def _slab_row(
    depth_m: float,
    material_family: str = "concrete",
    beam_requirements: str = "primary",
    pt_volume: float = 0.0,
) -> pd.Series:
    return pd.Series({
        "material_family": material_family,
        "slab_depth": depth_m,
        "beam_requirements": beam_requirements,
        "pt_volume": pt_volume,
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


def test_pt_rows_are_never_rescued_even_when_flagged_material_family_concrete():
    """Post-tensioned slabs are NOT designed by ordinary mild-steel
    flexural capacity. ec_pt_flatplate rows carry material_family ==
    'concrete' the same as ordinary RC (confirmed against the live
    catalogue), so material_family alone cannot be used to exclude them --
    this must be gated on pt_volume specifically. A depth/span/load
    combination that would otherwise clearly pass the ordinary-RC check
    must still be excluded when pt_volume > 0."""
    d = pd.DataFrame([_slab_row(0.30, pt_volume=0.0018)])
    result = _rc_slab_code_check_rows(d, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == False  # noqa: E712


def test_beamless_flat_plate_rows_are_never_rescued_no_punching_shear_check():
    """This check has no EC2 6.4 punching-shear verification. Flat-plate
    and drop-panel systems (beam_requirements == 'none') bear directly on
    columns, where punching shear is frequently governing -- a flexure-only
    pass must never be used to rescue them, even at a depth/span/load
    combination that would otherwise clearly pass the flexural+deflection
    check."""
    d = pd.DataFrame([_slab_row(0.30, beam_requirements="none")])
    result = _rc_slab_code_check_rows(d, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == False  # noqa: E712


def test_beam_supported_two_way_slab_is_still_rescued():
    """Sanity check that the exclusions above don't accidentally disable
    the rescue for its actual intended scope: beam-supported RC two-way
    slabs (beam_requirements != 'none', pt_volume == 0)."""
    d = pd.DataFrame([_slab_row(0.30, beam_requirements="primary", pt_volume=0.0)])
    result = _rc_slab_code_check_rows(d, span_m=6.6, sdl_kpa=3.3, ll_kpa=5.0)
    assert result.iloc[0] == True  # noqa: E712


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


@pytest.mark.parametrize(
    "span_m,h_m,expected_M_span_kNm,expected_M_support_kNm",
    [
        # Hand-calculated per the documented CCIP coefficients (see
        # rc_beam.py module docstring): n_ULS = max(1.35g+1.5q, 1.35g+1.05q,
        # 1.25g+1.5q); M_span = (gG*g*0.09 + gQ*q*0.10)*L^2 with gG/gQ from
        # the SAME governing combination (here Eq. 6.10: 1.35/1.5 -- updated
        # 2026-12-04; the span moment previously hard-coded 6.10b's 1.25);
        # M_support = n_ULS*0.106*L^2. g=3.3, q=5.0 kPa (=kN/m for a 1m
        # strip) matches the Assembly_EC/Laboratory_EC occupancy demand
        # used throughout Warneford. Depths are the actual catalogue depths
        # that were verified (commit c2e58c7) to produce exact-match
        # predictions against the Warneford reference at each span.
        (6.6, 0.18, (1.35 * 3.3 * 0.09 + 1.5 * 5.0 * 0.10) * 6.6 ** 2, 11.955 * 0.106 * 6.6 ** 2),
        (7.5, 0.20, (1.35 * 3.3 * 0.09 + 1.5 * 5.0 * 0.10) * 7.5 ** 2, 11.955 * 0.106 * 7.5 ** 2),
        (9.0, 0.225, (1.35 * 3.3 * 0.09 + 1.5 * 5.0 * 0.10) * 9.0 ** 2, 11.955 * 0.106 * 9.0 ** 2),
    ],
)
def test_moment_demand_matches_hand_calculation_at_each_warneford_span(
    span_m, h_m, expected_M_span_kNm, expected_M_support_kNm
):
    """Independent hand-calculation check (not just internal consistency)
    for the three representative slabs this session's fix was verified
    against. n_ULS = max(1.35*3.3+1.5*5.0, 1.35*3.3+1.05*5.0,
    1.25*3.3+1.5*5.0) = max(11.955, 9.705, 11.625) = 11.955 kN/m."""
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    result = check_rc_beam(
        h_m=h_m, b_m=1.0, L_m=span_m, g_k=3.3, q_k=5.0,
        c_nom_mm=25.0, phi_main_mm=12.0, phi_link_mm=0.0, log_messages=False,
    )
    assert result["M_span_kNm"] == pytest.approx(expected_M_span_kNm, rel=1e-6)
    assert result["M_support_kNm"] == pytest.approx(expected_M_support_kNm, rel=1e-6)
    assert result["success"] is True


def test_selected_depth_scales_with_span_not_stuck_at_one_value():
    """Regression guard: slab depth selection must discriminate by span
    rather than sticking at one depth.

    Updated 2026-12-04.  The previous version asserted that 200 mm (7.5 m)
    and 225 mm (9.0 m) pass.  Those passes depended on two defects now
    repaired: the slab's self-weight was omitted from the strip load, and
    the EC2 Eq. 7.16b limit diverged just above rho0.  With both repaired
    the thinnest passing one-way-strip depth must still rise strictly with
    span, and a passing depth must exist within the catalogue range.
    """
    candidate_depths = [round(0.20 + 0.025 * i, 3) for i in range(11)]   # 200-450 mm
    thinnest = []
    for span_m in (6.6, 7.5, 9.0):
        d = pd.DataFrame([_slab_row(h) for h in candidate_depths])
        result = _rc_slab_code_check_rows(d, span_m=span_m, sdl_kpa=3.3, ll_kpa=5.0)
        passing = [h for h, p in zip(candidate_depths, result) if p]
        assert passing, f"No candidate depth passed at span={span_m}"
        # once a depth passes, every deeper candidate must pass too
        assert passing == candidate_depths[candidate_depths.index(passing[0]):], (span_m, passing)
        thinnest.append(passing[0])
    assert thinnest[0] < thinnest[1] < thinnest[2], thinnest
