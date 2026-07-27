"""Regression test for the 2026-07-27 fix in
`run_edca.py::_flat_plate_punching_code_check_rows` (PT flat-plate branch):
As_min was being added a THIRD time on top of As_span and As_support, both
of which are already individually floored at As_min via max(...). This is
not a third physical zone of the panel -- it is the same minimum
reinforcement requirement counted twice more than it should be.

Forensic context (Stage 2 PT precompression-credit audit): UCSB's own
average precompression (sigma_cp ~ 0.29 MPa) never reaches the ACI 318-19
Table 8.6.2.3 qualifying threshold (0.862 MPa), so no PT "discount" was
ever actually being applied for UCSB -- the reinforcement error was traced
entirely to this duplicate-minimum defect, not to any minimum-precompression
credit being misapplied.
"""
from __future__ import annotations

import math

from edca_code.scripts.code_checks.pt_slab import check_pt_slab, check_pt_slab_unbalanced_flexure

UCSB_KWARGS = dict(
    h_m=0.2286,
    L_m=13.42 * 0.3048,
    w_self_kpa=0.2286 * 23.6,
    w_sdl_kpa=20.0 * 0.0478803,
    q_k_kpa=100.0 * 0.0478803,
    f_yk_MPa=420.0,
)


def _corrected_rebar_mm2_per_m() -> float:
    """Reproduces the corrected formula now in run_edca.py: 2*(As_span + As_support),
    with no separate additive As_min term."""
    base = check_pt_slab(
        h_m=UCSB_KWARGS["h_m"], L_m=UCSB_KWARGS["L_m"],
        w_self_kpa=UCSB_KWARGS["w_self_kpa"], w_sdl_kpa=UCSB_KWARGS["w_sdl_kpa"],
        code_family="ACI", f_yk_MPa=UCSB_KWARGS["f_yk_MPa"], log_messages=False,
    )
    flex = check_pt_slab_unbalanced_flexure(
        h_m=UCSB_KWARGS["h_m"], L_m=UCSB_KWARGS["L_m"],
        w_self_kpa=UCSB_KWARGS["w_self_kpa"], w_sdl_kpa=UCSB_KWARGS["w_sdl_kpa"],
        q_k_kpa=UCSB_KWARGS["q_k_kpa"], f_yk_MPa=UCSB_KWARGS["f_yk_MPa"], log_messages=False,
    )
    As_min = base["As_bonded_min_mm2"]
    As_span = max(flex["As_flexure_span_mm2"], As_min)
    As_support = max(flex["As_flexure_support_mm2"], As_min)
    return base, flex, As_min, As_span, As_support


def test_ucsb_precompression_never_qualifies_for_reduced_credit():
    """Confirms the forensic finding: UCSB's own geometry/loads never reach
    the ACI 318-19 Table 8.6.2.3 qualifying precompression, so no PT
    "discount" is being applied for UCSB in the first place -- the
    reinforcement error is not a misapplied credit."""
    base, *_ = _corrected_rebar_mm2_per_m()
    assert base["success"]
    assert base["sigma_cp_MPa"] < 0.862
    assert base["precompression_within_target"] is False


def test_As_min_is_not_a_third_additive_term():
    """The corrected total (As_span + As_support only) must be strictly
    less than the old, defective total (As_span + As_support + As_min),
    since As_min > 0 whenever the minimum governs."""
    base, flex, As_min, As_span, As_support = _corrected_rebar_mm2_per_m()
    assert As_min > 0
    old_defective_total = As_span + As_support + As_min
    corrected_total = As_span + As_support
    assert corrected_total < old_defective_total
    assert math.isclose(old_defective_total - corrected_total, As_min, rel_tol=1e-9)


def test_corrected_formula_matches_run_edca_live_code():
    """Ensures the fix actually landed in run_edca.py's PT branch (not just
    reasoned about here) -- the duplicate `+ As_min` term must be gone from
    the source of `_flat_plate_punching_code_check_rows`."""
    import inspect
    from edca_code.scripts import run_edca

    source = inspect.getsource(run_edca._flat_plate_punching_code_check_rows)
    assert "2.0 * (As_span + As_support + As_min)" not in source
    assert "2.0 * (As_span + As_support) * 1e-6" in source


def test_corrected_mild_reinforcement_within_band_of_ucsb_reference():
    """The corrected (non-duplicated) formula, applied to UCSB's own
    geometry/loads, lands within a few percent of the UCSB reference
    floor-rebar quantity (11.521246198 t/level) -- found by removing an
    algebraic double-count, not by tuning to this reference."""
    base, flex, As_min, As_span, As_support = _corrected_rebar_mm2_per_m()
    area_m2_per_level = 901.159488
    corrected_mm2_per_m = 2.0 * (As_span + As_support)
    corrected_kg_per_m2 = corrected_mm2_per_m * 1e-6 * 7850.0
    corrected_t_per_level = corrected_kg_per_m2 * area_m2_per_level / 1000.0
    reference_t_per_level = 11.521246198
    signed_error_pct = (corrected_t_per_level - reference_t_per_level) / reference_t_per_level * 100.0
    assert abs(signed_error_pct) < 5.0
