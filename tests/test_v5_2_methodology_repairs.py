"""V5.2 methodology-repair tests (Phase 3).

Each test states a hand-calculable physical expectation.  None of them refers to
a validation reference quantity.
"""
import math

import pandas as pd
import pytest

from edca_code.scripts.core.stirrup_geometry import (
    link_volume_m3_per_m,
    stirrup_bar_length_mm,
    hook_extension_mm,
)
from edca_code.scripts.core.code_family_integrity import (
    ACI, EC, PRODUCT, admissible_mask, classify_concrete_design_code,
    normalize_project_code_family,
)
from edca_code.scripts.early_design_assumptions.independent_rc_pt_space import (
    enumerate_pt_thickness_in, pt_minimum_thickness_in, pt_seed_thickness_in,
    PT_PRACTICAL_MIN_THICKNESS_IN,
)


# ── R-C: two-leg counting ────────────────────────────────────────────────────

def test_RC_hand_calculable_beam_link_volume():
    """300x500 beam, 35 mm cover, 10 mm links, H10 @ 200 two-leg.

    A_bar = pi*10^2/4 = 78.54 mm2 ; A_sw = 157.08 mm2 ; A_sw/s = 0.7854 mm2/mm.
    Stirrup centreline: (300-70-10) x (500-70-10) = 220 x 420
      perimeter = 2*(220+420) = 1280 mm ; EC hooks = 2*max(5*10, 50) = 100 mm
      L_bar = 1380 mm
    5 stirrups per metre  ->  5 * 78.54 * 1380 = 541,926 mm3/m = 5.41926e-4 m3/m
    """
    a_bar = math.pi * 10.0 ** 2 / 4.0
    asw_s = 2 * a_bar / 200.0
    v = link_volume_m3_per_m(
        asw_over_s_mm2_per_mm=asw_s, b_mm=300.0, h_mm=500.0,
        cover_mm=35.0, link_diameter_mm=10.0, code_family="EC",
    )
    expected = (1000.0 / 200.0) * a_bar * 1380.0 / 1e9
    assert v == pytest.approx(expected, rel=1e-12)
    assert v == pytest.approx(5.41926e-4, rel=1e-5)


def test_RC_old_formula_was_exactly_double():
    """The pre-repair multiplier of 1000 (not 500) doubled the link steel."""
    asw_s = 0.7854
    b, h, c, phi = 300.0, 500.0, 35.0, 10.0
    L = stirrup_bar_length_mm(b_mm=b, h_mm=h, cover_mm=c, link_diameter_mm=phi, code_family="EC")
    new = link_volume_m3_per_m(
        asw_over_s_mm2_per_mm=asw_s, b_mm=b, h_mm=h, cover_mm=c,
        link_diameter_mm=phi, code_family="EC",
    )
    old_style = asw_s * 1000.0 * L / 1e9
    assert old_style / new == pytest.approx(2.0, rel=1e-12)


def test_RC_zero_shear_reinforcement_gives_zero_volume():
    assert link_volume_m3_per_m(
        asw_over_s_mm2_per_mm=0.0, b_mm=300.0, h_mm=500.0,
        cover_mm=35.0, link_diameter_mm=10.0,
    ) == 0.0


# ── R-D: geometry, not a hard-coded 400 mm leg ───────────────────────────────

def test_RD_bar_length_tracks_beam_depth():
    """Doubling the depth must lengthen the stirrup; the old code could not."""
    kw = dict(b_mm=300.0, cover_mm=35.0, link_diameter_mm=10.0, code_family="EC")
    shallow = stirrup_bar_length_mm(h_mm=300.0, **kw)
    deep = stirrup_bar_length_mm(h_mm=900.0, **kw)
    assert deep - shallow == pytest.approx(2.0 * 600.0, rel=1e-12)
    old_constant_leg = 2.0 * (300.0 + 400.0)
    assert shallow < old_constant_leg < deep


def test_RD_hook_extension_follows_code_family_not_seismic_10db():
    """Amendment 01: ACI 6 d_b (318-19 T25.3.2), EC 5 phi >= 50 mm (1992-1-1 8.5)."""
    assert hook_extension_mm(12.0, "ACI") == pytest.approx(2 * 6.0 * 12.0)
    assert hook_extension_mm(12.0, "EC") == pytest.approx(2 * 5.0 * 12.0)
    assert hook_extension_mm(8.0, "EC") == pytest.approx(2 * 50.0)   # 5*8=40 -> min 50
    assert hook_extension_mm(12.0, "ACI") != pytest.approx(2 * 10.0 * 12.0)


def test_RD_degenerate_section_returns_zero_not_negative():
    assert stirrup_bar_length_mm(
        b_mm=60.0, h_mm=500.0, cover_mm=35.0, link_diameter_mm=10.0
    ) == 0.0


# ── R-A: code-family integrity ───────────────────────────────────────────────

def _frame():
    return pd.DataFrame([
        {"system_family": "aci_gravity_column_18x18", "material_family": "concrete",
         "unit": "imperial", "rc_column_code_family": "ACI"},
        {"system_family": "ec_gravity_column_350x350", "material_family": "concrete",
         "unit": "metric", "rc_column_code_family": "EC2"},
        {"system_family": "aisc_hss244.5x4.8", "material_family": "steel",
         "unit": "imperial", "rc_column_code_family": ""},
        {"system_family": "uk_hfchs_508x17p5", "material_family": "steel",
         "unit": "metric", "rc_column_code_family": ""},
        {"system_family": "hasslacher_gl30h_200x240_column", "material_family": "timber",
         "unit": "metric", "rc_column_code_family": ""},
    ])


def test_RA_classification():
    codes = classify_concrete_design_code(_frame()).tolist()
    assert codes == [ACI, EC, PRODUCT, PRODUCT, PRODUCT]


def test_RA_aci_project_keeps_aci_concrete_and_all_products():
    keep = _frame()[admissible_mask(_frame(), "ASCE")]["system_family"].tolist()
    assert "aci_gravity_column_18x18" in keep
    assert "ec_gravity_column_350x350" not in keep      # the V5.1 substitution
    assert "aisc_hss244.5x4.8" in keep
    assert "uk_hfchs_508x17p5" in keep                  # steel stays (product)
    assert "hasslacher_gl30h_200x240_column" in keep    # timber stays (product)


def test_RA_ec_project_keeps_ec_concrete():
    keep = _frame()[admissible_mask(_frame(), "EC")]["system_family"].tolist()
    assert "ec_gravity_column_350x350" in keep
    assert "aci_gravity_column_18x18" not in keep


def test_RA_incompatible_pool_fails_closed():
    """An ASCE project offered only EC2 concrete retains no concrete member."""
    only_ec = _frame().iloc[[1]]
    assert not admissible_mask(only_ec, "ASCE").any()


def test_RA_unknown_project_code_excludes_nothing():
    assert admissible_mask(_frame(), "").all()


def test_RA_unclassifiable_concrete_fails_open():
    df = pd.DataFrame([{"system_family": "mystery_slab", "material_family": "concrete"}])
    assert classify_concrete_design_code(df).tolist() == [PRODUCT]
    assert admissible_mask(df, "ASCE").all()


def test_RA_metric_units_alone_are_not_evidence_of_ec_design():
    """A metric-expressed concrete row the catalogue never claimed for either
    code must not be excluded from an ASCE run on unit system alone."""
    df = pd.DataFrame([{"system_family": "generic_two_way_slab",
                        "material_family": "concrete", "unit": "metric"}])
    assert classify_concrete_design_code(df).tolist() == [PRODUCT]
    assert admissible_mask(df, "ASCE").all()


def test_RA_project_code_normalisation():
    assert normalize_project_code_family("ASCE") == ACI
    assert normalize_project_code_family("aci") == ACI
    assert normalize_project_code_family("EC") == EC
    assert normalize_project_code_family(None) == ""


# ── R-B: PT thickness bounds ─────────────────────────────────────────────────

def test_RB_no_candidate_below_the_guidance_seed():
    for span in (3.0, 4.090416, 6.0, 8.0, 10.1, 12.0):
        grid = enumerate_pt_thickness_in(span_m=span)
        assert min(grid) >= pt_seed_thickness_in(span_m=span) - 1e-9
        assert min(grid) >= PT_PRACTICAL_MIN_THICKNESS_IN - 1e-9


def test_RB_short_span_floor_is_the_practical_minimum():
    """At a very short span the span/45 seed falls below the detailing floor."""
    span = 2.0                                   # 78.7 in -> seed 2.0 in
    assert pt_seed_thickness_in(span_m=span) < PT_PRACTICAL_MIN_THICKNESS_IN
    assert pt_minimum_thickness_in(span_m=span) == PT_PRACTICAL_MIN_THICKNESS_IN


def test_RB_span30_ceiling_no_longer_truncates():
    """A 4.09 m span must be able to reach thicknesses above the old span/30."""
    grid = enumerate_pt_thickness_in(span_m=4.090416)
    assert max(grid) > 4.090416 / 0.0254 / 30.0


def test_RB_grid_is_a_half_inch_ladder_and_finite():
    grid = enumerate_pt_thickness_in(span_m=8.0)
    assert len(grid) < 40
    assert all(abs((v * 2) - round(v * 2)) < 1e-9 for v in grid)
    assert list(grid) == sorted(grid)


# ── R-E: secondary-beam count may be zero ────────────────────────────────────

def test_RE_secondary_beam_count_allows_zero():
    from edca_code.scripts.core.assembly_takeoff import AssemblyTakeoffEngine
    import inspect
    src = inspect.getsource(AssemblyTakeoffEngine._secondary_beam_count)
    assert "max(0, n_intermediate)" in src
    assert "max(1, n_intermediate)" not in src


@pytest.mark.parametrize("span_x,spacing,expected", [
    (8.0, 8.0, 0),    # floor spans the full bay -> no intermediate line
    (8.0, 4.0, 1),
    (12.0, 3.0, 3),
])
def test_RE_count_is_ceil_minus_one(span_x, spacing, expected):
    assert max(0, math.ceil(span_x / spacing) - 1) == expected


# ── R-F: integral band beams stay unreachable (volume conservation) ──────────

def test_RF_integral_band_candidates_are_not_admitted():
    """Band beams are generated but fail closed, so gross b*h cannot double-count."""
    import inspect
    from edca_code.scripts.core import independent_rc_pt_catalog as cat
    src = inspect.getsource(cat.add_rc_beams)
    assert 'family_supported = geometry.family == "rectangular"' in src
    assert "passed = passed and fit and family_supported" in src


def test_RF_rectangular_beam_concrete_is_gross_section_only():
    """Beam concrete is the gross b*h prism; the slab is billed by the floor."""
    from edca_code.scripts.code_checks.aci_rc_beam import check_aci_rc_beam
    r = check_aci_rc_beam(h_m=0.6, b_m=0.3, L_m=6.0, g_k=30.0, q_k=15.0, log_messages=False)
    assert r["concrete_volume_m3_per_m"] == pytest.approx(0.6 * 0.3, rel=1e-12)


# ── R-G: withdrawn — the simplification must still be in force ───────────────

def test_RG_longitudinal_schedule_is_not_implemented():
    """Amendment 01 A01.1: peak-As-over-full-length is retained, undisturbed."""
    import inspect
    from edca_code.scripts.code_checks import rc_beam
    src = inspect.getsource(rc_beam.check_rc_beam)
    assert "res.rebar_volume_m3_per_m    = (As_req + res.As2_mm2) / 1e6" in src
    with pytest.raises(ModuleNotFoundError):
        import edca_code.scripts.core.beam_bar_schedule  # noqa: F401
