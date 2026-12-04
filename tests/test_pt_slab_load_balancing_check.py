"""Tests for the new PT flat-slab load-balancing check (check_pt_slab) and
its wiring into _evaluate_component_carbon (run_edca.py).

Context: cast-in-place PT flat slabs (floor_type == "pt_slab") previously
had no live sizing check at all -- pt_volume was a static catalog lookup,
picked by nearest (depth, sdl/ll bracket) match, never re-derived for the
project's actual span, unlike every other RC-adjacent quantity in this
codebase. This adds a T.Y. Lin load-balancing check using the exact
parameters already documented in this project's own PT catalog rows (see
outputs/candidate_corrections/DESIGN_pt_slab_load_balancing_check_20260716.md),
wired in as a max(catalog, code-check) rescue, matching the existing
beam/column/two-way-slab-rebar override pattern in the same file.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.core.carbon import load_materials_table
from edca_code.scripts.code_checks.pt_slab import check_pt_slab
from edca_code.scripts.run_edca import _evaluate_component_carbon

MATERIALS_PATH = "inputs/canonical/materials.csv"

_REQUIRED_LOADS = {"max_sdl": 3.3, "max_ll": 5.0, "max_total": 8.3}


@pytest.fixture(scope="module")
def materials_df() -> pd.DataFrame:
    return load_materials_table(MATERIALS_PATH).set_index("material_id")


# ---------------------------------------------------------------------------
# Unit-level physics: check_pt_slab
# ---------------------------------------------------------------------------

def test_load_balancing_hand_calculation():
    """Direct dimensional reproduction of the governing equations for a
    200mm slab, 6.6m span, self-weight 5.0 kPa (0.2m x 25 kN/m3), 3.5 kPa
    sdl -- using the catalog's own documented defaults (f_bal=0.80,
    fpe=1200 MPa, e=h-0.068m)."""
    r = check_pt_slab(h_m=0.20, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5,
                       code_family="EC", log_messages=False)
    assert r["success"]
    e_m = 0.20 - 0.068
    w_bal = 0.80 * (5.0 + 3.5)
    P_e = w_bal * 6.6 ** 2 / (8 * e_m)
    A_p = P_e * 1000.0 / 1200.0
    assert r["e_m"] == pytest.approx(e_m)
    assert r["P_e_kN_per_m"] == pytest.approx(P_e)
    assert r["A_p_mm2_per_m"] == pytest.approx(A_p)
    assert r["pt_volume_m3_per_m"] == pytest.approx(A_p * 1e-6)
    assert r["f_bal"] == pytest.approx(0.80)
    assert "not_code_not_calibration" in r["f_bal_provenance"]


def test_tendon_force_scales_with_span_squared():
    """The load-balancing relation P_e = w_bal*L^2/(8e) is quadratic in
    span -- this is the mechanism that gives PT tendon quantity genuine
    span-sensitivity, unlike the static catalog lookup it rescues."""
    r1 = check_pt_slab(h_m=0.20, L_m=6.0, w_self_kpa=5.0, w_sdl_kpa=3.5, log_messages=False)
    r2 = check_pt_slab(h_m=0.20, L_m=12.0, w_self_kpa=5.0, w_sdl_kpa=3.5, log_messages=False)
    assert r2["P_e_kN_per_m"] == pytest.approx(r1["P_e_kN_per_m"] * 4.0)


def test_thin_slab_zero_drape_fails_cleanly():
    """A slab thinner than the c_e allowance gives a non-physical
    (non-positive) drape and must fail, not silently divide by zero or a
    negative number."""
    r = check_pt_slab(h_m=0.05, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5, log_messages=False)
    assert not r["success"]
    assert r["status"] == "FAILED"


def test_ec_and_aci_code_family_give_different_supplementary_minimums():
    """The core load-balancing physics is code-family-agnostic (same P_e/
    A_p/pt_volume), but the supplementary minimum bonded-reinforcement
    check must differ: EC2 9.2.1.1 (reused from rc_beam) vs. the fixed ACI
    318-19 Table 8.6.2.3 ratio -- these are different formulas and must not
    silently coincide by construction."""
    ec = check_pt_slab(h_m=0.20, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5,
                        code_family="EC", f_ck_MPa=30.0, f_yk_MPa=500.0, log_messages=False)
    aci = check_pt_slab(h_m=0.20, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5,
                         code_family="ACI", log_messages=False)
    assert ec["pt_volume_m3_per_m"] == pytest.approx(aci["pt_volume_m3_per_m"])  # same core physics
    assert ec["As_bonded_min_mm2"] != pytest.approx(aci["As_bonded_min_mm2"])     # different code minimum
    # ACI 318-19 Table 8.6.2.3: 0.00075 x gross section (mm), independent of f_ck/f_yk.
    assert aci["As_bonded_min_mm2"] == pytest.approx(0.00075 * 1000.0 * 200.0)


def test_aci_minimum_prestress_flag_fires_below_125_psi():
    """A very thin/lightly loaded slab whose balanced prestress force falls
    below ACI 318-19's 125 psi (0.862 MPa) minimum average prestress must be
    flagged, not silently accepted."""
    r = check_pt_slab(h_m=0.50, L_m=3.0, w_self_kpa=12.5, w_sdl_kpa=0.5,
                       code_family="ACI", log_messages=False)
    assert r["success"]
    assert r["sigma_cp_MPa"] < 0.862
    assert r["precompression_within_target"] is False


def test_below_prestress_threshold_uses_full_shrinkage_temperature_ratio_not_at_supports_minimum():
    """Regression guard for a real defect: ACI 318-19 Table 8.6.2.3's reduced
    0.075% at-supports-only minimum bonded reinforcement ratio only applies
    when the average precompression meets the table's own 0.862 MPa (125psi)
    qualifying threshold. Below that threshold the slab does not get a
    'PT discount' -- it needs the full 24.4.3.2 shrinkage-and-temperature
    ratio (same formula aci_flatplate.py already uses for ordinary two-way
    slabs), applied over the gross section. This was previously always
    using the smaller 0.075% ratio regardless of which band applied,
    understating mild reinforcement for exactly the thin/short-span slabs
    (e.g. UCSB's 7-9in short-span family) where the exemption does not hold."""
    from edca_code.scripts.code_checks.aci_flatplate import _As_min_slab_mm2_per_m
    # Same case as test_aci_minimum_prestress_flag_fires_below_125_psi:
    # h=0.50m, below-threshold precompression.
    r = check_pt_slab(h_m=0.50, L_m=3.0, w_self_kpa=12.5, w_sdl_kpa=0.5,
                       code_family="ACI", log_messages=False)
    assert r["precompression_within_target"] is False
    expected = _As_min_slab_mm2_per_m(1000.0, 500.0, 500.0)  # f_yk_MPa default = 500.0
    assert r["As_bonded_min_mm2"] == pytest.approx(expected)
    # And strictly greater than the at-supports-only ratio that would have
    # applied if this slab qualified for the exemption.
    assert r["As_bonded_min_mm2"] > 0.00075 * 1000.0 * 500.0


def test_above_prestress_threshold_still_uses_at_supports_only_minimum():
    """Sibling guard: a slab that DOES meet the 0.862 MPa threshold must keep
    using the smaller, at-supports-only ratio -- the fix must not broaden the
    full shrinkage-and-temperature ratio to every ACI PT slab unconditionally."""
    r = check_pt_slab(h_m=0.20, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5,
                       code_family="ACI", log_messages=False)
    assert r["precompression_within_target"] is True
    assert r["As_bonded_min_mm2"] == pytest.approx(0.00075 * 1000.0 * 200.0)


# ---------------------------------------------------------------------------
# Integration: _evaluate_component_carbon wiring
# ---------------------------------------------------------------------------

def _pt_slab_row(floor_type="pt_slab", material_family="concrete", pt_volume=0.001093242,
                 unit="metric") -> dict:
    return {
        "component": "floor",
        "system_variant": "ec_pt_flatplate_200_1",
        "system_family": "ec_pt_flatplate_200",
        "floor_type": floor_type,
        "material_family": material_family,
        "beam_requirements": "none",
        "slab_depth": 200.0,
        "overall_depth": 200.0,
        "concrete_volume": 0.20,
        "rebar_volume": 0.0004,
        "pt_volume": pt_volume,
        "screed_volume": 0.0,
        "steel_volume": 0.0,
        "timber_volume": 0.0,
        "material_concrete_id": "concrete",
        "material_rebar_id": "rebar",
        "material_pt_id": "pt",
        "sdl": 3.5, "ll": 5.0, "max_span": 7.0,
        "unit": unit,
    }


def _evaluate(materials_df, row, span_x_m=6.6, span_y_m=6.6, governing_bay_span_m=6.6) -> pd.Series:
    df = pd.DataFrame([row])
    evaluated, _ = _evaluate_component_carbon(
        df, materials_df, span_x_m=span_x_m, span_y_m=span_y_m, storey_height_m=3.1,
        required_loads=_REQUIRED_LOADS, trib_width_m=span_y_m, storey_count=3,
        governing_bay_span_m=governing_bay_span_m,
    )
    return evaluated.iloc[0]


def test_pt_slab_rescue_can_only_increase_reported_quantity(materials_df):
    """The max(catalog, code-check) rescue must never report a smaller
    pt_volume than the static catalog value -- the same safety invariant
    every other override in this file already follows."""
    row = _pt_slab_row(pt_volume=0.0000001)  # deliberately far below any real design value
    r = _evaluate(materials_df, row, governing_bay_span_m=9.0)
    assert r["pt_volume_per_m2"] >= 0.0000001


def test_pt_slab_rescue_never_lowers_an_already_adequate_catalog_value(materials_df):
    """If the catalog's own value already exceeds what this code-check
    would independently derive (as observed for the reachable Warneford
    brackets), the rescue must leave it unchanged, not overwrite it
    downward."""
    row = _pt_slab_row(pt_volume=0.001093242)  # real ec_pt_flatplate_200 catalog value
    r = _evaluate(materials_df, row, governing_bay_span_m=6.6)
    assert r["pt_volume_per_m2"] == pytest.approx(0.001093242)


def test_pt_slab_check_does_not_fire_for_non_pt_slab_floor_types(materials_df):
    """Scope guard: a precast/hollowcore-style row that happens to carry a
    populated pt_volume (a fixed manufacturer strand spec) must not be
    routed through this check -- only floor_type == 'pt_slab' rows."""
    row = _pt_slab_row(floor_type="hollowcore", pt_volume=0.0005)
    # V3 requires a manufacturer panel mass before a hollowcore material
    # boundary is eligible for takeoff; this fixture is testing PT scope, not
    # the separate hollowcore product-data gate.
    row["panel_mass_kg_per_m2"] = 304.0
    r = _evaluate(materials_df, row, governing_bay_span_m=9.0)
    assert r["pt_volume_per_m2"] == pytest.approx(0.0005)


def test_pt_slab_check_responds_to_actual_demand_span_not_catalog_rating(materials_df):
    """Unlike the static catalog lookup (a fixed pt_volume regardless of how
    far below its own rated max_span the actual demand sits), the rescue
    quantity computed inside the check itself must strictly increase with
    the governing bay span -- the core defect this correction targets."""
    from edca_code.scripts.code_checks.pt_slab import check_pt_slab as _chk
    vals = [
        _chk(h_m=0.20, L_m=L, w_self_kpa=5.0, w_sdl_kpa=3.5, log_messages=False)["pt_volume_m3_per_m"]
        for L in (6.6, 7.5, 9.0)
    ]
    assert vals[0] < vals[1] < vals[2]


def test_pt_slab_check_uses_aci_branch_for_imperial_rows(materials_df):
    """An imperial-unit PT row must be checked against the fixed ACI 318-19
    Table 8.6.2.3 minimum bonded-reinforcement ratio, not the EC2 9.2.1.1
    formula. Its slab_depth (8, i.e. 8 inches -- the ACI catalog convention,
    distinct from the EC family's millimetre convention) must be read via
    the shared inches-aware _rc_section_dim_to_m helper, and the resulting
    SI (m3/m2) quantity must be round-tripped through the same ft-equivalent
    convention bom_per_m2_from_system_row applies to every other volumetric
    field on an imperial row -- with no catalog rebar value to compete with,
    the final reported quantity must equal the ACI minimum (summed over
    both design-strip directions) exactly, in true SI units."""
    row = _pt_slab_row(unit="imperial", pt_volume=1e-9)
    row["slab_depth"] = 8.0  # 8 inches, ACI convention
    row["overall_depth"] = 8.0
    row["rebar_volume"] = 0.0  # no catalog value to compete with the rescue
    r = _evaluate(materials_df, row, governing_bay_span_m=9.0)
    from edca_code.scripts.code_checks.pt_slab import ACI_MIN_BONDED_RATIO
    h_m = 8.0 * 0.0254
    per_direction = ACI_MIN_BONDED_RATIO * 1000.0 * (h_m * 1000.0) * 1e-6  # m3/m2 per direction
    assert r["rebar_volume_per_m2"] == pytest.approx(2 * per_direction, rel=1e-4)


# ---------------------------------------------------------------------------
# check_pt_slab_unbalanced_flexure: one-way PT slab flexural reinforcement
# for the moment load-balancing does NOT cancel.
# ---------------------------------------------------------------------------

def test_unbalanced_flexure_is_zero_when_balanced_moment_exceeds_factored_demand():
    """A heavily-balanced, lightly-loaded slab where the factored balanced-
    load moment already exceeds both the span and support factored demand
    must show zero (not negative) net flexural reinforcement -- the tendon
    is already covering the whole factored demand at that zone."""
    from edca_code.scripts.code_checks.pt_slab import check_pt_slab_unbalanced_flexure
    r = check_pt_slab_unbalanced_flexure(
        h_m=0.50, L_m=3.0, w_self_kpa=12.5, w_sdl_kpa=0.5, q_k_kpa=0.1, log_messages=False,
    )
    assert r["success"]
    assert r["M_net_span_kNm_per_m"] == 0.0
    assert r["As_flexure_span_mm2"] == 0.0


def test_unbalanced_flexure_governs_for_a_thin_short_span_slab_under_live_load():
    """UCSB's actual case (7in/14ft, ASCE Assembly 100psf LL): the balanced
    fraction only ever counteracts permanent load, so a real live load must
    always leave a nonzero net moment and nonzero required flexural steel
    at least at one zone (support, the larger of the two ACI Table 6.5.2
    coefficients)."""
    from edca_code.scripts.code_checks.pt_slab import check_pt_slab_unbalanced_flexure
    FT_TO_M = 0.3048
    h_m = 7.0 / 12.0 * FT_TO_M
    L_m = 14.0 * FT_TO_M
    w_self = h_m * 23.6
    sdl = 20.0 * 0.0478803
    ll = 100.0 * 0.0478803
    r = check_pt_slab_unbalanced_flexure(h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=sdl,
                                         q_k_kpa=ll, log_messages=False)
    assert r["success"]
    assert r["M_net_support_kNm_per_m"] > 0.0
    assert r["As_flexure_support_mm2"] > 0.0
    # ACI 318-19 Table 6.5.2: support coefficient (L^2/10) exceeds the span
    # coefficient (L^2/11) for the same wu, so support governs.
    assert r["M_support_kNm_per_m"] > r["M_span_kNm_per_m"]


def test_unbalanced_flexure_fails_cleanly_on_non_physical_geometry():
    from edca_code.scripts.code_checks.pt_slab import check_pt_slab_unbalanced_flexure
    r = check_pt_slab_unbalanced_flexure(
        h_m=0.05, L_m=6.6, w_self_kpa=5.0, w_sdl_kpa=3.5, q_k_kpa=2.0, log_messages=False,
    )
    assert not r["success"]
    assert r["error"]
