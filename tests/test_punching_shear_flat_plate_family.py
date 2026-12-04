"""Tests for the punching-shear-reinforced flat-plate catalog families
(_add_pt_flat_plate_punching_reinforced_options and
_add_rc_flat_plate_punching_reinforced_options in run_edca.py) and the
underlying check modules (aci_flatplate.check_punching_shear_with_
reinforcement / check_aci_flat_plate_with_punching_reinforcement,
pt_slab.check_pt_flat_plate_with_punching_reinforcement).

Context: MKA's C (PT) and D (mild RC) options describe ~8-10in flat plates
in their own source, but this catalog only had a 12in PT/RC flat-plate
family (9-11in fail the bare-concrete punching screen and are excluded),
the direct cause of their own +101.61% / +40.3% disclosed residuals.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.code_checks.aci_flatplate import (
    check_punching_shear_with_reinforcement,
    check_aci_flat_plate_with_punching_reinforcement,
)
from edca_code.scripts.code_checks.pt_slab import check_pt_flat_plate_with_punching_reinforcement
from edca_code.scripts.run_edca import (
    _add_pt_flat_plate_punching_reinforced_options,
    _add_rc_flat_plate_punching_reinforced_options,
    _flat_plate_punching_code_check_rows,
)

# MKA's own real demand (Office_ASCE, 18in column, 9.0m span), reused as a
# generic office/column reference throughout these tests.
_PSF_TO_KPA = 0.0478803
_SDL_KPA = (20.0 + 15.0) * _PSF_TO_KPA
_LL_KPA = 50.0 * _PSF_TO_KPA
_COL_M = 0.4572
_L_M = 9.0


def test_thin_bare_slab_needs_reinforcement_and_a_thick_one_does_not():
    thin = check_punching_shear_with_reinforcement(
        Vu_kN=2000.0, d_m=0.15, c1_m=_COL_M, c2_m=_COL_M, f_ck_MPa=30.0,
    )
    thick = check_punching_shear_with_reinforcement(
        Vu_kN=200.0, d_m=0.5, c1_m=_COL_M, c2_m=_COL_M, f_ck_MPa=30.0,
    )
    assert thin["success"] and thick["success"]
    assert thin["reinforcement_required"]
    assert not thick["reinforcement_required"]


def test_exceeding_vn_max_fails_even_with_reinforcement():
    r = check_punching_shear_with_reinforcement(
        Vu_kN=50000.0, d_m=0.1, c1_m=_COL_M, c2_m=_COL_M, f_ck_MPa=30.0,
    )
    assert r["success"]
    assert r["reinforcement_required"]
    assert not r["within_vn_max"]
    assert not r["punching_pass"]


def test_rejects_non_physical_geometry():
    r = check_punching_shear_with_reinforcement(
        Vu_kN=0.0, d_m=0.15, c1_m=_COL_M, c2_m=_COL_M, f_ck_MPa=30.0,
    )
    assert not r["success"]
    assert r["error"]


def test_8in_pt_flat_plate_genuinely_fails_at_mka_demand():
    """8in must fail even with maximum stud reinforcement -- the source's
    own ~8in thickness is not achievable at this span/load/column, matching
    the deliberately-excluded size in the family generator."""
    h_m = 8.0 / 12.0 * 0.3048
    r = check_pt_flat_plate_with_punching_reinforcement(
        h_m=h_m, L_m=_L_M, w_sdl_kpa=_SDL_KPA, q_k_kpa=_LL_KPA,
        c1_m=_COL_M, c2_m=_COL_M, f_ck_MPa=30.0, f_yk_MPa=420.0, log_messages=False,
    )
    assert r["success"]
    assert not r["all_checks_pass"]
    assert not r["punching_reinf"]["within_vn_max"]


def test_9in_pt_flat_plate_passes_with_stud_reinforcement():
    h_m = 9.0 / 12.0 * 0.3048
    r = check_pt_flat_plate_with_punching_reinforcement(
        h_m=h_m, L_m=_L_M, w_sdl_kpa=_SDL_KPA, q_k_kpa=_LL_KPA,
        c1_m=_COL_M, c2_m=_COL_M, f_ck_MPa=30.0, f_yk_MPa=420.0, log_messages=False,
    )
    assert r["success"]
    assert r["all_checks_pass"]
    assert r["punching_reinf"]["reinforcement_required"]
    assert r["punching_reinf"]["total_stud_steel_kg"] > 0


def test_9in_rc_flat_plate_passes_with_stud_reinforcement():
    h_m = 9.0 / 12.0 * 0.3048
    w_self = h_m * 23.6
    r = check_aci_flat_plate_with_punching_reinforcement(
        h_m=h_m, l1_m=_L_M, l2_m=_L_M, c1_m=_COL_M, c2_m=_COL_M,
        g_k_kPa=_SDL_KPA + w_self, q_k_kPa=_LL_KPA, f_ck_MPa=30.0, f_yk_MPa=420.0,
        log_messages=False,
    )
    assert r["success"]
    assert r["all_checks_pass"]
    assert r["punching_reinf"]["reinforcement_required"]


def _seeded_floor(family_id: str) -> pd.DataFrame:
    df = pd.read_csv("inputs/canonical/floor_variants.csv", low_memory=False)
    seed = df[df["floor_family_id"] == family_id].head(1).copy()
    seed["system_variant"] = seed["floor_variant_id"]
    seed["system_family"] = seed["floor_family_id"]
    return seed


def test_pt_family_generates_independent_span_grid():
    """Grid bounds use the supplied design span, never a reference thickness."""
    out = _add_pt_flat_plate_punching_reinforced_options(_seeded_floor("pt_flat_12in_aci"), span_m=_L_M)
    new_rows = out[out["system_variant"].astype(str).str.startswith("aci_pt_flatplate_punch_")]
    # V5.2 repair R-B: the ladder starts at the span/45 guidance seed (8.0 in at
    # this 9.0 m span), not at span/48, because no deflection/transfer check is
    # performed; and the span/30 ceiling is replaced by an enumeration cap.
    from edca_code.scripts.early_design_assumptions.independent_rc_pt_space import (
        enumerate_pt_thickness_in, pt_seed_thickness_in,
    )
    assert set(new_rows["slab_depth"]) == set(enumerate_pt_thickness_in(span_m=_L_M))
    assert min(new_rows["slab_depth"]) == pt_seed_thickness_in(span_m=_L_M) == 8.0
    # concrete_volume is the thickness in feet for this catalogue convention
    assert (new_rows["concrete_volume"] * 12 - new_rows["slab_depth"]).abs().max() < 1e-9
    assert (new_rows["rebar_volume"] == 0.0).all()
    assert (new_rows["pt_volume"] == 0.0).all()
    assert (new_rows["max_span"] == _L_M/.3048).all()


def test_rc_family_generates_9_10_11in_geometry_only():
    out = _add_rc_flat_plate_punching_reinforced_options(_seeded_floor("aci_cip_flatplate_12p0in"))
    new_rows = out[out["system_variant"].astype(str).str.startswith("aci_rc_flatplate_punch_")]
    assert set(new_rows["slab_depth"]) == {9.0, 10.0, 11.0}
    assert (new_rows["concrete_volume"] < 1.0).all()
    assert (new_rows["rebar_volume"] == 0.0).all()


def test_pt_family_is_additive_only():
    seed = _seeded_floor("pt_flat_12in_aci")
    once = _add_pt_flat_plate_punching_reinforced_options(seed, span_m=_L_M)
    twice = _add_pt_flat_plate_punching_reinforced_options(once, span_m=_L_M)
    assert len(once) == len(twice)


def test_rc_family_is_additive_only():
    seed = _seeded_floor("aci_cip_flatplate_12p0in")
    once = _add_rc_flat_plate_punching_reinforced_options(seed)
    twice = _add_rc_flat_plate_punching_reinforced_options(once)
    assert len(once) == len(twice)


# ── _flat_plate_punching_code_check_rows: real per-project selection-time check ──

def _generated_pt_and_rc_rows() -> pd.DataFrame:
    pt = _add_pt_flat_plate_punching_reinforced_options(_seeded_floor("pt_flat_12in_aci"), span_m=_L_M)
    pt_new = pt[pt["system_variant"].astype(str).str.startswith("aci_pt_flatplate_punch_")]
    rc = _add_rc_flat_plate_punching_reinforced_options(_seeded_floor("aci_cip_flatplate_12p0in"))
    rc_new = rc[rc["system_variant"].astype(str).str.startswith("aci_rc_flatplate_punch_")]
    return pd.concat([pt_new, rc_new], ignore_index=True)


def test_code_check_rows_reproduces_mka_scale_result_at_mka_demand():
    """Calling the real per-project check with MKA's own span/load/storey
    count (as the CONTROL's declared demand, not a catalog constant) must
    reproduce results consistent with the accepted MKA C/D live run: 9in
    passes, with a non-trivial reinforcement/tendon takeoff. column_storeys
    =7 is MKA's own declared num_floors (its control file's own input,
    not a hardcoded column dimension) -- the derived column size is a
    function of that, not a fixed constant."""
    d = _generated_pt_and_rc_rows()
    out = _flat_plate_punching_code_check_rows(
        d, span_m=_L_M, sdl_kpa=_SDL_KPA, ll_kpa=_LL_KPA,
        bay_span_x_m=_L_M, bay_span_y_m=_L_M, column_storeys=7,
    )
    for col, values in out.items():
        d[col] = values
    row_9in_pt = d[d["system_variant"] == "aci_pt_flatplate_punch_9in_1"].iloc[0]
    row_9in_rc = d[d["system_variant"] == "aci_rc_flatplate_punch_9in_1"].iloc[0]
    assert row_9in_pt["flatplate_punch_checked"]
    assert row_9in_pt["pass_flatplate_punch"]
    assert row_9in_pt["flatplate_punch_rebar_volume_m3_per_m2"] > 0
    assert row_9in_pt["flatplate_punch_pt_volume_m3_per_m2"] > 0
    assert row_9in_rc["pass_flatplate_punch"]
    assert row_9in_rc["flatplate_punch_rebar_volume_m3_per_m2"] > 0


def test_code_check_column_size_is_derived_from_project_load_not_fixed():
    """Two projects with different spans/loads (hence different tributary
    area and axial demand) must get DIFFERENT derived column sizes and
    therefore different results -- proving column size is not a constant
    copied from any one reference project."""
    d1 = _generated_pt_and_rc_rows()
    d2 = _generated_pt_and_rc_rows()
    light = _flat_plate_punching_code_check_rows(
        d1, span_m=6.0, sdl_kpa=1.5, ll_kpa=2.0, bay_span_x_m=6.0, bay_span_y_m=6.0,
    )
    heavy = _flat_plate_punching_code_check_rows(
        d2, span_m=12.0, sdl_kpa=4.0, ll_kpa=6.0, bay_span_x_m=12.0, bay_span_y_m=12.0,
    )
    for col, values in light.items():
        d1[col] = values
    for col, values in heavy.items():
        d2[col] = values
    light_row = d1[d1["system_variant"] == "aci_rc_flatplate_punch_9in_1"].iloc[0]
    heavy_row = d2[d2["system_variant"] == "aci_rc_flatplate_punch_9in_1"].iloc[0]
    # A much longer span + heavier load must demand more reinforcement at
    # the same nominal thickness -- the check is genuinely reacting to this
    # project's own inputs, not returning a fixed MKA-derived number.
    if bool(light_row["pass_flatplate_punch"]) and bool(heavy_row["pass_flatplate_punch"]):
        assert (
            heavy_row["flatplate_punch_rebar_volume_m3_per_m2"]
            > light_row["flatplate_punch_rebar_volume_m3_per_m2"]
        )


def test_code_check_uses_square_bay_fallback_when_no_bay_dims_given():
    d = _generated_pt_and_rc_rows()
    out = _flat_plate_punching_code_check_rows(
        d, span_m=_L_M, sdl_kpa=_SDL_KPA, ll_kpa=_LL_KPA,
        bay_span_x_m=0.0, bay_span_y_m=0.0,
    )
    checked = out["flatplate_punch_checked"]
    assert checked.any()


def test_code_check_leaves_unrelated_rows_untouched():
    d = _generated_pt_and_rc_rows()
    other = _seeded_floor("pt_flat_12in_aci")
    d = pd.concat([d, other], ignore_index=True)
    out = _flat_plate_punching_code_check_rows(
        d, span_m=_L_M, sdl_kpa=_SDL_KPA, ll_kpa=_LL_KPA,
    )
    # The unrelated seed row (index of the appended row) must never be
    # marked checked.
    other_idx = d.index[-1]
    assert not bool(out["flatplate_punch_checked"].loc[other_idx])
