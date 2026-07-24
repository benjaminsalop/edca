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


def test_pt_family_generates_9_10_11in_not_8in():
    out = _add_pt_flat_plate_punching_reinforced_options(_seeded_floor("pt_flat_12in_aci"))
    new_rows = out[out["system_variant"].astype(str).str.startswith("aci_pt_flatplate_punch_")]
    assert set(new_rows["slab_depth"]) == {9.0, 10.0, 11.0}
    assert (new_rows["concrete_volume"] < 1.0).all()  # lighter than the seed 12in row
    assert (new_rows["rebar_volume"] > 0).all()
    assert (new_rows["pt_volume"] > 0).all()


def test_rc_family_generates_9_10_11in_not_8in():
    out = _add_rc_flat_plate_punching_reinforced_options(_seeded_floor("aci_cip_flatplate_12p0in"))
    new_rows = out[out["system_variant"].astype(str).str.startswith("aci_rc_flatplate_punch_")]
    assert set(new_rows["slab_depth"]) == {9.0, 10.0, 11.0}
    assert (new_rows["concrete_volume"] < 1.0).all()
    assert (new_rows["rebar_volume"] > 0).all()


def test_pt_family_is_additive_only():
    seed = _seeded_floor("pt_flat_12in_aci")
    once = _add_pt_flat_plate_punching_reinforced_options(seed)
    twice = _add_pt_flat_plate_punching_reinforced_options(once)
    assert len(once) == len(twice)


def test_rc_family_is_additive_only():
    seed = _seeded_floor("aci_cip_flatplate_12p0in")
    once = _add_rc_flat_plate_punching_reinforced_options(seed)
    twice = _add_rc_flat_plate_punching_reinforced_options(once)
    assert len(once) == len(twice)
