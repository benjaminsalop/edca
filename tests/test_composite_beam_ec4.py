"""Tests for the EC4 composite primary-beam check
(edca_code.scripts.code_checks.composite_beam_ec4) and its catalog-family
generator in run_edca.py.

Context: Warneford's "Composite Deck Floor, Steel Primary Beams" class
over-predicts primary-beam steel by ~+59% at the 9.0m span -- the selected
bare-steel section passes every check this codebase implements, but no
check anywhere models shear-stud composite action with the slab, which
real composite design relies on to use a lighter section for the same
span/load.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.code_checks.composite_beam_ec4 import check_composite_beam_ec4
from edca_code.scripts.run_edca import _add_composite_primary_beam_options

# Warneford's own real 9.0m composite-primary-beam demand (see run_edca.py's
# _add_composite_primary_beam_options docstring/constants).
_L_M = 9.0
_TRIB_M = 6.6
_H_C_MM = 80.0
_FCK_MPA = 30.0
_FY_MPA = 355.0
_W_FINAL_KN_PER_M = 69.003

# UB 610x178x82, verified by hand as the lightest bare-steel-equivalent
# section that clears every EC4 composite check at the demand above.
_PASSING_SECTION = dict(
    parent_depth_mm=598.6, parent_flange_width_mm=177.9,
    parent_web_thickness_mm=10.0, parent_flange_thickness_mm=13.145,
)
# UB 356x171x57, much lighter/shallower -- fails on moment/deflection even
# as bare steel, let alone as the section EDCA would need to beat.
_FAILING_SECTION = dict(
    parent_depth_mm=358.0, parent_flange_width_mm=172.2,
    parent_web_thickness_mm=8.1, parent_flange_thickness_mm=13.285,
)


def _w_construction(mass_per_m_kg: float) -> float:
    self_weight = mass_per_m_kg * 9.81 / 1000.0
    wet_concrete = 24.0 * 0.096167 * _TRIB_M
    return self_weight + wet_concrete


def test_ub610x178x82_passes_all_checks_at_warneford_9m_demand():
    r = check_composite_beam_ec4(
        **_PASSING_SECTION, L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=_H_C_MM,
        f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA, w_final_kN_per_m=_W_FINAL_KN_PER_M,
        w_construction_kN_per_m=_w_construction(81.6),
    )
    assert r["success"]
    assert r["moment_pass"]
    assert r["shear_pass"]
    assert r["construction_stage_pass"]
    assert r["deflection_pass"]
    assert r["all_checks_pass"]
    # The whole point of composite action: plastic resistance must exceed
    # what the same section could do as bare steel alone (Rs at full yield,
    # ignoring the concrete, is a lower bound -- Mpl,Rd here must be higher
    # because the concrete flange contributes compression capacity).
    assert r["Mpl_Rd_kNm"] > r["Rs_kN"] * (_PASSING_SECTION["parent_depth_mm"] / 1000.0) / 2.0


def test_much_lighter_section_fails():
    r = check_composite_beam_ec4(
        **_FAILING_SECTION, L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=_H_C_MM,
        f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA, w_final_kN_per_m=_W_FINAL_KN_PER_M,
        w_construction_kN_per_m=_w_construction(57.0),
    )
    assert r["success"]
    assert not r["all_checks_pass"]


def test_pna_falls_in_steel_for_thin_topping_on_substantial_section():
    """A thin composite topping on a large steel section should genuinely
    require the PNA-in-steel branch, not the simpler PNA-in-slab formula."""
    r = check_composite_beam_ec4(
        **_PASSING_SECTION, L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=_H_C_MM,
        f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA, w_final_kN_per_m=_W_FINAL_KN_PER_M,
        w_construction_kN_per_m=_w_construction(81.6),
    )
    assert r["pna_location"] == "steel"
    assert r["Rc_kN"] < r["Rs_kN"]


def test_pna_falls_in_slab_for_a_very_thick_topping():
    """A much thicker topping on the same steel section should flip the
    PNA into the slab (Rc >= Rs) and still return a sane, larger moment
    capacity than the thin-topping case."""
    thick = check_composite_beam_ec4(
        **_PASSING_SECTION, L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=400.0,
        f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA, w_final_kN_per_m=_W_FINAL_KN_PER_M,
        w_construction_kN_per_m=_w_construction(81.6),
    )
    thin = check_composite_beam_ec4(
        **_PASSING_SECTION, L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=_H_C_MM,
        f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA, w_final_kN_per_m=_W_FINAL_KN_PER_M,
        w_construction_kN_per_m=_w_construction(81.6),
    )
    assert thick["pna_location"] == "slab"
    assert thick["Rc_kN"] >= thick["Rs_kN"]
    assert thick["Mpl_Rd_kNm"] > thin["Mpl_Rd_kNm"]


def test_rejects_non_physical_geometry():
    r = check_composite_beam_ec4(
        parent_depth_mm=0.0, parent_flange_width_mm=180.0,
        parent_web_thickness_mm=10.0, parent_flange_thickness_mm=13.0,
        L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=_H_C_MM,
        f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA, w_final_kN_per_m=_W_FINAL_KN_PER_M,
        w_construction_kN_per_m=10.0,
    )
    assert not r["success"]
    assert r["error"]


def _steel_beam_seed_row(family_id: str, depth_m: float, flange_m: float, web_m: float, area_m2: float) -> dict:
    return {
        "system_variant": f"{family_id}_1", "system_family": family_id,
        "beam_family_id": family_id, "beam_variant_id": f"{family_id}_1",
        "material_family": "steel", "unit_system": "metric",
        "beam_depth": depth_m, "flange_width": flange_m, "web_thickness": web_m,
        "steel_volume": area_m2, "beam_length": 9.0, "max_span": 9.0,
        "moment_capacity": 0.0, "shear_capacity": 0.0, "moment_unit": "kgf-m", "force_unit": "kgf",
        "intended_span_min_m": 7.0, "intended_span_max_m": 12.0,
        "can_be_primary": False, "can_be_secondary": True, "can_be_edge": True,
    }


def test_composite_beam_family_generates_verified_sizes_and_tags_units():
    df = pd.DataFrame([
        _steel_beam_seed_row("uk_ub_533x165x85", 0.5349, 0.1665, 0.0103, 0.0108),
        _steel_beam_seed_row("uk_ub_610x178x82", 0.5986, 0.1779, 0.0100, 0.0104),
        _steel_beam_seed_row("uk_ub_610x178x92", 0.6030, 0.1788, 0.0109, 0.0117),
    ])
    derived = _add_composite_primary_beam_options(df)
    new_rows = derived[derived["system_variant"].astype(str).str.startswith("uk_composite_beam_")]
    assert len(new_rows) >= 1
    assert (new_rows["moment_capacity"] > 0).all()
    assert (new_rows["shear_capacity"] > 0).all()
    # The whole point of this fix: moment_unit/force_unit must be tagged
    # kNm/kN, not inherited as the parent's kgf-m/kgf (which would silently
    # shrink these already-correct values by the kgf->kN factor).
    assert (new_rows["moment_unit"] == "kNm").all()
    assert (new_rows["force_unit"] == "kN").all()
    assert (new_rows["can_be_primary"] == True).all()
    assert (new_rows["can_be_secondary"] == False).all()


def test_composite_beam_family_is_additive_only():
    df = pd.DataFrame([
        _steel_beam_seed_row("uk_ub_533x165x85", 0.5349, 0.1665, 0.0103, 0.0108),
        _steel_beam_seed_row("uk_ub_610x178x82", 0.5986, 0.1779, 0.0100, 0.0104),
        _steel_beam_seed_row("uk_ub_610x178x92", 0.6030, 0.1788, 0.0109, 0.0117),
    ])
    once = _add_composite_primary_beam_options(df)
    twice = _add_composite_primary_beam_options(once)
    assert len(once) == len(twice)
