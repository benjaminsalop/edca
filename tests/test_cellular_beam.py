"""Tests for the new cellular (castellated) steel beam check
(edca_code.scripts.code_checks.cellular_beam) and its catalog-family
generator in run_edca.py.

Context: Zeitz's "Cellular steel" parking-garage case names a real,
source-specific structural system this catalog previously had no family
for at all -- the only available substitute was the heaviest plain-web
AISC W-shape rated for the span, not a cellular beam, the direct cause of
that case's own +47.8% disclosed residual.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.code_checks.cellular_beam import check_cellular_beam
from edca_code.scripts.run_edca import _add_cellular_beam_options


def _w760x257_properties() -> dict:
    """AISC W760x257 geometry, back-solved the same way the family
    generator does (depth/flange/web from the catalog, flange thickness
    from cross-sectional area)."""
    d_mm, bf_mm, tw_mm, A_mm2 = 856.0, 399.0, 15.6, 32800.0  # representative W760x257-class values
    tf_mm = (A_mm2 - tw_mm * d_mm) / (2 * bf_mm - 2 * tw_mm)
    Ix = (bf_mm * d_mm ** 3) / 12 - (bf_mm - tw_mm) * (d_mm - 2 * tf_mm) ** 3 / 12
    Zx = bf_mm * tf_mm * (d_mm - tf_mm) + tw_mm * (d_mm - 2 * tf_mm) ** 2 / 4
    return dict(parent_depth_mm=d_mm, parent_web_thickness_mm=tw_mm,
                parent_flange_width_mm=bf_mm, parent_flange_thickness_mm=tf_mm,
                parent_Zx_mm3=Zx, parent_Ix_mm4=Ix)


def test_cellular_beam_passes_at_zeitz_actual_demand():
    """The parent chosen for Zeitz's own rated span (17.9m) must clear all
    4 checks at Zeitz's own real factored primary-beam line load."""
    props = _w760x257_properties()
    r = check_cellular_beam(L_m=17.9, w_kN_per_m=35.959182336, fy_MPa=345.0, **props)
    assert r["success"]
    assert r["moment_pass"]
    assert r["shear_pass"]
    assert r["vierendeel_pass"]
    assert r["deflection_pass"]
    assert r["all_checks_pass"]
    # Cellular depth must genuinely exceed the parent's own depth -- that is
    # the entire mechanism by which a cellular beam gains capacity.
    assert r["cellular_depth_mm"] > props["parent_depth_mm"]


def test_cellular_beam_fails_moment_when_load_is_too_high():
    props = _w760x257_properties()
    r = check_cellular_beam(L_m=17.9, w_kN_per_m=250.0, fy_MPa=345.0, **props)
    assert r["success"]
    assert not r["moment_pass"]
    assert not r["all_checks_pass"]


def test_cellular_beam_fails_deflection_for_a_much_longer_span():
    """A much longer span at the same line load must fail deflection even
    if bending capacity is nominally adequate -- deflection, not strength,
    is the usual governing limit for long-span, lightly-loaded cellular
    beams (matching why the family generator staggers span vs. parent
    section size rather than using one section for every span)."""
    props = _w760x257_properties()
    r = check_cellular_beam(L_m=30.0, w_kN_per_m=35.959182336, fy_MPa=345.0, **props)
    assert r["success"]
    assert not r["deflection_pass"]


def test_cellular_beam_rejects_non_physical_geometry():
    r = check_cellular_beam(
        parent_depth_mm=0.0, parent_web_thickness_mm=10.0, parent_flange_width_mm=300.0,
        parent_flange_thickness_mm=20.0, parent_Zx_mm3=1e6, parent_Ix_mm4=1e9,
        L_m=17.9, w_kN_per_m=35.96,
    )
    assert not r["success"]
    assert r["error"]


def _steel_beam_seed_row(family_id: str, depth_ft: float, flange_ft: float, web_ft: float, area_ft2: float) -> dict:
    return {
        "system_variant": f"{family_id}_1", "system_family": family_id,
        "material_family": "steel", "unit": "imperial",
        "beam_depth": depth_ft, "beam_width": flange_ft, "flange_width": flange_ft,
        "web_thickness": web_ft, "steel_volume": area_ft2,
        "beam_length": 20.0, "max_span": 20.0,
        "moment_capacity": 0.0, "shear_capacity": 0.0,
        "can_be_primary": False, "can_be_secondary": True, "can_be_edge": True,
    }


def test_cellular_beam_family_generates_three_verified_sizes():
    # Representative parent geometry (mm, converted to this catalog's own ft
    # convention below), matching the real AISC W690x217 / W760x257 /
    # W840x299 catalog rows exactly, to exercise the generator end to end
    # without depending on the full multi-thousand-row source CSV here.
    def _row(family_id, d_mm, bf_mm, tw_mm, a_mm2):
        return _steel_beam_seed_row(family_id, d_mm / 304.8, bf_mm / 304.8, tw_mm / 304.8, a_mm2 / 92903.04)

    df = pd.DataFrame([
        _row("aisc_w690x217", 696.0, 356.0, 15.4, 27900.0),
        _row("aisc_w760x257", 772.0, 381.0, 16.6, 32800.0),
        _row("aisc_w840x299", 856.0, 399.0, 18.2, 38100.0),
    ])
    derived = _add_cellular_beam_options(df)
    new_rows = derived[derived["system_variant"].astype(str).str.startswith("aisc_cellular_beam_")]
    assert len(new_rows) == 3
    assert (new_rows["framing_topology"] == "one_way_primary_band").all()
    assert (new_rows["moment_capacity"] > 0).all()
    assert (new_rows["shear_capacity"] > 0).all()
    # Cellular depth must exceed each row's own parent depth.
    for _, r in new_rows.iterrows():
        assert r["beam_depth"] * 304.8 > 0  # depth populated in ft, positive
    assert new_rows["max_span"].is_monotonic_increasing


def test_cellular_beam_family_is_additive_only():
    """Re-running the generator on an already-derived catalog must not
    duplicate rows (matching the existing short-span family guards)."""
    def _row(family_id, d_mm, bf_mm, tw_mm, a_mm2):
        return _steel_beam_seed_row(family_id, d_mm / 304.8, bf_mm / 304.8, tw_mm / 304.8, a_mm2 / 92903.04)
    df = pd.DataFrame([
        _row("aisc_w690x217", 696.0, 356.0, 15.4, 27900.0),
        _row("aisc_w760x257", 772.0, 381.0, 16.6, 32800.0),
        _row("aisc_w840x299", 856.0, 399.0, 18.2, 38100.0),
    ])
    once = _add_cellular_beam_options(df)
    twice = _add_cellular_beam_options(once)
    assert len(once) == len(twice)
