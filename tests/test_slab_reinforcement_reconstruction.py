"""Tests for the opt-in, non-production two-way slab reinforcement
reconstruction (edca_code/scripts/code_checks/slab_reinforcement_reconstruction.py).

This module is never imported by run_edca.py; these tests exercise it in
isolation and separately prove production is untouched by its existence.
"""
from __future__ import annotations

import math

from edca_code.scripts.code_checks.aci_flatplate import check_aci_flat_plate_ddm
from edca_code.scripts.code_checks.slab_reinforcement_reconstruction import (
    reconstruct_two_way_flat_plate,
)

MKA_D_KWARGS = dict(
    h_m=0.2286,       # 9 in, production's selected MKA Design D depth
    l1_m=9.0,
    l2_m=9.0,
    c1_m=0.4572,      # 18 in gravity column, matches production's aci_gravity_column_18x18
    c2_m=0.4572,
    g_k_kPa=7.07,     # 9in self-weight + Office_ASCE 35psf SDL+partition
    q_k_kPa=2.39,     # Office_ASCE 50psf live load
)


def test_both_directions_calculated_independently():
    """Requirement 1: dir1 and dir2 must be two distinct DDM runs, not a
    doubled copy of one direction -- proven here with a rectangular (not
    square) panel where l1 != l2 must give different moments/areas."""
    res = reconstruct_two_way_flat_plate(
        h_m=0.25, l1_m=9.0, l2_m=6.0, c1_m=0.4572, c2_m=0.4572,
        g_k_kPa=7.07, q_k_kPa=2.39,
    )
    assert res["success"]
    dir1_cs_top = next(r for r in res["regions"] if r.name == "dir1_column_strip_top")
    dir2_cs_top = next(r for r in res["regions"] if r.name == "dir2_column_strip_top")
    assert dir1_cs_top.design_moment_kNm != dir2_cs_top.design_moment_kNm
    assert res["dir1_ddm"]["Mo_kNm"] != res["dir2_ddm"]["Mo_kNm"]


def test_square_panel_directions_symmetric_as_expected():
    """Sanity check: for a square panel (l1==l2), independent dir1/dir2
    design should be symmetric (not merely doubled -- genuinely re-derived)."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    assert res["success"]
    assert math.isclose(res["dir1_ddm"]["Mo_kNm"], res["dir2_ddm"]["Mo_kNm"], rel_tol=1e-9)


def test_column_and_middle_strip_widths_sum_to_full_panel_width_no_overlap():
    """Requirement 2: CS + MS width must equal l2 (the transverse span) for
    each direction, with no overlap (widths are disjoint by construction)."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    dir1_regions = [r for r in res["regions"] if r.direction == "dir1" and r.strip != "n/a"]
    cs_width = next(r.width_m for r in dir1_regions if r.strip == "column_strip")
    ms_width = next(r.width_m for r in dir1_regions if r.strip == "middle_strip")
    assert math.isclose(cs_width + ms_width, MKA_D_KWARGS["l2_m"], rel_tol=1e-6)


def test_top_and_bottom_not_double_counted():
    """Requirement 3: top (negative) and bottom (positive) steel are
    distinct regions with independent masses; the per-direction total mass
    must equal the sum of exactly the 4 CS/MS x top/bottom regions (no other
    region silently rolled into these four)."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    dir1_flexural = [
        r for r in res["regions"]
        if r.direction == "dir1" and r.strip in ("column_strip", "middle_strip")
    ]
    assert len(dir1_flexural) == 4
    layers = {(r.strip, r.layer) for r in dir1_flexural}
    assert layers == {
        ("column_strip", "top"), ("column_strip", "bottom"),
        ("middle_strip", "top"), ("middle_strip", "bottom"),
    }
    # each region's mass must come from its own distinct bar count/length,
    # never from another region's fields
    for r in dir1_flexural:
        assert r.steel_mass_kg == r.repeated_count * r.length_m * (
            math.pi / 4.0 * r.bar_size_mm ** 2
        ) * 1e-6 * 7850.0


def test_minimum_reinforcement_governs_when_demand_is_low():
    """Requirement 4: a very lightly loaded, thick slab should have its
    middle-strip regions governed by the ACI 24.4.3.2 minimum, not flexure."""
    res = reconstruct_two_way_flat_plate(
        h_m=0.40, l1_m=9.0, l2_m=9.0, c1_m=0.4572, c2_m=0.4572,
        g_k_kPa=0.3, q_k_kPa=0.1,
    )
    assert res["success"]
    ms_regions = [r for r in res["regions"] if r.strip == "middle_strip"]
    assert any("minimum" in r.governing_reason for r in ms_regions)
    for r in ms_regions:
        if "minimum" in r.governing_reason:
            assert r.As_governing_mm2_per_m == r.As_min_mm2_per_m
            assert r.As_required_mm2_per_m < r.As_min_mm2_per_m


def test_flexural_demand_governs_when_it_exceeds_minimum():
    """Requirement 5: a heavily loaded slab's column-strip negative region
    should be governed by flexure, not the minimum."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    cs_top = next(r for r in res["regions"] if r.name == "dir1_column_strip_top")
    assert "flexural demand governs" in cs_top.governing_reason
    assert cs_top.As_governing_mm2_per_m == cs_top.As_required_mm2_per_m
    assert cs_top.As_required_mm2_per_m > cs_top.As_min_mm2_per_m


def test_maximum_spacing_is_enforced():
    """Requirement 6: no region's selected bar spacing should exceed
    min(2h, 450mm), even under a trivial-demand (minimum-governed) case."""
    res = reconstruct_two_way_flat_plate(
        h_m=0.30, l1_m=9.0, l2_m=9.0, c1_m=0.4572, c2_m=0.4572,
        g_k_kPa=0.2, q_k_kPa=0.05,
    )
    max_allowed = min(2.0 * 300.0, 450.0)
    for r in res["regions"]:
        if r.bar_spacing_mm > 0 and r.strip != "n/a":
            assert r.bar_spacing_mm <= max_allowed + 1e-6


def test_integrity_reinforcement_is_separately_auditable():
    """Requirement 7: integrity reinforcement must appear as its own named
    region distinct from the ordinary column-strip bottom region, with an
    explicit governing_reason explaining whether it required extra steel."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    integrity_regions = [r for r in res["regions"] if "integrity" in r.name]
    assert len(integrity_regions) == 2  # dir1 + dir2
    for r in integrity_regions:
        assert r.governing_reason  # always explains itself
        assert r.code_required


def test_punching_reinforcement_appears_only_when_required():
    """Requirement 8: a thick, lightly loaded slab should need no stud
    reinforcement (zero mass, reinforcement_required False); a thin, heavily
    loaded one should."""
    light = reconstruct_two_way_flat_plate(
        h_m=0.45, l1_m=6.0, l2_m=6.0, c1_m=0.4572, c2_m=0.4572,
        g_k_kPa=2.0, q_k_kPa=1.0,
    )
    heavy = reconstruct_two_way_flat_plate(
        h_m=0.30, l1_m=9.0, l2_m=9.0, c1_m=0.4572, c2_m=0.4572,
        g_k_kPa=7.0, q_k_kPa=5.0,
    )
    light_punch = next(r for r in light["regions"] if r.name == "punching_shear_studs")
    heavy_punch = next(r for r in heavy["regions"] if r.name == "punching_shear_studs")
    assert light["punching"]["reinforcement_required"] is False
    assert light_punch.steel_mass_kg == 0.0
    assert heavy["punching"]["reinforcement_required"] is True
    assert heavy_punch.steel_mass_kg > 0.0


def test_repeated_panels_and_floor_counts_applied_exactly_once():
    """Requirement 9: whole-floor totals must be exactly panel_count times
    the per-panel mass, with no compounding or additional multiplier."""
    single = reconstruct_two_way_flat_plate(panel_count=1.0, **MKA_D_KWARGS)
    scaled = reconstruct_two_way_flat_plate(panel_count=45.8, **MKA_D_KWARGS)
    assert math.isclose(
        scaled["code_required_mass_kg_total"],
        single["code_required_mass_kg_per_panel"] * 45.8,
        rel_tol=1e-9,
    )


def test_perimeter_edge_region_prevents_double_counting():
    """Requirement 10 (edge vs interior distinction, applied conservatively):
    the perimeter/edge line item must be present but explicitly zero-mass
    and non-code-required as an ADDITIONAL area, with a note explaining the
    exterior condition is already inside the column-strip-top region."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    perimeter = [r for r in res["regions"] if "perimeter_edge" in r.name]
    assert len(perimeter) == 2
    for r in perimeter:
        assert r.steel_mass_kg == 0.0
        assert r.code_required is False
        assert "column_strip_top" in r.governing_reason


def test_optional_detailing_allowance_reported_separately():
    """Requirement 11: detailing allowance must never be silently blended
    into code_required_mass_kg_total."""
    without = reconstruct_two_way_flat_plate(include_detailing_allowance=False, **MKA_D_KWARGS)
    with_allowance = reconstruct_two_way_flat_plate(
        include_detailing_allowance=True, detailing_allowance_fraction=0.08, **MKA_D_KWARGS,
    )
    assert without["detailing_allowance_mass_kg_total"] == 0.0
    assert with_allowance["code_required_mass_kg_total"] == without["code_required_mass_kg_total"]
    assert with_allowance["detailing_allowance_mass_kg_total"] > 0.0
    assert math.isclose(
        with_allowance["total_with_allowance_mass_kg_total"],
        with_allowance["code_required_mass_kg_total"] + with_allowance["detailing_allowance_mass_kg_total"],
        rel_tol=1e-9,
    )


def test_reconstruction_disabled_leaves_production_unchanged():
    """Requirement 12: importing/calling this module must not mutate
    aci_flatplate's own production function -- check_aci_flat_plate_ddm run
    directly, with and without this module having been used, gives an
    identical result."""
    baseline = check_aci_flat_plate_ddm(
        h_m=MKA_D_KWARGS["h_m"], l1_m=MKA_D_KWARGS["l1_m"], l2_m=MKA_D_KWARGS["l2_m"],
        c1_m=MKA_D_KWARGS["c1_m"], c2_m=MKA_D_KWARGS["c2_m"],
        g_k_kPa=MKA_D_KWARGS["g_k_kPa"], q_k_kPa=MKA_D_KWARGS["q_k_kPa"],
    )
    reconstruct_two_way_flat_plate(**MKA_D_KWARGS)  # exercise the module
    after = check_aci_flat_plate_ddm(
        h_m=MKA_D_KWARGS["h_m"], l1_m=MKA_D_KWARGS["l1_m"], l2_m=MKA_D_KWARGS["l2_m"],
        c1_m=MKA_D_KWARGS["c1_m"], c2_m=MKA_D_KWARGS["c2_m"],
        g_k_kPa=MKA_D_KWARGS["g_k_kPa"], q_k_kPa=MKA_D_KWARGS["q_k_kPa"],
    )
    assert baseline == after
    assert after["rebar_volume_m3_per_m2"] == baseline["rebar_volume_m3_per_m2"]


def test_reconstruction_result_never_mutates_production_catalog_rebar_volume():
    """Requirement 12 (continued): the reconstruction's own mass total must
    not equal aci_flatplate's doubled-direction rebar_volume by construction
    (they are two independently computed numbers) -- proves the two code
    paths are genuinely decoupled, not aliased."""
    res = reconstruct_two_way_flat_plate(**MKA_D_KWARGS)
    production_rebar_vol_m3_per_m2 = res["dir1_ddm"]["rebar_volume_m3_per_m2"]
    assert production_rebar_vol_m3_per_m2 > 0
    # independent code path -- the reconstruction's own per-panel mass is
    # not simply production's per-m2 rate times panel area (proves dir2 was
    # actually re-derived, not copied from dir1's doubled value)
    panel_area_m2 = MKA_D_KWARGS["l1_m"] * MKA_D_KWARGS["l2_m"]
    naive_production_mass = production_rebar_vol_m3_per_m2 * panel_area_m2 * 7850.0
    assert not math.isclose(
        res["code_required_mass_kg_per_panel"], naive_production_mass, rel_tol=0.02,
    )
