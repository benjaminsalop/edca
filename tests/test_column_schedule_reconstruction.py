"""Unit and synthetic-structural tests for the opt-in physical column-schedule
reconstruction module (edca_code/scripts/core/column_schedule_reconstruction.py).

This module is diagnostic-only: it is not imported by run_edca.py or
assembly_summary.py, and none of these tests touch production selection
behaviour or the protected Warneford/UCSB/Zeitz golden fixtures
(tests/fixtures/validated_column_golden.json).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from edca_code.scripts.core.column_schedule_reconstruction import (
    ColumnFamilyOption,
    build_class_schedule,
    build_column_schedule,
    classify_grid_nodes,
    compare_schedules,
    load_family_options,
    NormalizedTakeoff,
    tributary_areas_m2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Grid classification (audit points 1, 12)
# ---------------------------------------------------------------------------

def test_classify_grid_nodes_2x2_bays():
    # 2x2 bays -> 3x3 gridlines -> 1 interior, 4 edge, 4 corner (Wight &
    # MacGregor idealised tributary-area classification).
    g = classify_grid_nodes(2, 2)
    assert (g.interior, g.edge, g.corner) == (1, 4, 4)
    assert g.total == 9


def test_classify_grid_nodes_mka_d_8x8_grid():
    # MKA Design D control geometry (see MKA_COLUMN_PRACTICAL_MINIMUM_DIAGNOSTIC.md):
    # 9 m x 9 m bays over a square plate infers 7x7 bays -> 8x8 gridlines = 64 nodes.
    g = classify_grid_nodes(7, 7)
    assert g.total == 64
    assert g.interior == 36   # (8-2)*(8-2)
    assert g.edge == 24       # 2*6 + 2*6
    assert g.corner == 4
    assert g.interior + g.edge + g.corner == 64


def test_classify_grid_nodes_single_bay_all_corners():
    g = classify_grid_nodes(1, 1)
    assert (g.interior, g.edge, g.corner) == (0, 0, 4)


def test_classify_grid_nodes_strip_no_interior():
    # A one-bay-wide, three-bay-long strip has boundary columns only.
    g = classify_grid_nodes(1, 3)
    assert g.interior == 0
    assert g.corner == 4
    assert g.edge == 4
    assert g.total == 8


# ---------------------------------------------------------------------------
# Tributary area (audit point 1)
# ---------------------------------------------------------------------------

def test_tributary_areas_are_quartered_and_halved():
    trib = tributary_areas_m2(bay_x_m=9.0, bay_y_m=9.0)
    assert trib.interior_m2 == pytest.approx(81.0)
    assert trib.edge_m2 == pytest.approx(40.5)
    assert trib.corner_m2 == pytest.approx(20.25)


def test_tributary_area_weighted_total_is_conserved_for_large_grids():
    # As bay count grows, interior nodes dominate and the node-count-weighted
    # average tributary area converges to one bay area (i.e. classification
    # does not lose or invent floor area versus the uniform-grid assumption).
    g = classify_grid_nodes(20, 20)
    trib = tributary_areas_m2(bay_x_m=8.0, bay_y_m=8.0)
    weighted_total = (
        g.interior * trib.interior_m2 + g.edge * trib.edge_m2 + g.corner * trib.corner_m2
    )
    plan_area = (20 * 8.0) * (20 * 8.0)
    assert weighted_total == pytest.approx(plan_area, rel=0.05)


# ---------------------------------------------------------------------------
# Class-storey sizing (audit points 3, 6, 7, 9, 10)
# ---------------------------------------------------------------------------

_ACI_18X18 = ColumnFamilyOption(
    family_id="aci_gravity_column_18x18", variant_id="aci_gravity_column_18x18_1",
    width_m=18 * 0.0254, depth_m=18 * 0.0254,
    concrete_area_m2=(18 * 0.0254) ** 2, rebar_area_m2=0.024 * (18 * 0.0254) ** 2,
    f_c_mpa=34.4738, f_y_mpa=413.6856, is_aci=True,
)
_ACI_22X22 = ColumnFamilyOption(
    family_id="aci_gravity_column_22x22", variant_id="aci_gravity_column_22x22_1",
    width_m=22 * 0.0254, depth_m=22 * 0.0254,
    concrete_area_m2=(22 * 0.0254) ** 2, rebar_area_m2=0.024 * (22 * 0.0254) ** 2,
    f_c_mpa=34.4738, f_y_mpa=413.6856, is_aci=True,
)


def test_edge_and_corner_columns_size_smaller_than_interior_at_high_demand():
    # A single storey (no accumulation) with a high area load, where the
    # interior tributary demand exceeds 18x18 capacity but the corner
    # (quarter-area) demand does not: the reconstruction must be able to
    # select different sections per class instead of the single uniform
    # section production applies to every node.
    options = [_ACI_18X18, _ACI_22X22]
    interior_rows = build_class_schedule(
        column_class="interior", count=36, tributary_area_m2_=81.0,
        n_storeys=1, floor_to_floor_m=3.7,
        uls_area_load_kpa=100.0, service_area_load_kpa=70.0,
        options=options, storeys_by_floor=True,
    )
    corner_rows = build_class_schedule(
        column_class="corner", count=4, tributary_area_m2_=20.25,
        n_storeys=1, floor_to_floor_m=3.7,
        uls_area_load_kpa=100.0, service_area_load_kpa=70.0,
        options=options, storeys_by_floor=True,
    )
    assert interior_rows[0].option.variant_id == "aci_gravity_column_22x22_1"
    assert corner_rows[0].option.variant_id == "aci_gravity_column_18x18_1"


def test_mka_d_ground_storey_interior_demand_matches_forensic_audit():
    # RC_COLUMN_AXIAL_CAPACITY_FORENSIC_AUDIT.md's independently-derived
    # corrected ACI capacity for the 18x18in section is 4,187.852 kN, and the
    # MKA ground-storey demand (interior, full 9x9 m bay, 7 floors) is
    # 3,312.150 kN -> utilization 0.790895. This test reproduces that
    # governing-storey number through this module's own code path as a
    # cross-check against the (independent) forensic audit's hand
    # calculation, not a golden fixture.
    rows = build_class_schedule(
        column_class="interior", count=36, tributary_area_m2_=81.0011,
        n_storeys=7, floor_to_floor_m=3.7,
        uls_area_load_kpa=5.84136, service_area_load_kpa=5.84136,
        options=[_ACI_18X18], storeys_by_floor=True,
    )
    ground = rows[0]
    assert ground.factored_axial_kn == pytest.approx(3312.15, rel=1e-3)
    assert ground.capacity.capacity_kn == pytest.approx(4187.852, rel=2e-3)
    assert ground.utilization == pytest.approx(0.790895, rel=2e-3)


def test_fire_minimum_dimension_excludes_undersized_family_for_tall_buildings():
    # A hypothetical 12-storey building requires R90 (300 mm min per
    # EN 1992-1-2 Table 5.2a / column_design_engine._fire_min_dim_m), which a
    # 18x18in (457 mm) section satisfies but a synthetic 200 mm option would
    # not -- confirms the practical-minimum/fire-rating constraint (audit
    # point 10) is enforced independently of axial capacity.
    undersized = ColumnFamilyOption(
        family_id="synthetic_8x8", variant_id="synthetic_8x8_1",
        width_m=0.20, depth_m=0.20, concrete_area_m2=0.04, rebar_area_m2=0.001,
        f_c_mpa=34.4738, f_y_mpa=413.6856, is_aci=True,
    )
    rows = build_class_schedule(
        column_class="interior", count=1, tributary_area_m2_=1.0,
        n_storeys=12, floor_to_floor_m=3.7,
        uls_area_load_kpa=0.1, service_area_load_kpa=0.1,
        options=[undersized, _ACI_18X18], storeys_by_floor=False,
    )
    assert rows[0].option.variant_id == "aci_gravity_column_18x18_1"


# ---------------------------------------------------------------------------
# Full schedule + comparison against the normalized (production) takeoff
# ---------------------------------------------------------------------------

def test_build_column_schedule_totals_reasonable_for_mka_geometry():
    schedule = build_column_schedule(
        n_bays_x=7, n_bays_y=7, bay_x_m=9.0001344, bay_y_m=9.0001344,
        n_storeys=7, floor_to_floor_m=3.7,
        uls_area_load_kpa=5.84136, service_area_load_kpa=5.84136,
        options=[_ACI_18X18, _ACI_22X22],
    )
    assert schedule.classification.total == 64
    assert schedule.total_concrete_volume_m3 > 0
    assert schedule.total_rebar_mass_kg > 0
    # Every class present at this demand level (well below 22x22 capacity
    # even for the interior class) should size to the code-minimum 18x18.
    assert all(r.option.family_id == "aci_gravity_column_18x18" for r in schedule.rows)


def test_reconstructed_schedule_is_lighter_than_uniform_single_section_at_same_demand():
    # The production behaviour this module targets: one section (sized for
    # the worst-case interior demand) applied to every node. Reconstructing
    # with true edge/corner tributary areas can only ever produce an equal
    # or lighter total than that uniform baseline, because edge/corner
    # sections can never need to be larger than the interior section that
    # governs the uniform case. This is a structural sanity invariant, not a
    # target-tuned number.
    options = [_ACI_18X18, _ACI_22X22]
    schedule = build_column_schedule(
        n_bays_x=2, n_bays_y=2, bay_x_m=9.0, bay_y_m=9.0,
        n_storeys=1, floor_to_floor_m=3.7,
        uls_area_load_kpa=140.0, service_area_load_kpa=100.0,
        options=options,
    )
    uniform_section = max(
        (r.option for r in schedule.rows), key=lambda o: o.width_m * o.depth_m,
    )
    uniform_mass_kg = (
        uniform_section.width_m * uniform_section.depth_m * 3.7 * schedule.classification.total * 2400.0
    )
    assert schedule.total_concrete_mass_kg <= uniform_mass_kg + 1e-6
    # And strictly lighter in this fixture, since the interior demand forces
    # 22x22 while corner/edge remain on 18x18.
    assert schedule.total_concrete_mass_kg < uniform_mass_kg


def test_compare_schedules_reports_signed_delta():
    schedule = build_column_schedule(
        n_bays_x=7, n_bays_y=7, bay_x_m=9.0001344, bay_y_m=9.0001344,
        n_storeys=7, floor_to_floor_m=3.7,
        uls_area_load_kpa=5.84136, service_area_load_kpa=5.84136,
        options=[_ACI_18X18, _ACI_22X22],
    )
    normalized = NormalizedTakeoff(
        total_column_count=64,
        concrete_mass_kg=831576.0,   # current EDCA output for MKA D (COLUMN_SCOPE_AUDIT.md)
        rebar_mass_kg=104446.0,
        representative_section="aci_gravity_column_18x18",
    )
    cmp = compare_schedules(normalized, schedule)
    summary = cmp.summary()
    assert summary["normalized_total_columns"] == 64
    assert summary["reconstructed_total_columns"] == 64
    # Both schedules use 18x18 uniformly at this demand level, so the
    # reconstruction should closely match the normalized concrete mass
    # (confirms the reconstruction is not a hidden multiplier: it reproduces
    # the existing output when tributary differentiation doesn't change the
    # governing section).
    assert summary["concrete_mass_delta_pct"] == pytest.approx(0.0, abs=1.0)


# ---------------------------------------------------------------------------
# Catalog loader (read-only against the real canonical CSVs)
# ---------------------------------------------------------------------------

def test_load_family_options_finds_aci_gravity_column_catalog():
    inputs_dir = REPO_ROOT / "inputs" / "canonical"
    if not (inputs_dir / "column_variants.csv").exists():
        pytest.skip("canonical column catalog not present in this checkout")
    options = load_family_options("aci_gravity_column", inputs_dir=str(inputs_dir))
    families = {o.family_id for o in options}
    # MKA_COLUMN_PRACTICAL_MINIMUM_DIAGNOSTIC.md originally found only 18x18
    # and 22x22 square ACI gravity-column families in the catalog. The
    # 2026-07-26 catalog-gap-closure experiment
    # (COLUMN_CATALOG_GAP_EXPERIMENT.md) added 19x19/20x20/21x21 intermediate
    # families; this test now confirms all five are present and loadable.
    assert families == {
        "aci_gravity_column_18x18", "aci_gravity_column_19x19",
        "aci_gravity_column_20x20", "aci_gravity_column_21x21",
        "aci_gravity_column_22x22",
    }
    dims = sorted((round(o.width_m, 3), round(o.depth_m, 3)) for o in options)
    assert dims == [
        (round(size * 0.0254, 3), round(size * 0.0254, 3))
        for size in (18, 19, 20, 21, 22)
    ]
