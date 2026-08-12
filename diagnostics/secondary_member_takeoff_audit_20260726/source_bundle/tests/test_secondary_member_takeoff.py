import math

from edca_code.scripts.core.secondary_member_takeoff import (
    enumerate_interior_secondary_members,
    fixed_area_plan_bays,
    secondary_member_takeoff_summary,
)


def test_fixed_area_plan_closes_exact_area_with_partial_bays():
    x_bays, y_bays = fixed_area_plan_bays(5690.0, 7.5, 6.6)
    assert x_bays[-1] < 7.5
    assert y_bays[-1] < 6.6
    assert math.isclose(sum(x_bays) * sum(y_bays), 5690.0, rel_tol=1e-12)


def test_member_ids_are_unique_and_direct_length_is_sum_of_members():
    members = enumerate_interior_secondary_members(
        area_m2=5690.0, bay_x_m=6.6, bay_y_m=6.6, interior_lines_per_bay=2,
    )
    assert len({member.member_id for member in members}) == len(members)
    summary = secondary_member_takeoff_summary(
        area_m2=5690.0, bay_x_m=6.6, bay_y_m=6.6, interior_lines_per_bay=2,
    )
    assert math.isclose(summary["physical_length_m"], sum(member.length_m for member in members), rel_tol=1e-12)
    assert all(member.classification == "interior_secondary" for member in members)


def test_more_interior_lines_increases_direct_takeoff_length():
    two = secondary_member_takeoff_summary(
        area_m2=5690.0, bay_x_m=7.5, bay_y_m=6.6, interior_lines_per_bay=2,
    )
    three = secondary_member_takeoff_summary(
        area_m2=5690.0, bay_x_m=7.5, bay_y_m=6.6, interior_lines_per_bay=3,
    )
    assert three["physical_length_m"] > two["physical_length_m"]
    assert three["physical_segments"] > two["physical_segments"]
