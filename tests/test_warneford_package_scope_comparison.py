from scripts.build_warneford_package_scope_comparison import AREA, FLOORS


def test_package_comparison_uses_released_three_floor_area_basis():
    assert AREA == 5690
    assert FLOORS == 3
