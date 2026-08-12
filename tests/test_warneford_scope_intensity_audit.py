from scripts.build_warneford_scope_intensity_audit import AREA, FLOORS


def test_literal_intensity_basis_is_per_floor_not_three_floor_area():
    assert AREA == 5690
    assert FLOORS == 3
    assert 840_000 / FLOORS / AREA == 49.209138840070295
