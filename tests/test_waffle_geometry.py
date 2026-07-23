import pytest

from edca_code.scripts.core.waffle_geometry import WaffleGeometry, volume_per_area


def test_orthogonal_waffle_bay_subtracts_intersection_once():
    # 100mm top + two 100x300mm ribs per 1m bay - their 100x100x300 overlap.
    assert volume_per_area(WaffleGeometry(0.10, 0.30, 0.10, 1.0, 1.0)) == pytest.approx(0.157)


def test_solid_zone_replaces_not_adds_to_ribbed_volume():
    assert volume_per_area(WaffleGeometry(0.10, 0.30, 0.10, 1.0, 1.0, 0.25)) == pytest.approx(0.21775)


def test_invalid_geometry_fails_loudly():
    with pytest.raises(ValueError):
        volume_per_area(WaffleGeometry(0.1, 0.3, 0.1, 0.0, 1.0))
