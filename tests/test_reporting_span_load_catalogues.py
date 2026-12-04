import pandas as pd
import pytest

from edca_code.scripts.core.reporting_legacy import _prepare_span_load_points


def test_span_load_points_normalise_and_do_not_mix_member_bases():
    raw = pd.DataFrame(
        [
            {
                "component": "floor", "max_span": 6.0, "sdl": 2.0, "ll": 3.0,
                "floor_load_unit": "kN/m2", "system_variant": "floor_1",
            },
            {
                "component": "beam", "max_span": 6.0, "load_capacity": 1000.0,
                "line_load_unit": "lbf/ft", "system_variant": "beam_1",
            },
            {
                "component": "column", "max_span": 6.0, "axial_capacity": 1000.0,
                "system_variant": "column_1",
            },
            {
                "component": "lateral", "max_span": 6.0, "moment_capacity": 1000.0,
                "system_variant": "lateral_1",
            },
        ]
    )

    points = _prepare_span_load_points(raw).set_index("system_variant")

    assert set(points.index) == {"floor_1", "beam_1"}
    assert points.loc["floor_1", "load_basis"] == "area load (kN/m²)"
    assert points.loc["floor_1", "_load"] == 5.0
    assert points.loc["beam_1", "load_basis"] == "line load / capacity (kN/m)"
    assert points.loc["beam_1", "_load"] == pytest.approx(14.59390294)
