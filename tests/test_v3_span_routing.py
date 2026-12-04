"""Regression checks for frozen rectangular-panel span routing."""
from __future__ import annotations

import pytest

from edca_code.scripts.code_checks.ec2_flatplate import check_ec2_flat_plate
from edca_code.scripts.run_edca import _flat_plate_punching_code_check_rows
import pandas as pd


@pytest.mark.parametrize("lx,ly", [(6.6, 6.6), (6.6, 7.5), (6.6, 9.0)])
def test_ec2_flat_plate_preserves_actual_panel_aspect_ratio(lx, ly):
    result = check_ec2_flat_plate(h_m=.25, l1_m=lx, l2_m=ly, c1_m=.4, c2_m=.4,
                                  g_k_kPa=7.0, q_k_kPa=3.0, log_messages=False)
    assert result["dir1"]["l1_m"] == pytest.approx(lx)
    assert result["dir1"]["l2_m"] == pytest.approx(ly)
    assert result["dir2"]["l1_m"] == pytest.approx(ly)
    assert result["dir2"]["l2_m"] == pytest.approx(lx)


def test_aci_punching_path_accepts_rectangular_panel_dimensions(monkeypatch):
    captured = {}
    def check(**kwargs):
        captured.update(kwargs)
        return {"success": True, "all_checks_pass": True, "punching_reinf": {"total_stud_steel_kg": 0},
                "rebar_volume_m3_per_m2": 0.001}
    import edca_code.scripts.code_checks.aci_flatplate as aci
    monkeypatch.setattr(aci, "check_aci_flat_plate_with_punching_reinforcement", check)
    rows = pd.DataFrame([{"system_variant": "aci_rc_flatplate_punch_9in_1", "slab_depth": 9.0}])
    _flat_plate_punching_code_check_rows(rows, span_m=6.6, sdl_kpa=3, ll_kpa=3,
                                         bay_span_x_m=6.6, bay_span_y_m=9.0)
    assert captured["l1_m"] == pytest.approx(6.6)
    assert captured["l2_m"] == pytest.approx(9.0)
