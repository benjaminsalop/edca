"""Checks for the EC2 beam-supported two-way slab screening family."""
from __future__ import annotations

from edca_code.scripts.code_checks.ec2_two_way_slab import check_ec2_two_way_slab


def test_square_200mm_panel_passes_warneford_6_6_demand():
    result = check_ec2_two_way_slab(h_m=0.20, lx_m=6.6, ly_m=6.6, g_k=1.0, q_k=5.0)
    assert result["success"]
    assert result["aspect_ratio"] == 1.0
    assert result["M_neg_x_kNm_m"] > result["M_pos_x_kNm_m"]
    assert result["rebar_volume_m3_per_m2"] > 0


def test_200mm_panel_fails_but_225mm_passes_at_9m():
    thin = check_ec2_two_way_slab(h_m=0.20, lx_m=6.6, ly_m=9.0, g_k=1.0, q_k=5.0)
    adequate = check_ec2_two_way_slab(h_m=0.225, lx_m=6.6, ly_m=9.0, g_k=1.0, q_k=5.0)
    assert not thin["success"]
    assert not thin["deflection_pass"]
    assert adequate["success"]


def test_two_way_load_share_favours_short_direction_in_rectangular_panel():
    result = check_ec2_two_way_slab(h_m=0.225, lx_m=6.6, ly_m=9.0, g_k=1.0, q_k=5.0)
    assert result["M_neg_x_kNm_m"] > result["M_neg_y_kNm_m"]
    assert result["shear_pass"]
    assert result["flexure_pass"]
