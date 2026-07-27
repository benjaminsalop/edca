"""Tests for the 2026-07-27 direction-2 independence fix in
`ec2_flatplate.check_ec2_flat_plate` -- the EC2 metric counterpart to the
identical `aci_flatplate.py` fix (see test_aci_flatplate_direction2_independence.py).
Found during the cross-case (MKA/UCSB/Warneford) reinforcement calibration
study: `ec2_flatplate.py` had the same `2.0 * rebar_volume_one_dir`
shortcut `aci_flatplate.py` had before its own fix.
"""
from __future__ import annotations

import inspect
import math

from edca_code.scripts.code_checks.ec2_flatplate import check_ec2_flat_plate

WARNEFORD_KWARGS = dict(h_m=0.275, l1_m=6.6, l2_m=7.5, g_k_kPa=1.0, q_k_kPa=5.0, log_messages=False)


def test_square_symmetric_panel_directions_equal():
    res = check_ec2_flat_plate(h_m=0.275, l1_m=6.6, l2_m=6.6, g_k_kPa=1.0, q_k_kPa=5.0, log_messages=False)
    assert res["success"]
    assert math.isclose(res["dir1"]["Mo_kNm"], res["dir2"]["Mo_kNm"], rel_tol=1e-9)
    assert math.isclose(
        res["dir1"]["As_total_mm2_per_m"], res["dir2"]["As_total_mm2_per_m"], rel_tol=1e-9,
    )


def test_rectangular_panel_directions_independently_unequal():
    res = check_ec2_flat_plate(**WARNEFORD_KWARGS)
    assert res["success"]
    assert res["dir1"]["Mo_kNm"] != res["dir2"]["Mo_kNm"]
    assert res["dir1"]["As_total_mm2_per_m"] != res["dir2"]["As_total_mm2_per_m"]
    assert res["dir1"]["l1_m"] == 6.6 and res["dir1"]["l2_m"] == 7.5
    assert res["dir2"]["l1_m"] == 7.5 and res["dir2"]["l2_m"] == 6.6


def test_total_equals_dir1_plus_dir2_exactly():
    res = check_ec2_flat_plate(**WARNEFORD_KWARGS)
    expected = res["dir1"]["As_total_mm2_per_m"] + res["dir2"]["As_total_mm2_per_m"]
    assert math.isclose(res["total_rebar_area_mm2_per_m"], expected, rel_tol=1e-12)
    assert math.isclose(res["rebar_volume_m3_per_m2"], expected * 1e-6, rel_tol=1e-12)


def test_no_old_doubling_shortcut_remains_in_source():
    import edca_code.scripts.code_checks.ec2_flatplate as mod
    source = inspect.getsource(mod.check_ec2_flat_plate)
    assert "2.0 * rebar_volume_one_dir" not in source


def test_rectangular_panel_differs_from_old_doubling_approximation():
    res = check_ec2_flat_plate(**WARNEFORD_KWARGS)
    old_doubled = 2.0 * res["dir1"]["As_total_mm2_per_m"]
    assert not math.isclose(res["total_rebar_area_mm2_per_m"], old_doubled, rel_tol=0.01)
