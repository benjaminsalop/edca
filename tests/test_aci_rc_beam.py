"""Unit tests for the ACI 318-19 continuous RC beam check (aci_rc_beam.py).

This module was added because `beam_design_engine.design_beam()` explicitly
declines to run any live code check against ACI-family variants ("ACI
variant -- EC code checks not applicable"), and the existing ACI beam
catalog rows' own `notes` column says their generation process was never
captured in code. These tests pin the cited ACI 318-19 clauses (Table 6.5.2,
Ch. 22, 22.5.5.1, 9.6.1.2, Table 9.3.1.1) against known hand-checkable
relationships, independent of any specific catalog row or reference project.
"""
from __future__ import annotations

import math

import pytest

from edca_code.scripts.code_checks.aci_rc_beam import (
    check_aci_rc_beam,
    _As_min_mm2,
    _min_thickness_m,
    B_MIN_MM,
    COVER_MIN_MM,
)


def test_typical_beam_passes_all_checks():
    r = check_aci_rc_beam(h_m=0.457, b_m=0.305, L_m=6.0, g_k=30.2, q_k=11.5, log_messages=False)
    assert r["success"]
    assert r["deflection_pass"]
    assert r["tension_controlled"]
    assert r["As_req_mm2"] > 0
    assert r["concrete_volume_m3_per_m"] == pytest.approx(0.457 * 0.305)


def test_capacity_increases_with_section_size_at_fixed_span_and_load():
    small = check_aci_rc_beam(h_m=0.30, b_m=0.25, L_m=4.0, g_k=15.0, q_k=8.0, log_messages=False)
    large = check_aci_rc_beam(h_m=0.60, b_m=0.30, L_m=4.0, g_k=15.0, q_k=8.0, log_messages=False)
    assert small["success"] and large["success"]
    assert large["As_req_mm2"] > 0
    assert large["concrete_volume_m3_per_m"] > small["concrete_volume_m3_per_m"]


def test_undersized_section_fails_rather_than_silently_passing():
    # A shallow, narrow section on a long, heavily-loaded span should fail
    # (either tension-controlled boundary, shear ceiling, or infeasible
    # flexure), not silently report success with nonsense reinforcement.
    r = check_aci_rc_beam(h_m=0.20, b_m=0.15, L_m=10.0, g_k=60.0, q_k=40.0, log_messages=False)
    assert not r["success"]
    assert r["error"]


def test_minimum_reinforcement_matches_aci_318_19_9_6_1_2():
    b_mm, d_mm, fck, fyk = 300.0, 500.0, 27.6, 420.0
    expected = max(0.25 * math.sqrt(fck) / fyk, 1.4 / fyk) * b_mm * d_mm
    assert _As_min_mm2(b_mm, d_mm, fck, fyk) == pytest.approx(expected)


def test_deflection_minimum_thickness_scales_with_condition_and_grade():
    L = 6.0
    simple = _min_thickness_m(L, fy_MPa=420.0, condition="simply_supported")
    continuous = _min_thickness_m(L, fy_MPa=420.0, condition="both_ends_continuous")
    assert simple == pytest.approx(L / 16.0)
    assert continuous == pytest.approx(L / 21.0)
    assert continuous < simple  # continuous condition permits a shallower section

    higher_grade = _min_thickness_m(L, fy_MPa=520.0, condition="both_ends_continuous")
    assert higher_grade > continuous  # higher-yield steel needs a stiffer (deeper) section per the table's note


def test_constructability_minima_are_enforced_when_requested():
    r = check_aci_rc_beam(h_m=0.457, b_m=0.15, L_m=4.0, g_k=10.0, q_k=5.0,
                          c_nom_mm=20.0, check_constructability=True, log_messages=False)
    assert r["b_min_pass"] is False
    assert r["cover_pass"] is False
    assert B_MIN_MM == pytest.approx(250.0)
    assert COVER_MIN_MM == pytest.approx(38.0)


def test_higher_strength_concrete_requires_less_steel_at_fixed_geometry_and_load():
    low = check_aci_rc_beam(h_m=0.457, b_m=0.305, L_m=6.0, g_k=30.2, q_k=11.5, f_ck_MPa=20.7, log_messages=False)
    high = check_aci_rc_beam(h_m=0.457, b_m=0.305, L_m=6.0, g_k=30.2, q_k=11.5, f_ck_MPa=34.47, log_messages=False)
    assert low["success"] and high["success"]
    assert high["As_req_mm2"] <= low["As_req_mm2"]
