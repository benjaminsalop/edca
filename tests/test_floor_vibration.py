"""Tests for the simplified composite-floor vibration serviceability check
(edca_code.scripts.code_checks.floor_vibration).

Context: Warneford's steel-secondary-beam and composite-slab rows are
massively under-predicted (-63% to -78% / ~-39%) across every span, while
the selected sections pass every strength/static-deflection check this
codebase implements with real margin. This module adds the one check that
was entirely absent (grep-confirmed) and is the textbook explanation for
exactly this pattern in composite office floors: vibration serviceability.
"""
from __future__ import annotations

import math

from edca_code.scripts.code_checks.floor_vibration import check_floor_vibration


def test_stiff_short_span_floor_passes():
    """A short, stiff beam+slab combination should clear the natural
    frequency screen comfortably."""
    r = check_floor_vibration(
        beam_span_m=4.0, beam_spacing_m=2.0, beam_Ix_mm4=2.0e8,
        beam_self_weight_kN_per_m=0.5, slab_span_m=2.0, slab_thickness_eff_m=0.15,
        g_k_kpa=3.0, q_k_kpa=5.0,
    )
    assert r["success"]
    assert r["natural_frequency_hz"] > 4.0
    assert r["vibration_pass"]


def test_long_flexible_span_fails():
    """A long span with a shallow, low-stiffness beam should fail the
    natural frequency screen."""
    r = check_floor_vibration(
        beam_span_m=15.0, beam_spacing_m=4.0, beam_Ix_mm4=2.0e7,
        beam_self_weight_kN_per_m=0.3, slab_span_m=4.0, slab_thickness_eff_m=0.08,
        g_k_kpa=3.0, q_k_kpa=5.0,
    )
    assert r["success"]
    assert r["natural_frequency_hz"] < 4.0
    assert not r["vibration_pass"]


def test_frequency_relation_matches_wyatt_formula():
    """f_n = 18/sqrt(delta_total) must hold exactly (Wyatt 1989)."""
    r = check_floor_vibration(
        beam_span_m=6.6, beam_spacing_m=2.796, beam_Ix_mm4=2.135e8,
        beam_self_weight_kN_per_m=0.513, slab_span_m=2.796, slab_thickness_eff_m=0.096167,
        g_k_kpa=3.3, q_k_kpa=5.0,
    )
    assert r["success"]
    expected_fn = 18.0 / math.sqrt(r["delta_total_mm"])
    assert r["natural_frequency_hz"] == expected_fn
    assert r["delta_total_mm"] == r["delta_beam_mm"] + r["delta_slab_mm"]


def test_rejects_non_physical_geometry():
    r = check_floor_vibration(
        beam_span_m=0.0, beam_spacing_m=2.0, beam_Ix_mm4=2.0e8,
        beam_self_weight_kN_per_m=0.5, slab_span_m=2.0, slab_thickness_eff_m=0.15,
        g_k_kpa=3.0, q_k_kpa=5.0,
    )
    assert not r["success"]
    assert r["error"]


def test_higher_participation_load_increases_deflection_and_lowers_frequency():
    """Sanity: a heavier dynamic load case must reduce the predicted
    natural frequency, not increase it."""
    base = check_floor_vibration(
        beam_span_m=8.0, beam_spacing_m=3.0, beam_Ix_mm4=1.0e8,
        beam_self_weight_kN_per_m=0.5, slab_span_m=3.0, slab_thickness_eff_m=0.1,
        g_k_kpa=3.0, q_k_kpa=5.0, live_load_participation=0.10,
    )
    heavier = check_floor_vibration(
        beam_span_m=8.0, beam_spacing_m=3.0, beam_Ix_mm4=1.0e8,
        beam_self_weight_kN_per_m=0.5, slab_span_m=3.0, slab_thickness_eff_m=0.1,
        g_k_kpa=3.0, q_k_kpa=5.0, live_load_participation=0.50,
    )
    assert heavier["delta_total_mm"] > base["delta_total_mm"]
    assert heavier["natural_frequency_hz"] < base["natural_frequency_hz"]
