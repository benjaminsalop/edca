"""Simplified composite-floor vibration serviceability check.

Warneford's composite-steel-frame typologies show two large, systematically
under-predicted rows across every span (secondary-beam steel and composite
slab concrete): the selected secondary beam and deck both pass every
strength/static-deflection check this codebase implements, with real
margins, yet the reference building is markedly heavier on exactly these
two components. Composite floors at these spans/spacings (secondary beams
carrying a lightly-loaded open-plan floor, decks running close to their own
rated span) are a textbook case where vibration serviceability, not
strength or static deflection, governs member selection -- and this
codebase has no vibration check anywhere (grep-confirmed).

Method (SCI P354, "Design of Floors for Vibration: A New Approach", Section
5 simplified/low-risk screening check; deflection-to-frequency relation per
Wyatt, T.A. (1989), "Design Guide on the Vibration of Floors", SCI/CIRIA --
both widely cited, established methods, not project-specific):

  1. Dynamic (vibration-serviceability) load case: full unfactored dead
     load (including floor self-weight) plus a reduced participation of
     imposed load, w_dyn = g_k + psi*q_k. psi = 0.10 is the standard
     assumed participation for office-type imposed load in this simplified
     method (SCI P354 Section 5; BS 6472 quasi-permanent combination for
     walking-induced floor vibration, not a project-specific tuning value).
  2. Static deflection of the secondary beam under w_dyn (simply-supported
     UDL, actual beam second moment of area, actual span/spacing/self
     weight).
  3. Static deflection of the slab/deck panel spanning between beam lines
     under the same w_dyn, treated as a 1m-wide simply-supported strip.
     The deck's own average (solid-equivalent) concrete depth -- the same
     effective thickness already used throughout this codebase for
     concrete mass -- is used for the strip's second moment of area; this
     is a simplification for a ribbed/profiled deck (not a full transformed
     ribbed-section calculation) but is the deck's own real, per-project
     stiffness input, not a fixed assumption.
  4. Combined floor deflection delta_total = delta_beam + delta_slab
     (SCI P354's own combination rule for a beam-and-slab flexible system:
     equivalent to combining the two mode frequencies via
     1/f^2 = 1/f_beam^2 + 1/f_slab^2, algebraically identical to summing
     deflections given f = 18/sqrt(delta)).
  5. Natural frequency f_n = 18 / sqrt(delta_total_mm) [Wyatt].
  6. Pass/fail screen: f_n >= min_frequency_hz. SCI P354's simplified
     method uses this natural-frequency screen to decide whether a full
     dynamic response-factor calculation is even needed; 4.0 Hz is the
     commonly cited threshold for normal (low-risk, walking-excited)
     office-type floors in that simplified check -- not derived from any
     case-study reference quantity.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict

logger = logging.getLogger(__name__)

E_STEEL_MPA_DEFAULT = 210_000.0        # steel_beam.py's own convention
E_CONCRETE_MPA_DEFAULT = 32_000.0      # EC2 Table 3.1 secant modulus, representative for ~C30/37 topping
LIVE_LOAD_PARTICIPATION_DEFAULT = 0.10  # SCI P354 / BS 6472 vibration-case imposed-load participation
MIN_FREQUENCY_HZ_DEFAULT = 4.0          # SCI P354 simplified low-risk screening threshold
_WYATT_CONSTANT = 18.0                  # f_n[Hz] = 18 / sqrt(delta[mm]), Wyatt (1989)


@dataclass
class FloorVibrationResult:
    status: str = "OK"
    error: str = ""

    w_dynamic_kpa: float = 0.0
    delta_beam_mm: float = 0.0
    delta_slab_mm: float = 0.0
    delta_total_mm: float = 0.0
    natural_frequency_hz: float = 0.0
    vibration_pass: bool = True

    raw: Dict[str, Any] = field(default_factory=dict)


def check_floor_vibration(
    *,
    beam_span_m: float,
    beam_spacing_m: float,
    beam_Ix_mm4: float,
    beam_self_weight_kN_per_m: float,
    slab_span_m: float,
    slab_thickness_eff_m: float,
    g_k_kpa: float,
    q_k_kpa: float,
    E_steel_MPa: float = E_STEEL_MPA_DEFAULT,
    E_concrete_MPa: float = E_CONCRETE_MPA_DEFAULT,
    live_load_participation: float = LIVE_LOAD_PARTICIPATION_DEFAULT,
    min_frequency_hz: float = MIN_FREQUENCY_HZ_DEFAULT,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Simplified SCI P354 natural-frequency screening check for a composite
    (or any beam-supported) floor bay.

    Parameters
    ----------
    beam_span_m, beam_spacing_m, beam_Ix_mm4, beam_self_weight_kN_per_m :
        The actual secondary (or primary) beam's own real span, tributary
        width, second moment of area, and self weight.
    slab_span_m, slab_thickness_eff_m :
        The slab/deck panel's actual span between beam lines and its real
        average (solid-equivalent) concrete depth.
    g_k_kpa, q_k_kpa : the project's actual unfactored dead (including
        floor self-weight) and imposed area loads.

    Returns dict with delta_beam_mm, delta_slab_mm, delta_total_mm,
    natural_frequency_hz, vibration_pass, and diagnostic fields.
    """
    res = FloorVibrationResult()
    try:
        if beam_span_m <= 0 or beam_spacing_m <= 0 or beam_Ix_mm4 <= 0:
            raise ValueError(f"Invalid beam geometry: span={beam_span_m}, spacing={beam_spacing_m}, Ix={beam_Ix_mm4}")
        if slab_span_m <= 0 or slab_thickness_eff_m <= 0:
            raise ValueError(f"Invalid slab geometry: span={slab_span_m}, thickness={slab_thickness_eff_m}")
        if g_k_kpa < 0 or q_k_kpa < 0:
            raise ValueError(f"Invalid loads: g_k={g_k_kpa}, q_k={q_k_kpa}")

        w_dyn_kpa = g_k_kpa + live_load_participation * q_k_kpa
        res.w_dynamic_kpa = w_dyn_kpa

        # ── Beam deflection under the dynamic load case ────────────────────
        w_beam_kN_per_m = w_dyn_kpa * beam_spacing_m + beam_self_weight_kN_per_m
        L_beam_mm = beam_span_m * 1000.0
        delta_beam = 5.0 * w_beam_kN_per_m * L_beam_mm ** 4 / (384.0 * E_steel_MPa * beam_Ix_mm4)
        res.delta_beam_mm = delta_beam

        # ── Slab/deck panel deflection (1m-wide strip) ──────────────────────
        h_eff_mm = slab_thickness_eff_m * 1000.0
        I_slab_mm4_per_m = 1000.0 * h_eff_mm ** 3 / 12.0
        w_slab_kN_per_m = w_dyn_kpa * 1.0
        L_slab_mm = slab_span_m * 1000.0
        delta_slab = 5.0 * w_slab_kN_per_m * L_slab_mm ** 4 / (384.0 * E_concrete_MPa * I_slab_mm4_per_m)
        res.delta_slab_mm = delta_slab

        delta_total = delta_beam + delta_slab
        res.delta_total_mm = delta_total

        f_n = _WYATT_CONSTANT / math.sqrt(delta_total) if delta_total > 0 else float("inf")
        res.natural_frequency_hz = f_n
        res.vibration_pass = f_n >= min_frequency_hz

        res.status = "OK"
    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        if log_messages:
            logger.error("[floor_vibration] check failed: %s", exc)

    return {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "w_dynamic_kpa": res.w_dynamic_kpa,
        "delta_beam_mm": res.delta_beam_mm,
        "delta_slab_mm": res.delta_slab_mm,
        "delta_total_mm": res.delta_total_mm,
        "natural_frequency_hz": res.natural_frequency_hz,
        "vibration_pass": res.vibration_pass,
    }
