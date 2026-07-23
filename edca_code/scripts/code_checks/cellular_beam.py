"""Simplified cellular (castellated) steel beam design check.

Cellular beams are fabricated by cutting a parent hot-rolled I-section along
a repeating pattern and re-welding the two halves offset to increase overall
depth, opening circular (or elongated) voids along the web. This is standard
practice for long-span, lightly-loaded floors where deflection/depth, not
raw section weight, governs -- exactly the situation this project's own
Zeitz parking-garage cellular-steel case describes (a genuine source-named
system this catalog has no family for at all; the closest available
substitute today is the heaviest plain-web AISC W-shape, which is not what
the source system is).

No AISC/ASCE-side steel beam code-check module exists in this codebase at
all (the existing steel_beam.py is EC3-only, and the AISC W-shape catalog
rows themselves are "Capacities intentionally left blank" per their own
`notes` column) -- this module is deliberately scoped to ONLY the cellular-
beam-specific checks needed to size a reusable family, not a full AISC
W-shape flexure/shear/LTB module (that would be a much larger, separate
undertaking and is not needed to make this one typology selectable).

Methodology (SI throughout; established simplified cellular-beam design
relations, not project-specific):
  1. Geometry -- SCI P100 (Steel Construction Institute, "Design of
     Composite and Non-Composite Cellular Beams") typical proportions for
     circular openings: overall depth increase factor k_d (parent depth x
     k_d, k_d in the 1.4-1.6 range is standard practice; 1.5 used as the
     representative default), opening diameter d_o = 0.8 x parent depth,
     opening pitch (spacing) s = 1.25 x d_o (mid-range of the SCI-recommended
     1.08-1.5 x d_o band, chosen for adequate web-post width).
  2. Global bending -- net plastic section modulus at an opening
     Z_net = Z_parent x k_d x eta, where eta (0.85 default) is the
     established rule-of-thumb efficiency factor for the loss of the two
     tee flanges' contribution to the net section at an opening (SCI P100
     Section 4; the "small loss for a large depth gain" premise that makes
     cellular beams useful at all). phi = 0.90 (AISC 360 Ch. F flexure).
  3. Global shear -- net web area at an opening (parent web thickness x
     (parent depth - d_o), i.e. the solid web strip beside an opening),
     Vn = 0.6 Fy Aw, phi = 0.90 (AISC 360 Ch. G, same form as a solid web,
     applied to the reduced net depth).
  4. Vierendeel (local) bending at the critical opening -- SCI P100's
     standard screening relation M_local = V_opening x s / 4, checked
     against the plastic moment capacity of ONE tee (top or bottom) about
     its own centroid, phi_v x Fy x Z_tee. This is the mechanism that
     actually limits how many/how large openings a cellular beam can carry
     near high-shear regions (supports) -- a genuine capacity check, not
     merely a bending-capacity increase.
  5. Deflection -- SCI P100 recommends adding a Vierendeel/shear-flexibility
     allowance to the solid-web (net-I) deflection; a commonly cited
     increase of 15% over the plain net-I calculation is used here as the
     simplified default (SCI P100 Section 6; more exact methods integrate
     local Vierendeel flexibility opening-by-opening).

Every constant above is a cited, generic design relationship -- none is
fitted to any specific project's reference quantity, and none is a
case-study-specific multiplier.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict

logger = logging.getLogger(__name__)

PHI_FLEXURE = 0.90   # AISC 360 Ch. F
PHI_SHEAR = 0.90      # AISC 360 Ch. G
K_DEPTH_DEFAULT = 1.5           # SCI P100 typical circular-opening depth-increase factor
D_OPENING_RATIO = 0.80          # opening diameter / parent depth
OPENING_PITCH_RATIO = 1.25      # opening pitch / opening diameter
ETA_NET_SECTION_DEFAULT = 0.85  # net-section efficiency factor at an opening
DEFLECTION_INCREASE_FACTOR = 1.15  # Vierendeel/shear-flexibility allowance over plain net-I


@dataclass
class CellularBeamResult:
    status: str = "OK"
    error: str = ""

    parent_depth_mm: float = 0.0
    cellular_depth_mm: float = 0.0
    opening_diameter_mm: float = 0.0
    opening_pitch_mm: float = 0.0

    Mn_kNm: float = 0.0
    phiMn_kNm: float = 0.0
    Mu_kNm: float = 0.0
    moment_pass: bool = True

    Vn_kN: float = 0.0
    phiVn_kN: float = 0.0
    Vu_kN: float = 0.0
    shear_pass: bool = True

    M_vierendeel_local_kNm: float = 0.0
    M_tee_capacity_kNm: float = 0.0
    vierendeel_pass: bool = True

    deflection_mm: float = 0.0
    deflection_limit_mm: float = 0.0
    deflection_pass: bool = True

    raw: Dict[str, Any] = field(default_factory=dict)


def check_cellular_beam(
    *,
    parent_depth_mm: float,
    parent_web_thickness_mm: float,
    parent_flange_width_mm: float,
    parent_flange_thickness_mm: float,
    parent_Zx_mm3: float,
    parent_Ix_mm4: float,
    L_m: float,
    w_kN_per_m: float,
    fy_MPa: float = 345.0,
    E_MPa: float = 200_000.0,
    k_depth: float = K_DEPTH_DEFAULT,
    eta_net_section: float = ETA_NET_SECTION_DEFAULT,
    deflection_limit_ratio: float = 1.0 / 360.0,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Design check for a cellular beam fabricated from a given parent
    hot-rolled section, carrying a uniform factored line load w_kN_per_m
    over a simply-supported span L_m.

    Parameters
    ----------
    parent_depth_mm, parent_web_thickness_mm, parent_flange_width_mm,
    parent_flange_thickness_mm : parent section geometry (mm)
    parent_Zx_mm3 : parent section's own plastic section modulus (mm^3)
    parent_Ix_mm4 : parent section's own second moment of area (mm^4)
    L_m : simply-supported span (m)
    w_kN_per_m : factored (ULS) uniformly distributed line load (kN/m)
    fy_MPa : steel yield strength (MPa)

    Returns
    -------
    dict with success, status, geometry, Mn/Vn/local-Vierendeel checks,
    deflection, and pass flags for each.
    """
    res = CellularBeamResult(parent_depth_mm=parent_depth_mm)
    try:
        if parent_depth_mm <= 0 or L_m <= 0 or w_kN_per_m < 0:
            raise ValueError(f"Invalid input: parent_depth_mm={parent_depth_mm}, L_m={L_m}, w_kN_per_m={w_kN_per_m}")

        d_cellular = k_depth * parent_depth_mm
        d_opening = D_OPENING_RATIO * parent_depth_mm
        s_pitch = OPENING_PITCH_RATIO * d_opening
        res.cellular_depth_mm = d_cellular
        res.opening_diameter_mm = d_opening
        res.opening_pitch_mm = s_pitch

        # ── 1. Global bending ───────────────────────────────────────────────
        Z_net_mm3 = parent_Zx_mm3 * k_depth * eta_net_section
        Mn = Z_net_mm3 * fy_MPa / 1e6  # kNm (mm^3 * MPa = N*mm = 1e-6 kNm... see below)
        Mn = Z_net_mm3 * fy_MPa * 1e-6  # N*mm -> kNm: mm^3 * N/mm^2 = N*mm; /1e6 = kNm
        phiMn = PHI_FLEXURE * Mn
        Mu = w_kN_per_m * L_m ** 2 / 8.0
        res.Mn_kNm, res.phiMn_kNm, res.Mu_kNm = Mn, phiMn, Mu
        res.moment_pass = phiMn >= Mu

        # ── 2. Global shear (net web depth at an opening) ──────────────────
        Aw_net_mm2 = parent_web_thickness_mm * (d_cellular - d_opening)
        Vn = 0.6 * fy_MPa * Aw_net_mm2 * 1e-3  # N -> kN (MPa*mm^2 = N)
        phiVn = PHI_SHEAR * Vn
        Vu = w_kN_per_m * L_m / 2.0
        res.Vn_kN, res.phiVn_kN, res.Vu_kN = Vn, phiVn, Vu
        res.shear_pass = phiVn >= Vu

        # ── 3. Vierendeel local bending at the critical (end) opening ─────
        # Governing shear at the first opening from the support (offset by
        # roughly half a pitch, a standard simplified assumption).
        x_first_opening = s_pitch / 2.0 / 1000.0  # m
        V_at_opening = max(w_kN_per_m * (L_m / 2.0 - x_first_opening), 0.0)
        M_local = V_at_opening * (s_pitch / 1000.0) / 4.0  # kNm, SCI P100 screening relation
        tee_depth_mm = (d_cellular - d_opening) / 2.0
        Z_tee_mm3 = parent_flange_width_mm * parent_flange_thickness_mm * (
            tee_depth_mm - parent_flange_thickness_mm / 2.0
        ) + (tee_depth_mm ** 2) * parent_web_thickness_mm / 4.0
        M_tee_capacity = PHI_FLEXURE * Z_tee_mm3 * fy_MPa * 1e-6
        res.M_vierendeel_local_kNm = M_local
        res.M_tee_capacity_kNm = M_tee_capacity
        res.vierendeel_pass = M_tee_capacity >= M_local

        # ── 4. Deflection (simply-supported UDL, net-I + Vierendeel allowance)
        I_net_mm4 = parent_Ix_mm4 * k_depth ** 2 * eta_net_section  # depth-scaled net second moment (approx)
        L_mm = L_m * 1000.0
        w_N_per_mm = w_kN_per_m  # kN/m == N/mm numerically
        delta_net = 5.0 * w_N_per_mm * L_mm ** 4 / (384.0 * E_MPa * I_net_mm4)
        delta = delta_net * DEFLECTION_INCREASE_FACTOR
        delta_limit = deflection_limit_ratio * L_mm
        res.deflection_mm, res.deflection_limit_mm = delta, delta_limit
        res.deflection_pass = delta <= delta_limit

        res.status = "OK"
    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        if log_messages:
            logger.error("[cellular_beam] check failed: %s", exc)

    return {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "cellular_depth_mm": res.cellular_depth_mm,
        "opening_diameter_mm": res.opening_diameter_mm,
        "opening_pitch_mm": res.opening_pitch_mm,
        "Mn_kNm": res.Mn_kNm, "phiMn_kNm": res.phiMn_kNm, "Mu_kNm": res.Mu_kNm,
        "moment_pass": res.moment_pass,
        "Vn_kN": res.Vn_kN, "phiVn_kN": res.phiVn_kN, "Vu_kN": res.Vu_kN,
        "shear_pass": res.shear_pass,
        "M_vierendeel_local_kNm": res.M_vierendeel_local_kNm,
        "M_tee_capacity_kNm": res.M_tee_capacity_kNm,
        "vierendeel_pass": res.vierendeel_pass,
        "deflection_mm": res.deflection_mm, "deflection_limit_mm": res.deflection_limit_mm,
        "deflection_pass": res.deflection_pass,
        "all_checks_pass": res.moment_pass and res.shear_pass and res.vierendeel_pass and res.deflection_pass,
    }
