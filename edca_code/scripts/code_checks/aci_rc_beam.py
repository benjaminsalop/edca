"""
ACI 318-19 continuous rectangular RC beam design check.

The existing ACI-labelled beam catalog rows (`aci_primary_beam_14x30`,
`aci_secondary_beam_12x24`, etc. in `beam_systems.csv`) carry a
`moment_capacity`/`shear_capacity`/`concrete_volume`/`rebar_volume` set whose
generation process was never captured in code (their own `notes` column says
only "Approximate ACI-style continuous-member coefficients used for
preliminary catalog generation"). `beam_design_engine.design_beam()` also
explicitly declines to run any live code check against ACI variants
("ACI variant -- EC code checks not applicable"), so those quantities have
never actually been verified against ACI 318 by this codebase.

This module reimplements the check directly from cited ACI 318-19 provisions,
mirroring `aci_flatplate.py`'s approach for the two-way slab side, so new
short-span beam catalog rows (and the capacity columns used by
`variant_selector._ok_beam_capacity`) are for the first time backed by a
real, reproducible ACI calculation rather than an uncaptured approximation.

Methodology (ACI 318-19, SI/ACI 318M clause numbers):
  1. ULS load combination -- 5.3.1a: wu = 1.2*g_k + 1.6*q_k.
  2. Moments/shear -- Table 6.5.2 approximate coefficients for continuous
     beams (>=2 spans, uniform load, adjacent spans within 20%, live load
     <= 3x dead load): governing positive moment wu*ln^2/11 (end span), governing
     negative moment wu*ln^2/10 (exterior face of first interior support, >2
     spans case), governing shear 1.15*wu*ln/2 (face of first interior
     support). One catalog row is reused at any panel position, so the
     governing (larger) of the tabulated cases is kept, matching
     aci_flatplate.py's "one row valid anywhere in the plate" convention.
  3. Flexural design -- Ch. 22 rectangular stress block, phi=0.90
     (tension-controlled, checked against the c/dt<=0.375 boundary rather
     than assumed).
  4. Minimum flexural reinforcement -- 9.6.1.2: As,min = max(0.25*sqrt(f'c)/fy,
     1.4/fy) * bw * d (ACI 318M form of the customary 3*sqrt(f'c)/fy, 200/fy).
  5. Shear -- 22.5.5.1: Vc = 0.17*lambda*sqrt(f'c)*bw*d, phi=0.75.
     Stirrups per 22.5.10.5 when Vu > phi*Vc/2; minimum shear reinforcement
     per 9.6.3.4 (ACI 318M form 0.062*sqrt(f'c)*bw/fyt, 0.35*bw/fyt); the
     22.5.1.2 Vs,max=0.66*sqrt(f'c)*bw*d ceiling is enforced as a hard
     section-inadequate failure.
  6. Deflection/serviceability -- Table 9.3.1.1 minimum thickness (no
     deflection calc required if met): both-ends-continuous L/21 baseline
     (fy=420 MPa), scaled by (0.4+fy/700) per the table's own note for other
     grades. Both-ends-continuous is the most conservative of the
     span-condition rows and is used as the default so one catalog row stays
     valid at an interior bay position (matching the "governing across
     positions" convention used throughout this module and aci_flatplate.py).
  7. Constructability minima -- practical minimum width (250 mm / ~10 in, the
     width needed to place two layers of bars with standard cover and
     vibrate concrete) and ACI 318-19 20.6.1.3.1 minimum cover for beams not
     exposed to weather or in contact with ground (38 mm / 1.5 in).

No parameter here was fitted or tuned against any reference/validation
observation; every default is either a cited ACI 318-19 provision or a
generic constructability minimum.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict

logger = logging.getLogger(__name__)

PHI_FLEXURE = 0.90              # ACI 318-19 Table 21.2.2, tension-controlled
PHI_SHEAR = 0.75                 # ACI 318-19 Table 21.2.1
FY_BASELINE_MPA = 420.0          # Grade 60 (60,000 psi), Table 9.3.1.1 baseline
BETA1_DEFAULT = 0.85             # f'c <= 28 MPa (4,000 psi); ACI 318-19 22.2.2.4.3
EPS_CU = 0.003                   # ACI 318-19 22.2.2.1 ultimate concrete strain
EPS_TENSION_CONTROLLED = 0.005   # ACI 318-19 21.2.2 tension-controlled strain limit

B_MIN_MM = 250.0                 # practical constructability minimum beam width
COVER_MIN_MM = 38.0              # ACI 318-19 20.6.1.3.1, not exposed to weather/ground


@dataclass
class ACIRCBeamResult:
    status: str = "OK"
    error: str = ""

    h_m: float = 0.0
    b_m: float = 0.0
    L_m: float = 0.0
    d_m: float = 0.0

    g_k: float = 0.0
    q_k: float = 0.0
    wu_kN_per_m: float = 0.0

    M_pos_kNm: float = 0.0
    M_neg_kNm: float = 0.0
    M_u_kNm: float = 0.0

    As_req_mm2: float = 0.0
    As_min_mm2: float = 0.0
    c_over_dt: float = 0.0
    tension_controlled: bool = True

    V_u_kN: float = 0.0
    V_u_at_d_kN: float = 0.0
    Vc_kN: float = 0.0
    phiVc_kN: float = 0.0
    Vs_max_kN: float = 0.0
    Av_s_req_mm2_per_mm: float = 0.0
    Av_s_min_mm2_per_mm: float = 0.0
    Av_s_prov_mm2_per_mm: float = 0.0
    stirrups_required: bool = False

    h_min_deflection_m: float = 0.0
    deflection_pass: bool = True

    b_min_pass: bool = True
    cover_pass: bool = True

    concrete_volume_m3_per_m: float = 0.0
    rebar_volume_m3_per_m: float = 0.0        # longitudinal (As_req)
    link_volume_m3_per_m: float = 0.0         # stirrups

    raw: Dict[str, Any] = field(default_factory=dict)


def _effective_depth_m(h_m: float, c_nom_mm: float, phi_link_mm: float, phi_main_mm: float) -> float:
    return h_m - (c_nom_mm + phi_link_mm + phi_main_mm / 2.0) / 1000.0


def _As_min_mm2(b_mm: float, d_mm: float, f_ck_MPa: float, f_yk_MPa: float) -> float:
    """ACI 318-19 9.6.1.2 (ACI 318M metric form)."""
    rho_min = max(0.25 * math.sqrt(f_ck_MPa) / f_yk_MPa, 1.4 / f_yk_MPa)
    return rho_min * b_mm * d_mm


def _flexure_As_mm2(Mu_kNm: float, b_mm: float, d_mm: float, f_ck_MPa: float, f_yk_MPa: float) -> float:
    """ACI 318 Ch. 22 rectangular stress block, phi=0.90 tension-controlled."""
    if Mu_kNm <= 0 or d_mm <= 0:
        return 0.0
    Mu_Nmm = Mu_kNm * 1e6
    Rn = Mu_Nmm / (PHI_FLEXURE * b_mm * d_mm ** 2)
    disc = 1.0 - 2.0 * Rn / (0.85 * f_ck_MPa)
    if disc < 0:
        raise ValueError(f"Unfeasible geometry/materials: sqrt arg negative (Rn={Rn:.4g}). Section inadequate.")
    rho = (0.85 * f_ck_MPa / f_yk_MPa) * (1.0 - math.sqrt(disc))
    return rho * b_mm * d_mm


def _min_thickness_m(L_m: float, *, fy_MPa: float, condition: str = "both_ends_continuous") -> float:
    """ACI 318-19 Table 9.3.1.1 minimum thickness, non-prestressed beams."""
    coeff = {
        "simply_supported": 16.0,
        "one_end_continuous": 18.5,
        "both_ends_continuous": 21.0,
        "cantilever": 8.0,
    }[condition]
    h = L_m / coeff
    if fy_MPa and abs(fy_MPa - FY_BASELINE_MPA) > 1e-6:
        h *= (0.4 + fy_MPa / 700.0)
    return h


def check_aci_rc_beam(
    *,
    h_m: float = 0.457,
    b_m: float = 0.305,
    L_m: float = 6.0,
    support_width_m: float = 0.30,
    g_k: float = 30.2,          # kN/m (line load -- already includes beam self weight)
    q_k: float = 11.5,          # kN/m
    f_ck_MPa: float = 27.6,     # 4,000 psi
    f_yk_MPa: float = 420.0,    # 60,000 psi
    c_nom_mm: float = COVER_MIN_MM,
    phi_main_mm: float = 25.0,
    phi_link_mm: float = 10.0,
    deflection_condition: str = "both_ends_continuous",
    check_constructability: bool = True,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """
    Design check for an ACI 318-19 continuous RC beam using Table 6.5.2
    approximate moment/shear coefficients.

    Parameters
    ----------
    h_m, b_m : overall depth / width (m)
    L_m : clear span (m)
    g_k, q_k : characteristic permanent / variable line load (kN/m)
    f_ck_MPa, f_yk_MPa : concrete cylinder strength / rebar yield strength
    c_nom_mm, phi_main_mm, phi_link_mm : cover / bar diameters (mm)
    deflection_condition : one of "simply_supported", "one_end_continuous",
        "both_ends_continuous" (default, most conservative interior case),
        "cantilever" -- selects the Table 9.3.1.1 span-condition row.

    Returns
    -------
    dict with keys: success, status, As_req_mm2, Av_s_prov_mm2_per_mm,
    concrete_volume_m3_per_m, rebar_volume_m3_per_m, link_volume_m3_per_m,
    deflection_pass, ...full ACIRCBeamResult fields.
    """
    res = ACIRCBeamResult(h_m=h_m, b_m=b_m, L_m=L_m, g_k=g_k, q_k=q_k)

    try:
        d_m = _effective_depth_m(h_m, c_nom_mm, phi_link_mm, phi_main_mm)
        res.d_m = d_m
        if d_m <= 0:
            raise ValueError(f"Effective depth d={d_m*1000:.1f}mm <= 0; check cover/section.")

        # ── 1. ULS load, ACI 318-19 5.3.1a ──────────────────────────────────
        wu = 1.2 * g_k + 1.6 * q_k
        res.wu_kN_per_m = wu

        # ── 2. Table 6.5.2 approximate coefficients (governing across
        #    tabulated span positions, so one row is valid anywhere) ────────
        ln = max(L_m - support_width_m, 0.0)
        M_pos = wu * ln ** 2 / 11.0     # end span, discontinuous end unrestrained
        M_neg = wu * ln ** 2 / 10.0     # exterior face of first interior support (>2 spans)
        V_u = 1.15 * wu * ln / 2.0      # face of first interior support (governing)
        res.M_pos_kNm = M_pos
        res.M_neg_kNm = M_neg
        res.V_u_kN = V_u
        M_u = max(M_pos, M_neg)
        res.M_u_kNm = M_u

        # ── 3. Flexural design, Ch. 22 ───────────────────────────────────────
        b_mm, d_mm = b_m * 1000.0, d_m * 1000.0
        As_req = _flexure_As_mm2(M_u, b_mm, d_mm, f_ck_MPa, f_yk_MPa)
        As_min = _As_min_mm2(b_mm, d_mm, f_ck_MPa, f_yk_MPa)
        As_design = max(As_req, As_min)
        res.As_req_mm2 = As_design
        res.As_min_mm2 = As_min

        # Tension-controlled check (phi=0.90 validity), ACI 318-19 21.2.2:
        # c = a/beta1, a = As*fy/(0.85*f'c*b); dt taken == d (single layer).
        a_mm = As_design * f_yk_MPa / (0.85 * f_ck_MPa * b_mm)
        c_mm = a_mm / BETA1_DEFAULT
        c_over_dt = c_mm / d_mm
        res.c_over_dt = c_over_dt
        res.tension_controlled = c_over_dt <= 0.375
        if not res.tension_controlled:
            raise ValueError(
                f"c/dt={c_over_dt:.3f} > 0.375 -- section is not tension-controlled at "
                f"phi=0.90; increase section or reduce steel."
            )

        # ── 4. Shear, 22.5.5.1 ────────────────────────────────────────────────
        LAMBDA = 1.0  # normal-weight concrete
        Vc_N = 0.17 * LAMBDA * math.sqrt(f_ck_MPa) * b_mm * d_mm
        Vc_kN = Vc_N / 1000.0
        phiVc_kN = PHI_SHEAR * Vc_kN
        Vs_max_kN = 0.66 * math.sqrt(f_ck_MPa) * b_mm * d_mm / 1000.0
        res.Vc_kN = Vc_kN
        res.phiVc_kN = phiVc_kN
        res.Vs_max_kN = Vs_max_kN

        V_u_at_d = max(V_u - wu * (support_width_m / 2.0 + d_m), 0.0)
        res.V_u_at_d_kN = V_u_at_d

        phiVn_max_kN = PHI_SHEAR * (Vc_kN + Vs_max_kN)
        if V_u_at_d > phiVn_max_kN:
            raise ValueError(
                f"V_u={V_u_at_d:.1f}kN > phi*Vn,max={phiVn_max_kN:.1f}kN (22.5.1.2) -- "
                "section fails shear regardless of stirrup quantity."
            )

        Av_s_min = max(0.062 * math.sqrt(f_ck_MPa) * b_mm / f_yk_MPa, 0.35 * b_mm / f_yk_MPa)
        stirrups_required = V_u_at_d > 0.5 * phiVc_kN
        res.stirrups_required = stirrups_required
        if V_u_at_d > phiVc_kN:
            Vs_req_kN = V_u_at_d / PHI_SHEAR - Vc_kN
            Av_s_req = Vs_req_kN * 1000.0 / (f_yk_MPa * d_mm)
        else:
            Av_s_req = 0.0
        Av_s_prov = max(Av_s_req, Av_s_min) if stirrups_required else 0.0
        res.Av_s_req_mm2_per_mm = Av_s_req
        res.Av_s_min_mm2_per_mm = Av_s_min
        res.Av_s_prov_mm2_per_mm = Av_s_prov

        # ── 5. Deflection/serviceability, Table 9.3.1.1 ─────────────────────
        h_min = _min_thickness_m(L_m, fy_MPa=f_yk_MPa, condition=deflection_condition)
        res.h_min_deflection_m = h_min
        res.deflection_pass = h_m + 1e-6 >= h_min
        if log_messages and not res.deflection_pass:
            logger.warning(
                "[aci_rc_beam] h=%.3fm < Table 9.3.1.1 minimum %.3fm (L=%.2fm, %s)",
                h_m, h_min, L_m, deflection_condition,
            )

        # ── 6. Constructability minima ───────────────────────────────────────
        res.b_min_pass = (not check_constructability) or (b_mm >= B_MIN_MM)
        res.cover_pass = (not check_constructability) or (c_nom_mm >= COVER_MIN_MM)
        if check_constructability and not res.b_min_pass and log_messages:
            logger.warning("[aci_rc_beam] b=%.0fmm < practical minimum %.0fmm", b_mm, B_MIN_MM)
        if check_constructability and not res.cover_pass and log_messages:
            logger.warning("[aci_rc_beam] cover=%.0fmm < ACI 318-19 20.6.1.3.1 minimum %.0fmm", c_nom_mm, COVER_MIN_MM)

        # ── 7. Material quantities (per m-run of beam) ──────────────────────
        res.concrete_volume_m3_per_m = h_m * b_m
        # Longitudinal reinforcement: peak As applied uniformly over the
        # member.  V5.2 Amendment 01 WITHDRAWS the proposed R-G schedule;
        # retained as a known, disclosed early-design simplification.
        from edca_code.scripts.core.stirrup_geometry import link_volume_m3_per_m as _link_vol
        res.rebar_volume_m3_per_m = As_design / 1e6
        # V5.2 repair R-C/R-D: two-leg A_v and real closed-stirrup geometry.
        res.link_volume_m3_per_m = _link_vol(
            asw_over_s_mm2_per_mm=Av_s_prov,
            b_mm=b_mm, h_mm=h_m * 1000.0,
            cover_mm=c_nom_mm, link_diameter_mm=phi_link_mm,
            code_family="ACI",
        )

        res.status = "OK"

    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        if log_messages:
            logger.error("[aci_rc_beam] check failed: %s", exc)

    out = {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "h_m": res.h_m,
        "b_m": res.b_m,
        "L_m": res.L_m,
        "d_m": res.d_m,
        "wu_kN_per_m": res.wu_kN_per_m,
        "M_pos_kNm": res.M_pos_kNm,
        "M_neg_kNm": res.M_neg_kNm,
        "M_u_kNm": res.M_u_kNm,
        "As_req_mm2": res.As_req_mm2,
        "As_min_mm2": res.As_min_mm2,
        "c_over_dt": res.c_over_dt,
        "tension_controlled": res.tension_controlled,
        "V_u_kN": res.V_u_kN,
        "V_u_at_d_kN": res.V_u_at_d_kN,
        "Vc_kN": res.Vc_kN,
        "phiVc_kN": res.phiVc_kN,
        "Vs_max_kN": res.Vs_max_kN,
        "Av_s_req_mm2_per_mm": res.Av_s_req_mm2_per_mm,
        "Av_s_min_mm2_per_mm": res.Av_s_min_mm2_per_mm,
        "Av_s_prov_mm2_per_mm": res.Av_s_prov_mm2_per_mm,
        "stirrups_required": res.stirrups_required,
        "h_min_deflection_m": res.h_min_deflection_m,
        "deflection_pass": res.deflection_pass,
        "b_min_pass": res.b_min_pass,
        "cover_pass": res.cover_pass,
        "concrete_volume_m3_per_m": res.concrete_volume_m3_per_m,
        "rebar_volume_m3_per_m": res.rebar_volume_m3_per_m,
        "link_volume_m3_per_m": res.link_volume_m3_per_m,
    }
    return out
