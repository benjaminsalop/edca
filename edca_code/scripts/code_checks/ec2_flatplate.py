"""
EC2 (EN 1992-1-1) equivalent-frame / column-strip check for two-way flat
plates (column-supported, no beams between any supports) -- the metric
counterpart to aci_flatplate.py, generating the same kind of result for the
`ec_cip_flatplate_*` catalog family.

EC2 does not publish a single mandatory coefficient table for longitudinal
(span/support) moment distribution the way ACI 318 Table 8.10.4.2 does --
Annex I.1 describes the equivalent-frame method in general terms and leaves
the analysis method to the engineer (elastic sub-frame analysis, FE, or a
recognised simplified method). The underlying statics of a continuous span
carrying a uniform load do not change between code bodies, only the partial
factors, material design values, minimum reinforcement, and punching-shear
formulas do -- so this module reuses the SAME total-static-moment and
longitudinal-distribution coefficients as aci_flatplate.py (a documented,
code-agnostic simplification, flagged here rather than presented as an EC2
mandate) and applies genuine EC2 provisions for everything code-specific:

  - Load factors: EN 1990/EC0 6.10 combination (1.35*Gk + 1.5*Qk), same as
    rc_beam.py.
  - Flexural design: reuses rc_beam.py's validated K/lever-arm rectangular
    stress-block formulas directly (same EC2 6.1 methodology, just applied
    per design strip instead of per beam).
  - Minimum reinforcement: reuses rc_beam.py's EC2 9.2.1.1 `_As_min`
    directly (same function pt_slab.py already reuses for the same reason).
  - Column-strip / middle-strip lateral distribution: EN 1992-1-1 Annex
    I.1(2), which gives column-strip proportions of 60-80% (negative) and
    50-70% (positive) moment; each strip is sized for its own worst case
    across that range (column strip at the upper bound, middle strip at the
    complement of the lower bound), matching aci_flatplate.py's
    governing-anywhere-in-plan approach for a single reusable catalog row.
  - Punching shear: EN 1992-1-1 6.4.4, v_Rd,c = C_Rd,c*k*(100*rho_l*f_ck)^(1/3)
    >= v_min, checked at the basic control perimeter u1 = column perimeter
    + 2*pi*2d (a circular/rounded-corner control perimeter at 2d from the
    column face, per 6.4.2).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict

from edca_code.scripts.code_checks.rc_beam import _As_min, _K, _lever_arm_K_formula, _As_flexure

logger = logging.getLogger(__name__)

# EN 1992-1-1 6.4.4 punching-shear constants
_C_RD_C = 0.18 / 1.5   # C_Rd,c = 0.18/gamma_c


@dataclass
class EC2FlatPlateResult:
    status: str = "OK"
    error: str = ""

    h_m: float = 0.0
    h_min_m: float = 0.0
    ln_m: float = 0.0
    l1_m: float = 0.0
    l2_m: float = 0.0
    d_m: float = 0.0

    qEd_kPa: float = 0.0
    Mo_kNm: float = 0.0

    M_neg_kNm: float = 0.0
    M_pos_kNm: float = 0.0

    As_cs_neg_mm2_per_m: float = 0.0
    As_ms_neg_mm2_per_m: float = 0.0
    As_cs_pos_mm2_per_m: float = 0.0
    As_ms_pos_mm2_per_m: float = 0.0
    As_min_mm2_per_m: float = 0.0

    rebar_volume_m3_per_m2: float = 0.0

    vEd_MPa: float = 0.0
    vRd_c_MPa: float = 0.0
    punching_pass: bool = True

    # Per-direction audit trail (2026-07-27 direction-2 independence fix,
    # mirroring aci_flatplate.py's identical correction). dir1 mirrors this
    # dataclass's own top-level fields (backward compatible); dir2 is now
    # an independently re-derived second DDM run, not `2.0 * dir1`.
    dir1: Dict[str, Any] = field(default_factory=dict)
    dir2: Dict[str, Any] = field(default_factory=dict)
    total_rebar_area_mm2_per_m: float = 0.0

    raw: Dict[str, Any] = field(default_factory=dict)


def ec2_min_flat_plate_thickness_m(ln_m: float) -> float:
    """Compatibility wrapper for an explicitly non-code preliminary depth.

    The previous implementation described ``ln/31.2`` and 125 mm as an EC2
    minimum.  They are now owned and labelled by the early-design assumption
    layer; EC2 serviceability verification must be performed separately.
    """
    from edca_code.scripts.early_design_assumptions.flat_plate import (
        preliminary_flat_plate_overall_depth_m,
    )
    return preliminary_flat_plate_overall_depth_m(ln_m)


def _flexure_As_mm2_per_m(Mu_kNm_per_m: float, d_mm: float, f_ck_MPa: float, f_yk_MPa: float) -> float:
    """EC2 rectangular stress-block design for a standard 1000mm-wide strip,
    reusing rc_beam.py's validated K / lever-arm / As formulas directly."""
    if Mu_kNm_per_m <= 0 or d_mm <= 0:
        return 0.0
    d_m = d_mm / 1000.0
    K = _K(Mu_kNm_per_m, 1.0, d_m, f_ck_MPa)
    if K > 0.167 and logger.isEnabledFor(logging.DEBUG):
        logger.debug("[ec2_flatplate] K=%.3f > K_bal=0.167 -- section beyond singly-reinforced range", K)
    z_m = _lever_arm_K_formula(min(K, 0.167), d_m)
    return _As_flexure(Mu_kNm_per_m, z_m, f_yk_MPa)


_CS_FRACTION_NEG_UPPER = 0.80   # EN 1992-1-1 Annex I.1(2), negative moment column-strip range 60-80%
_CS_FRACTION_NEG_LOWER = 0.60
_CS_FRACTION_POS_UPPER = 0.70   # positive moment column-strip range 50-70%
_CS_FRACTION_POS_LOWER = 0.50


def _ddm_one_direction_ec2(
    *, h_m: float, l1_m: float, l2_m: float, c1_m: float, c2_m: float,
    g_k_kPa: float, q_k_kPa: float, f_ck_MPa: float, f_yk_MPa: float,
    c_nom_mm: float, phi_bar_mm: float,
) -> Dict[str, Any]:
    """One complete, independent EC2 design strip -- identical structure to
    aci_flatplate._ddm_one_direction, extracted so direction 2 can be a
    genuine second call (l1/l2, c1/c2 swapped) instead of `2.0 * dir1`."""
    if h_m <= 0 or l1_m <= 0 or l2_m <= 0:
        raise ValueError(f"Invalid geometry: h_m={h_m}, l1_m={l1_m}, l2_m={l2_m}")

    ln_m = max(l1_m - c1_m, 0.65 * l1_m)
    h_min_m = ec2_min_flat_plate_thickness_m(ln_m)

    d_m = h_m - (c_nom_mm + phi_bar_mm / 2.0) / 1000.0
    if d_m <= 0:
        raise ValueError(f"Effective depth d={d_m*1000:.1f}mm <= 0; check cover/section.")

    qEd = 1.35 * g_k_kPa + 1.5 * q_k_kPa
    Mo = qEd * l2_m * ln_m ** 2 / 8.0

    from edca_code.scripts.early_design_assumptions.flat_plate import (
        ANALYSIS_BASIS,
        preliminary_longitudinal_moment_envelope,
    )
    M_neg, M_pos = preliminary_longitudinal_moment_envelope(Mo)

    M_cs_neg = M_neg * _CS_FRACTION_NEG_UPPER
    M_ms_neg = M_neg * (1.0 - _CS_FRACTION_NEG_LOWER)
    M_cs_pos = M_pos * _CS_FRACTION_POS_UPPER
    M_ms_pos = M_pos * (1.0 - _CS_FRACTION_POS_LOWER)

    cs_width_m = min(l1_m, l2_m) / 2.0
    ms_width_m = max(l2_m - cs_width_m, 1e-6)
    d_mm = d_m * 1000.0

    As_cs_neg = _flexure_As_mm2_per_m(M_cs_neg / cs_width_m, d_mm, f_ck_MPa, f_yk_MPa)
    As_ms_neg = _flexure_As_mm2_per_m(M_ms_neg / ms_width_m, d_mm, f_ck_MPa, f_yk_MPa)
    As_cs_pos = _flexure_As_mm2_per_m(M_cs_pos / cs_width_m, d_mm, f_ck_MPa, f_yk_MPa)
    As_ms_pos = _flexure_As_mm2_per_m(M_ms_pos / ms_width_m, d_mm, f_ck_MPa, f_yk_MPa)

    As_min_per_m = _As_min(1.0, d_m, f_ck_MPa, f_yk_MPa)

    As_cs_neg = max(As_cs_neg, As_min_per_m)
    As_ms_neg = max(As_ms_neg, As_min_per_m)
    As_cs_pos = max(As_cs_pos, As_min_per_m)
    As_ms_pos = max(As_ms_pos, As_min_per_m)

    As_neg_avg = (As_cs_neg * cs_width_m + As_ms_neg * ms_width_m) / l2_m
    As_pos_avg = (As_cs_pos * cs_width_m + As_ms_pos * ms_width_m) / l2_m
    As_total_mm2_per_m = As_neg_avg + As_pos_avg

    return {
        "l1_m": l1_m, "l2_m": l2_m, "c1_m": c1_m, "c2_m": c2_m,
        "ln_m": ln_m, "h_min_m": h_min_m, "d_m": d_m, "qEd_kPa": qEd,
        "Mo_kNm": Mo, "M_neg_kNm": M_neg, "M_pos_kNm": M_pos,
        "As_cs_neg_mm2_per_m": As_cs_neg, "As_ms_neg_mm2_per_m": As_ms_neg,
        "As_cs_pos_mm2_per_m": As_cs_pos, "As_ms_pos_mm2_per_m": As_ms_pos,
        "As_min_mm2_per_m": As_min_per_m,
        "As_neg_avg_mm2_per_m": As_neg_avg, "As_pos_avg_mm2_per_m": As_pos_avg,
        "As_total_mm2_per_m": As_total_mm2_per_m,
        "analysis_layer": "early_design_engineering_assumptions",
        "analysis_basis": ANALYSIS_BASIS,
    }


def check_ec2_flat_plate(
    *,
    h_m: float,
    l1_m: float,
    l2_m: float,
    c1_m: float = 0.4,
    c2_m: float = 0.4,
    g_k_kPa: float,
    q_k_kPa: float,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 500.0,
    c_nom_mm: float = 25.0,
    phi_bar_mm: float = 16.0,
    beta: float = 1.0,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Design check for an EC2 two-way flat plate (no beams between any
    supports), metric counterpart to aci_flatplate.check_aci_flat_plate_ddm.

    Parameters mirror the ACI version; see that module's docstring. Returns
    a dict shaped the same way (success, rebar_volume_m3_per_m2, punching
    pass/fail) so callers can treat both code families interchangeably.

    2026-07-27 fix (mirrors the identical aci_flatplate.py correction):
    direction 2 used to be obtained by doubling direction 1's own top+bottom
    total (`rebar_volume_m3_per_m2 = 2.0 * ...`), exact only for a square,
    symmetric panel. Direction 2 is now an independent second call into
    `_ddm_one_direction_ec2` with l1/l2 and c1/c2 swapped.
    """
    res = EC2FlatPlateResult(h_m=h_m, l1_m=l1_m, l2_m=l2_m)

    try:
        dir1 = _ddm_one_direction_ec2(
            h_m=h_m, l1_m=l1_m, l2_m=l2_m, c1_m=c1_m, c2_m=c2_m,
            g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
            c_nom_mm=c_nom_mm, phi_bar_mm=phi_bar_mm,
        )
        dir2 = _ddm_one_direction_ec2(
            h_m=h_m, l1_m=l2_m, l2_m=l1_m, c1_m=c2_m, c2_m=c1_m,
            g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
            c_nom_mm=c_nom_mm, phi_bar_mm=phi_bar_mm,
        )

        res.ln_m = dir1["ln_m"]
        res.h_min_m = dir1["h_min_m"]
        res.d_m = dir1["d_m"]
        res.qEd_kPa = dir1["qEd_kPa"]
        res.Mo_kNm = dir1["Mo_kNm"]
        res.M_neg_kNm = dir1["M_neg_kNm"]
        res.M_pos_kNm = dir1["M_pos_kNm"]
        res.As_cs_neg_mm2_per_m = dir1["As_cs_neg_mm2_per_m"]
        res.As_ms_neg_mm2_per_m = dir1["As_ms_neg_mm2_per_m"]
        res.As_cs_pos_mm2_per_m = dir1["As_cs_pos_mm2_per_m"]
        res.As_ms_pos_mm2_per_m = dir1["As_ms_pos_mm2_per_m"]
        res.As_min_mm2_per_m = dir1["As_min_mm2_per_m"]

        if h_m + 1e-6 < res.h_min_m and log_messages:
            logger.warning(
                "[ec2_flatplate] h=%.3fm < preliminary non-code depth assumption %.3fm for ln=%.3fm",
                h_m, res.h_min_m, res.ln_m,
            )

        res.dir1 = dir1
        res.dir2 = dir2

        total_As_mm2_per_m = dir1["As_total_mm2_per_m"] + dir2["As_total_mm2_per_m"]
        res.total_rebar_area_mm2_per_m = total_As_mm2_per_m
        res.rebar_volume_m3_per_m2 = total_As_mm2_per_m * 1e-6

        # ── Punching shear, EN 1992-1-1 6.4.4 -- direction-independent,
        #    uses dir1's own d_m/As averages as before. ─────────────────────
        d_m = dir1["d_m"]
        d_mm = d_m * 1000.0
        qEd = dir1["qEd_kPa"]
        As_neg_y = dir1["As_neg_avg_mm2_per_m"]
        As_neg_z = dir2["As_neg_avg_mm2_per_m"]

        u1_m = 2.0 * (c1_m + c2_m) + 2.0 * math.pi * 2.0 * d_m
        loaded_area_inside_u1_m2 = (
            c1_m * c2_m
            + 4.0 * d_m * (c1_m + c2_m)
            + 4.0 * math.pi * d_m ** 2
        )
        VEd_kN = qEd * max(l1_m * l2_m - loaded_area_inside_u1_m2, 0.0)
        vEd_MPa = (VEd_kN * 1000.0) / (u1_m * 1000.0 * d_mm)

        k = min(1.0 + math.sqrt(200.0 / d_mm), 2.0)
        rho_y = As_neg_y / (1000.0 * d_mm)
        rho_z = As_neg_z / (1000.0 * d_mm)
        rho_l = min(math.sqrt(max(rho_y, 0.0) * max(rho_z, 0.0)), 0.02)
        vRd_c = max(
            _C_RD_C * k * (100.0 * rho_l * f_ck_MPa) ** (1.0 / 3.0),
            0.035 * k ** 1.5 * math.sqrt(f_ck_MPa),
        )

        res.vEd_MPa = vEd_MPa
        res.vRd_c_MPa = vRd_c
        res.punching_pass = vRd_c >= vEd_MPa

        # EN 1992-1-1 6.4.5(1),(3),(4), 9.4.3: preliminary vertical-link
        # schedule using the recommended values where no National Annex has
        # been declared.  beta=1.0 is the concentric interior-column model;
        # non-concentric/support-moment analysis must explicitly provide its
        # own beta rather than inheriting an empirical multiplier.
        gamma_c = 1.5
        f_cd = f_ck_MPa / gamma_c
        nu = 0.6 * (1.0 - f_ck_MPa / 250.0)
        v_rd_max = 0.5 * nu * f_cd
        u0_m = 2.0 * (c1_m + c2_m)
        v_ed_u0 = beta * VEd_kN * 1000.0 / (u0_m * 1000.0 * d_mm)
        crushing_pass = v_ed_u0 <= v_rd_max
        alpha = math.pi / 2.0
        sr_m = .75 * d_m
        st_m = 1.5 * d_m
        fywd_ef = min(250.0 + .25 * d_mm, f_yk_MPa / 1.15)
        if res.punching_pass:
            asw = 0.0
            n_perimeters = 0
            u_out_eff_mm = 0.0
            u_out_eff_m = 0.0
            reinf_status = "PASS_BARE_CONCRETE"
        elif not crushing_pass:
            asw = 0.0
            n_perimeters = 0
            u_out_eff_mm = 0.0
            u_out_eff_m = 0.0
            reinf_status = "EC2_6.4.5(3)_CRUSHING_FAIL"
        else:
            asw_req = ((vEd_MPa - .75 * vRd_c) * (u1_m * 1000.0) * d_mm /
                       (1.5 * (d_m / sr_m) * fywd_ef * math.sin(alpha)))
            asw_min = (.08 * math.sqrt(f_ck_MPa) / f_yk_MPa *
                       ((sr_m * 1000.0) * (st_m * 1000.0)) /
                       (1.5 * math.sin(alpha) + math.cos(alpha)))
            asw = max(asw_req, asw_min)
            # EC2 6.4.5: Asw is the total area of vertical punching-shear
            # reinforcement provided on one control perimeter (mm2/perimeter).
            # N / ((N/mm2) * mm) gives an outer control perimeter in mm.
            u_out_eff_mm = beta * VEd_kN * 1000.0 / (vRd_c * d_mm)
            u_out_eff_m = u_out_eff_mm / 1000.0
            r_out_m = u_out_eff_m / (2.0 * math.pi)
            n_perimeters = max(2, math.ceil((r_out_m - 1.5 * d_m) / sr_m))
            reinf_status = "PUNCHING_REINFORCEMENT_REQUIRED"

        # Preliminary vertical-link representation: each mm2 counted in Asw
        # traverses the effective slab zone between the nominal cover layers.
        # Volume = area[mm2] * 1e-6[m2/mm2] * leg length[m] * perimeters;
        # mass = volume[m3] * 7850[kg/m3]. No validation-derived factor is used.
        punching_leg_length_m = (
            max(d_m - 2.0 * c_nom_mm / 1000.0, 0.0)
            if asw > 0.0 and n_perimeters > 0 else 0.0
        )
        punching_steel_volume_m3_per_column = (
            asw * 1.0e-6 * punching_leg_length_m * n_perimeters
        )

        if not res.punching_pass and log_messages:
            logger.warning(
                "[ec2_flatplate] punching shear FAIL: vEd=%.3fMPa > vRd,c=%.3fMPa (h=%.3fm, l1=%.2fm, l2=%.2fm)",
                vEd_MPa, vRd_c, h_m, l1_m, l2_m,
            )

        res.status = "OK"

    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        if log_messages:
            logger.error("[ec2_flatplate] check failed: %s", exc)

    return {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "h_m": res.h_m,
        "h_min_m": res.h_min_m,
        "ln_m": res.ln_m,
        "d_m": res.d_m,
        "qEd_kPa": res.qEd_kPa,
        "Mo_kNm": res.Mo_kNm,
        "M_neg_kNm": res.M_neg_kNm,
        "M_pos_kNm": res.M_pos_kNm,
        "As_cs_neg_mm2_per_m": res.As_cs_neg_mm2_per_m,
        "As_ms_neg_mm2_per_m": res.As_ms_neg_mm2_per_m,
        "As_cs_pos_mm2_per_m": res.As_cs_pos_mm2_per_m,
        "As_ms_pos_mm2_per_m": res.As_ms_pos_mm2_per_m,
        "As_min_mm2_per_m": res.As_min_mm2_per_m,
        "rebar_volume_m3_per_m2": res.rebar_volume_m3_per_m2,
        "vEd_MPa": res.vEd_MPa,
        "vRd_c_MPa": res.vRd_c_MPa,
        "punching_pass": res.punching_pass,
        "punching_reinforcement_status": reinf_status,
        "punching_crushing_pass": crushing_pass,
        "punching_Asw_mm2_per_perimeter": asw,
        "punching_u_out_eff_mm": u_out_eff_mm,
        "punching_u_out_eff_m": u_out_eff_m,
        "punching_n_perimeters": n_perimeters,
        "punching_leg_length_m": punching_leg_length_m,
        "punching_steel_volume_m3_per_column": punching_steel_volume_m3_per_column,
        "punching_steel_kg_per_column": punching_steel_volume_m3_per_column * 7850.0,
        "punching_provenance": "EN 1992-1-1 recommended values (k=1.5, v_Rd,max=0.5*nu*f_cd); National Annex not declared",
        "dir1": res.dir1,
        "dir2": res.dir2,
        "total_rebar_area_mm2_per_m": res.total_rebar_area_mm2_per_m,
        "analysis_layer": res.dir1.get("analysis_layer"),
        "analysis_basis": res.dir1.get("analysis_basis"),
    }
