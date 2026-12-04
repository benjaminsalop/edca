"""EC2 screening design for continuous two-way slabs supported on beams.

This deliberately applies only to panels with line support on all four edges.
It is not a flat-plate check and must not be used where punching shear at
columns governs.  The method distributes ULS panel action between the two
directions using the elastic ``L^4`` load-share approximation, then designs
positive and interior-support strips with EC2 material, shear and
span/effective-depth limits.  It provides a reproducible early-design screen,
not a replacement for an EC2 equivalent-frame analysis.
"""
from __future__ import annotations

import math
from typing import Any

GAMMA_C = 1.5
GAMMA_S = 1.15
ALPHA_CC = 0.85


def _as_min(b_mm: float, d_mm: float, fck: float, fyk: float) -> float:
    fctm = 0.30 * fck ** (2.0 / 3.0)
    return max(0.26 * fctm / fyk, 0.0013) * b_mm * d_mm


def _as_for_moment(moment_knm: float, b_mm: float, d_mm: float, fck: float, fyk: float) -> tuple[float, bool]:
    """Return required tension area and whether singly reinforced EC2 is valid."""
    if moment_knm <= 0 or min(b_mm, d_mm, fck, fyk) <= 0:
        return 0.0, False
    k = moment_knm * 1e6 / (b_mm * d_mm**2 * fck)
    if k > 0.167:
        return 0.0, False
    z_mm = min(d_mm * (0.5 + math.sqrt(max(0.0, 0.25 - k / 1.134))), 0.95 * d_mm)
    return moment_knm * 1e6 / ((fyk / GAMMA_S) * z_mm), True


def _v_rdc(as_mm2: float, b_mm: float, d_mm: float, fck: float) -> float:
    """EC2 6.2.2 concrete shear resistance, MPa, without shear links."""
    rho_l = min(as_mm2 / max(b_mm * d_mm, 1.0), 0.02)
    k = min(1.0 + math.sqrt(200.0 / max(d_mm, 1.0)), 2.0)
    v_min = 0.035 * k ** 1.5 * math.sqrt(fck)
    return max(0.12 * k * (100.0 * rho_l * fck) ** (1.0 / 3.0), v_min)


def _deflection_limit(rho: float, fck: float) -> float:
    """EC2 7.4.2 Eq. 7.16a/b limit for a continuous (end-span, K=1.3) slab.

    ``rho`` must be the mid-span (positive-moment) tension steel ratio.
    Repair 2026-12-04: delegates to the corrected shared implementation.
    """
    from edca_code.scripts.code_checks.rc_beam import ec2_span_depth_limit
    return ec2_span_depth_limit(rho, fck, 1.3)


def check_ec2_two_way_slab(*, h_m: float, lx_m: float, ly_m: float, g_k: float, q_k: float,
                           f_ck_MPa: float = 30.0, f_yk_MPa: float = 500.0,
                           cover_mm: float = 25.0, bar_dia_mm: float = 12.0) -> dict[str, Any]:
    """Check a four-edge beam-supported two-way RC slab panel.

    ``lx_m`` is the shorter panel dimension; inputs are normalized internally.
    ``g_k`` is the imposed permanent area load in kN/m²; the concrete self
    weight of the proposed slab is added by this check. The returned reinforcement
    volume is m³/m², including positive and support zones in both directions.
    """
    if min(h_m, lx_m, ly_m, f_ck_MPa, f_yk_MPa) <= 0 or min(g_k, q_k) < 0:
        return {"success": False, "status": "invalid_input"}
    lx, ly = sorted((float(lx_m), float(ly_m)))
    aspect = ly / lx
    if aspect > 2.0:
        return {"success": False, "status": "one_way_panel", "aspect_ratio": aspect}
    d_mm = h_m * 1000.0 - cover_mm - bar_dia_mm / 2.0
    if d_mm <= 0:
        return {"success": False, "status": "invalid_effective_depth"}
    g_total = g_k + 25.0 * h_m  # EN 1991-1-1 Table A.1 reinforced concrete, 25 kN/m³
    n_uls = max(1.35 * g_total + 1.5 * q_k, 1.25 * g_total + 1.5 * q_k)
    # Elastic orthotropic plate approximation: the shorter direction attracts
    # the greater share. At a square panel each direction carries one half.
    ratio4 = aspect**4
    share_x = ratio4 / (1.0 + ratio4)
    share_y = 1.0 - share_x
    m0_x = share_x * n_uls * lx**2 / 8.0
    m0_y = share_y * n_uls * ly**2 / 8.0
    # Continuous panel strips: 65% negative at interior supports, 35% positive.
    m_pos_x, m_neg_x = 0.35 * m0_x, 0.65 * m0_x
    m_pos_y, m_neg_y = 0.35 * m0_y, 0.65 * m0_y
    as_pos_x, ok_px = _as_for_moment(m_pos_x, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    as_neg_x, ok_nx = _as_for_moment(m_neg_x, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    as_pos_y, ok_py = _as_for_moment(m_pos_y, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    as_neg_y, ok_ny = _as_for_moment(m_neg_y, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    as_min = _as_min(1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    as_max = 0.04 * 1000.0 * h_m * 1000.0
    areas = [max(a, as_min) for a in (as_pos_x, as_neg_x, as_pos_y, as_neg_y)]
    as_pos_x, as_neg_x, as_pos_y, as_neg_y = areas
    flexure_pass = all((ok_px, ok_nx, ok_py, ok_ny)) and max(areas) <= as_max
    # Support reactions for the directionally allocated panel load, checked at
    # d from the beam face as a 1 m strip; no slab shear reinforcement assumed.
    vx = share_x * n_uls * lx / 2.0
    vy = share_y * n_uls * ly / 2.0
    v_ed_x, v_ed_y = vx * 1000.0 / (1000.0 * d_mm), vy * 1000.0 / (1000.0 * d_mm)
    vrd_x = _v_rdc(max(as_pos_x, as_neg_x), 1000.0, d_mm, f_ck_MPa)
    vrd_y = _v_rdc(max(as_pos_y, as_neg_y), 1000.0, d_mm, f_ck_MPa)
    shear_pass = v_ed_x <= vrd_x and v_ed_y <= vrd_y
    # Eq. 7.16 uses the mid-span tension steel (repair 2026-12-04: was the
    # larger support steel, which understated the permissible L/d).
    rho_x = as_pos_x / (1000.0 * d_mm)
    rho_y = as_pos_y / (1000.0 * d_mm)
    ld_x, ld_y = lx * 1000.0 / d_mm, ly * 1000.0 / d_mm
    # Keep the EC2 modification within the usual slab-screening applicability
    # range.  Very high calculated support steel must not make a 180 mm / 9 m
    # panel appear serviceable merely through the rho-dependent expression.
    lim_x = min(_deflection_limit(rho_x, f_ck_MPa), 50.0)
    lim_y = min(_deflection_limit(rho_y, f_ck_MPa), 50.0)
    deflection_pass = ld_x <= lim_x and ld_y <= lim_y
    # Positive steel over 70% of each span; support steel over 0.30L at each
    # support, i.e. 60% total.  This is a material takeoff, not a calibration.
    rebar_m3_m2 = (0.70 * (as_pos_x + as_pos_y) + 0.60 * (as_neg_x + as_neg_y)) / 1e6
    return {
        "success": bool(flexure_pass and shear_pass and deflection_pass),
        "status": "OK" if flexure_pass and shear_pass and deflection_pass else "check_failed",
        "aspect_ratio": aspect, "g_total_kpa": g_total, "n_uls_kpa": n_uls,
        "M_pos_x_kNm_m": m_pos_x, "M_neg_x_kNm_m": m_neg_x,
        "M_pos_y_kNm_m": m_pos_y, "M_neg_y_kNm_m": m_neg_y,
        "As_pos_x_mm2_m": as_pos_x, "As_neg_x_mm2_m": as_neg_x,
        "As_pos_y_mm2_m": as_pos_y, "As_neg_y_mm2_m": as_neg_y,
        "As_min_mm2_m": as_min, "As_max_mm2_m": as_max,
        "V_x_kN_m": vx, "V_y_kN_m": vy, "vEd_x_MPa": v_ed_x, "vEd_y_MPa": v_ed_y,
        "vRdc_x_MPa": vrd_x, "vRdc_y_MPa": vrd_y,
        "L_over_d_x": ld_x, "L_over_d_y": ld_y,
        "L_over_d_limit_x": lim_x, "L_over_d_limit_y": lim_y,
        "flexure_pass": flexure_pass, "shear_pass": shear_pass,
        "deflection_pass": deflection_pass, "rebar_volume_m3_per_m2": rebar_m3_m2,
    }
