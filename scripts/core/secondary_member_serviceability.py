"""Non-production, member-level steel-secondary checks using SCI UB properties.

Strong-axis mapping: SCI Blue Book ``Axis y-y`` is the major/strong bending
axis for UB sections.  Inputs are SI; the uniformly-loaded member is simply
supported unless a future experimental model explicitly provides continuity.
"""
from __future__ import annotations

import math
from typing import Mapping

E_STEEL_PA = 210e9
GAMMA_G = 1.35
GAMMA_Q = 1.50


def load_ledger(*, floor_self_weight_kpa: float, sdl_kpa: float, partition_kpa: float,
                live_kpa: float, tributary_m: float, beam_self_weight_kn_m: float) -> dict[str, float]:
    """Preserve EDCA characteristic components; partitions are permanent here."""
    permanent = floor_self_weight_kpa + sdl_kpa + partition_kpa
    return {"floor_self_weight_kpa": floor_self_weight_kpa, "sdl_kpa": sdl_kpa,
            "partition_permanent_kpa": partition_kpa, "live_variable_kpa": live_kpa,
            "permanent_area_kpa": permanent, "permanent_line_kn_m": permanent * tributary_m + beam_self_weight_kn_m,
            "imposed_line_kn_m": live_kpa * tributary_m,
            "uls_line_kn_m": GAMMA_G * (permanent * tributary_m + beam_self_weight_kn_m) + GAMMA_Q * live_kpa * tributary_m,
            "sls_total_line_kn_m": permanent * tributary_m + beam_self_weight_kn_m + live_kpa * tributary_m}


def udl_deflection_mm(*, w_kn_m: float, span_m: float, iy_m4: float) -> float:
    """5wL^4/(384EI), simply supported UDL; kN/m is numerically N/mm."""
    if min(w_kn_m, span_m, iy_m4) <= 0:
        raise ValueError("load, span and strong-axis inertia must be positive")
    return 5.0 * (w_kn_m * 1000.0) * span_m**4 / (384.0 * E_STEEL_PA * iy_m4) * 1000.0


def evaluate_member(*, section: Mapping[str, float | str], span_m: float, tributary_m: float,
                    permanent_kpa: float, imposed_kpa: float,
                    construction_permanent_kpa: float | None = None,
                    construction_imposed_kpa: float = 0.75) -> dict[str, float | str | bool]:
    """Return transparent steel-only ULS/SLS and construction-stage checks.

    ``construction_permanent_kpa`` is intentionally explicit: callers must
    supply deck + wet-concrete permanent load for a composite scenario rather
    than receiving an invented default.
    """
    mass = float(section["mass_kg_m"])
    iy = float(section["iy_m4"])
    wpl = float(section["wpl_y_m3"])
    depth = float(section["depth_m"])
    tw = float(section["web_thickness_m"])
    fy = 355e6
    beam_g = mass * 9.81 / 1000.0
    g = permanent_kpa * tributary_m + beam_g
    q = imposed_kpa * tributary_m
    uls = GAMMA_G * g + GAMMA_Q * q
    m_ed = uls * span_m**2 / 8.0
    v_ed = uls * span_m / 2.0
    m_rd = wpl * fy / 1000.0
    v_rd = depth * tw * fy / math.sqrt(3.0) / 1000.0
    d_g = udl_deflection_mm(w_kn_m=g, span_m=span_m, iy_m4=iy)
    d_q = udl_deflection_mm(w_kn_m=q, span_m=span_m, iy_m4=iy)
    d_total = d_g + d_q
    out: dict[str, float | str | bool] = {
        "section": str(section.get("ub_designation", section.get("beam_variant_id", ""))),
        "span_m": span_m, "tributary_m": tributary_m, "g_line_kn_m": g, "q_line_kn_m": q,
        "uls_line_kn_m": uls, "moment_ed_knm": m_ed, "moment_rd_knm": m_rd,
        "shear_ed_kn": v_ed, "shear_rd_kn": v_rd, "moment_util": m_ed / m_rd,
        "shear_util": v_ed / v_rd, "deflection_g_mm": d_g, "deflection_q_mm": d_q,
        "deflection_total_mm": d_total, "total_l250_util": d_total / (span_m * 1000 / 250),
        "total_l300_util": d_total / (span_m * 1000 / 300),
        "imposed_l360_util": d_q / (span_m * 1000 / 360),
        "imposed_l500_util": d_q / (span_m * 1000 / 500),
        "steel_self_weight_kn_m": beam_g,
    }
    if construction_permanent_kpa is None:
        out["construction_status"] = "not_applicable_or_load_not_separated"
    else:
        cg = construction_permanent_kpa * tributary_m + beam_g
        cq = construction_imposed_kpa * tributary_m
        cu = GAMMA_G * cg + GAMMA_Q * cq
        cd = udl_deflection_mm(w_kn_m=cg + cq, span_m=span_m, iy_m4=iy)
        out.update({"construction_status": "steel_only_simply_supported",
                    "construction_g_line_kn_m": cg, "construction_q_line_kn_m": cq,
                    "construction_uls_line_kn_m": cu,
                    "construction_moment_util": (cu * span_m**2 / 8.0) / m_rd,
                    "construction_shear_util": (cu * span_m / 2.0) / v_rd,
                    "construction_deflection_mm": cd,
                    "construction_total_l250_util": cd / (span_m * 1000 / 250)})
    return out
