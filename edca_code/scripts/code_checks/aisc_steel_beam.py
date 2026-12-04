"""Restricted AISC 360 LRFD beam eligibility check for catalogued W-shapes.

The catalogue supplies the precomputed available flexural and shear strengths
for each AISC W-shape.  This checker applies the ASCE LRFD gravity combination
and an elastic serviceability check.  It deliberately supports only members
whose compression flange is explicitly verified as continuously restrained;
unbraced-length/LTB design requires additional member data and remains outside
this screening check's scope.
"""
from __future__ import annotations

from typing import Any


_E_STEEL_MPA = 200_000.0


def check_aisc_w_beam(
    *,
    phi_mn_knm: float,
    phi_vn_kn: float,
    inertia_m4: float,
    span_m: float,
    dead_load_kn_m: float,
    live_load_kn_m: float,
    fully_restrained: bool,
    deflection_limit_divisor: float = 360.0,
) -> dict[str, Any]:
    """Check a simply supported, fully restrained W-shape under gravity UDL.

    ``phi_mn_knm`` and ``phi_vn_kn`` are the catalogue's LRFD available
    strengths.  The demand combination is ASCE 7's 1.2D + 1.6L; service
    deflection uses the live load and the configured span divisor.
    """
    if not fully_restrained:
        return {
            "success": False,
            "scope_reason": "full_lateral_restraint_not_verified; AISC LTB inputs unavailable",
        }
    if min(phi_mn_knm, phi_vn_kn, inertia_m4, span_m) <= 0:
        return {"success": False, "scope_reason": "required_section_properties_unavailable"}
    if dead_load_kn_m < 0 or live_load_kn_m < 0:
        return {"success": False, "scope_reason": "invalid_line_load"}

    factored_udl = 1.2 * dead_load_kn_m + 1.6 * live_load_kn_m
    moment_demand = factored_udl * span_m**2 / 8.0
    shear_demand = factored_udl * span_m / 2.0

    # kN/m = N/mm; m4 -> mm4.
    live_udl_n_mm = live_load_kn_m
    span_mm = span_m * 1000.0
    inertia_mm4 = inertia_m4 * 1e12
    delta_mm = 5.0 * live_udl_n_mm * span_mm**4 / (384.0 * _E_STEEL_MPA * inertia_mm4)
    delta_limit_mm = span_mm / deflection_limit_divisor

    return {
        "success": True,
        "scope_reason": "verified_fully_restrained_aisc360_lrfd_catalog_strength",
        "moment_demand_knm": moment_demand,
        "shear_demand_kn": shear_demand,
        "moment_pass": moment_demand <= phi_mn_knm,
        "shear_pass": shear_demand <= phi_vn_kn,
        "deflection_pass": delta_mm <= delta_limit_mm,
        "delta_mm": delta_mm,
        "delta_limit_mm": delta_limit_mm,
    }
