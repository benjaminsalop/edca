"""Traceable axial design capacities for reinforced-concrete columns.

Catalog ``axial_capacity`` values are metadata only: selection must use this
module's geometry-and-material based resistance for RC columns.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RCAxialCapacity:
    capacity_kn: float
    source: str
    nominal_kn: float
    phi: float
    concentric_factor: float
    concrete_kn: float
    steel_kn: float


def aci_tied_column_axial_capacity(
    *, width_m: float, depth_m: float, f_c_mpa: float, f_y_mpa: float,
    reinforcement_ratio: float, phi: float = 0.65,
    concentric_factor: float = 0.80,
) -> RCAxialCapacity:
    """ACI tied-column maximum axial design strength, in kN.

    ``reinforcement_ratio`` is a fraction (e.g. 0.024), never a percent.
    """
    if min(width_m, depth_m, f_c_mpa, f_y_mpa) <= 0 or not 0 <= reinforcement_ratio < 1:
        raise ValueError("invalid RC axial-capacity input")
    ag_mm2 = width_m * depth_m * 1e6
    ast_mm2 = reinforcement_ratio * ag_mm2
    concrete_kn = 0.85 * f_c_mpa * (ag_mm2 - ast_mm2) / 1000.0
    steel_kn = f_y_mpa * ast_mm2 / 1000.0
    nominal_kn = concrete_kn + steel_kn
    return RCAxialCapacity(
        capacity_kn=phi * concentric_factor * nominal_kn,
        source="rc_code_calculated_aci_tied",
        nominal_kn=nominal_kn,
        phi=phi,
        concentric_factor=concentric_factor,
        concrete_kn=concrete_kn,
        steel_kn=steel_kn,
    )


def ec2_braced_column_axial_capacity(
    *, width_m: float, depth_m: float, f_ck_mpa: float, f_yk_mpa: float,
    reinforcement_ratio: float, alpha_cc: float = 0.85,
    gamma_c: float = 1.5, gamma_s: float = 1.15,
) -> RCAxialCapacity:
    """EC2 preliminary braced-column design resistance used by EDCA."""
    if min(width_m, depth_m, f_ck_mpa, f_yk_mpa) <= 0 or not 0 <= reinforcement_ratio < 1:
        raise ValueError("invalid RC axial-capacity input")
    ag_m2 = width_m * depth_m
    ast_m2 = reinforcement_ratio * ag_m2
    fcd, fyd = alpha_cc * f_ck_mpa / gamma_c, f_yk_mpa / gamma_s
    concrete_kn = 0.8 * fcd * (ag_m2 - ast_m2) * 1e3
    steel_kn = fyd * ast_m2 * 1e3
    return RCAxialCapacity(
        capacity_kn=concrete_kn + steel_kn,
        source="rc_code_calculated_ec2_braced",
        nominal_kn=concrete_kn + steel_kn,
        phi=1.0,
        concentric_factor=0.8,
        concrete_kn=concrete_kn,
        steel_kn=steel_kn,
    )
