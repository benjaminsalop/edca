"""Explicit gravity-load ownership for production structural sizing.

This module contains no catalog selection, calibration or carbon logic.  It
only separates characteristic actions from code-family ULS/SLS combinations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def normalize_code_family(value: Any, *, unit_hint: Any = None) -> str:
    token = str(value or "").strip().upper()
    if token in {"EC", "EC2", "EC3", "EC4", "EC5", "EUROCODE", "EN"}:
        return "EC"
    if token in {"ACI", "AISC", "ASCE", "US", "USA"}:
        return "ASCE"
    unit = str(unit_hint or "").strip().lower()
    return "ASCE" if unit in {"imperial", "ft", "us", "usa"} else "EC"


def gravity_uls_factors(code_family: str) -> tuple[float, float]:
    """Return the simple gravity ULS factors used by the current model.

    EC represents 1.35G + 1.5Q.  ASCE represents 1.2D + 1.6L.  More complex
    action sets and National-Annex combinations belong in the load-combination
    layer; callers must not invent a factor from the component's unit system.
    """
    family = normalize_code_family(code_family)
    return (1.35, 1.50) if family == "EC" else (1.20, 1.60)


@dataclass(frozen=True, slots=True)
class AreaDesignLoads:
    code_family: str
    dead_characteristic_kpa: float
    live_characteristic_kpa: float
    structural_floor_self_weight_kpa: float = 0.0
    precombined_uls_without_floor_self_weight_kpa: float = 0.0
    precombined_sls_without_floor_self_weight_kpa: float = 0.0

    @property
    def permanent_factor(self) -> float:
        return gravity_uls_factors(self.code_family)[0]

    @property
    def variable_factor(self) -> float:
        return gravity_uls_factors(self.code_family)[1]

    @property
    def total_dead_characteristic_kpa(self) -> float:
        return self.dead_characteristic_kpa + self.structural_floor_self_weight_kpa

    @property
    def uls_dead_kpa(self) -> float:
        return self.permanent_factor * self.total_dead_characteristic_kpa

    @property
    def uls_live_kpa(self) -> float:
        return self.variable_factor * self.live_characteristic_kpa

    @property
    def uls_total_kpa(self) -> float:
        if self.dead_characteristic_kpa > 0.0 or self.live_characteristic_kpa > 0.0:
            return self.uls_dead_kpa + self.uls_live_kpa
        return (
            self.precombined_uls_without_floor_self_weight_kpa
            + self.permanent_factor * self.structural_floor_self_weight_kpa
        )

    @property
    def sls_dead_kpa(self) -> float:
        return self.total_dead_characteristic_kpa

    @property
    def sls_live_kpa(self) -> float:
        return self.live_characteristic_kpa

    @property
    def sls_total_kpa(self) -> float:
        if self.dead_characteristic_kpa > 0.0 or self.live_characteristic_kpa > 0.0:
            return self.sls_dead_kpa + self.sls_live_kpa
        return (
            self.precombined_sls_without_floor_self_weight_kpa
            + self.structural_floor_self_weight_kpa
        )


def area_design_loads_from_floor_row(
    row: Mapping[str, Any],
    *,
    structural_floor_self_weight_kpa: float,
) -> AreaDesignLoads:
    unit = row.get("unit", row.get("unit_system", "metric"))
    code = normalize_code_family(
        row.get("selected_code", row.get("requested_code", row.get("code_family"))),
        unit_hint=unit,
    )
    dead = float(row.get("demand_sdl_kpa", 0.0) or 0.0)
    live = float(row.get("demand_ll_kpa", 0.0) or 0.0)
    return AreaDesignLoads(
        code_family=code,
        dead_characteristic_kpa=max(dead, 0.0),
        live_characteristic_kpa=max(live, 0.0),
        structural_floor_self_weight_kpa=max(float(structural_floor_self_weight_kpa or 0.0), 0.0),
        precombined_uls_without_floor_self_weight_kpa=max(
            float(row.get("demand_factored_load_kpa", 0.0) or 0.0), 0.0
        ),
        precombined_sls_without_floor_self_weight_kpa=max(
            float(row.get("demand_total_unfactored_kpa", 0.0) or 0.0), 0.0
        ),
    )
