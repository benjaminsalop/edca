from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from edca_code.scripts.core.design_results import AssemblyDesignResult, ComponentDesignResult

logger = logging.getLogger(__name__)

# Unit conversion: 1 m² = 10.7639 ft²  →  convert ft³/ft² → ft³/m²
_FT2_PER_M2: float = 1.0 / (0.3048 ** 2)  # ≈ 10.7639


def _dbg_enabled(explicit: bool | None = None) -> bool:
    if explicit is True:
        return True
    if explicit is False:
        return False
    if str(os.getenv("EDCA_DEBUG", "")).strip() in {"1", "true", "TRUE", "yes", "YES"}:
        return True
    return bool(getattr(logger, "isEnabledFor", lambda *_: False)(logging.DEBUG))


def _safe_float_bom(x: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(x):
            return float(default)
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return float(default)


def bom_per_m2_from_system_row(system_row: pd.Series) -> Dict[str, float]:
    """
    Compute a basic BOM (per m2) for a single system variant row.
    Returns a dict mapping material_key -> quantity per m2.

    BOM key convention:
      - volumetric: "<category>:<material_id>"     (e.g., concrete, timber, screed)
      - mass-based: "<category>_kg:<material_id>"  (e.g., steel_kg, rebar_kg, pt_kg)
      - volumetric steel-like: "<category>_m3:<material_id>" (fallback if only volume exists)
    """
    bom: Dict[str, float] = {}

    def _clean_mat_id(v: Any, default: str | None = None) -> str | None:
        if v is None:
            return default
        try:
            if pd.isna(v):
                return default
        except Exception:
            pass
        s = str(v).strip()
        if not s or s.lower() == "nan":
            return default
        return s

    def _first_positive(cols: List[str]) -> tuple[float, str | None]:
        for c in cols:
            if c in system_row.index:
                v = _safe_float_bom(system_row.get(c), 0.0)
                if v > 0.0:
                    return float(v), c
        return 0.0, None

    def _depth_m(col: str) -> float:
        v = _safe_float_bom(system_row.get(col), 0.0)
        if v > 5.0:
            v = v / 1000.0
        return max(v, 0.0)

    def _screed_or_topping_depth_m() -> float:
        explicit_volume = _safe_float_bom(system_row.get("screed_volume", 0.0))
        screed = _depth_m("screed_depth")
        slab = _depth_m("slab_depth")
        rib = _depth_m("rib_depth")
        overall = _depth_m("overall_depth")
        floor_type = str(system_row.get("floor_type", "") or "").strip().lower()
        wants_screed = (
            screed > 0.0
            or explicit_volume > 0.0
            or str(system_row.get("material_topping_id", "") or "").strip().lower() not in {"", "nan", "none"}
            or str(system_row.get("requires_screed", "") or "").strip().lower() in {"true", "1", "yes", "y"}
            or str(system_row.get("requires_topping", "") or "").strip().lower() in {"true", "1", "yes", "y"}
        )
        if not wants_screed:
            return 0.0

        if overall > 0.0 and slab > 0.0:
            structural_depth = slab + (rib if floor_type in {"beam_block", "joist_slab", "waffle_slab"} else 0.0)
            implied = overall - structural_depth
            if implied > 0.0:
                declared = max(screed, explicit_volume)
                if declared > 0.0:
                    return min(declared, implied)
                return implied

        return explicit_volume if explicit_volume > 0.0 else screed

    def _add_steel_like(
        *,
        category_base: str,
        material_id_col: str,
        default_mat_id: str,
        mass_cols: List[str],
        vol_cols: List[str],
        vol_scale: float = 1.0,
    ) -> None:
        mat_id = _clean_mat_id(system_row.get(material_id_col), default=default_mat_id)

        mass_val, _ = _first_positive(mass_cols)
        if mass_val > 0.0 and mat_id:
            bom[f"{category_base}_kg:{mat_id}"] = mass_val
            return

        vol_val, _ = _first_positive(vol_cols)
        if vol_val > 0.0 and mat_id:
            bom[f"{category_base}_m3:{mat_id}"] = vol_val * vol_scale
            return

    _row_unit = str(system_row.get("unit", "metric") or "metric").strip().lower()
    _vol_scale = _FT2_PER_M2 if _row_unit == "imperial" else 1.0

    # --- concrete volume (explicit)
    conc_m3_per_m2 = _safe_float_bom(system_row.get("concrete_volume", 0.0)) * _vol_scale
    mat_conc = _clean_mat_id(system_row.get("material_concrete_id"), default="concrete")
    if conc_m3_per_m2 > 0.0 and mat_conc:
        bom[f"concrete:{mat_conc}"] = conc_m3_per_m2

    # --- screed / topping
    screed_m = _screed_or_topping_depth_m()

    if screed_m > 0.0:
        screed_mat = (
            _clean_mat_id(system_row.get("material_screed_id"))
            or _clean_mat_id(system_row.get("material_topping_id"))
            or "screed"
        )
        bom[f"screed:{screed_mat}"] = bom.get(f"screed:{screed_mat}", 0.0) + screed_m

    # --- structural steel
    _add_steel_like(
        category_base="steel",
        material_id_col="material_steel_id",
        default_mat_id="steel",
        mass_cols=["steel_mass_per_m2", "steel_kg_per_m2", "steel_mass", "steel_kg"],
        vol_cols=["steel_volume", "steel_m3_per_m2", "steel_m3"],
        vol_scale=_vol_scale,
    )

    # --- rebar
    _add_steel_like(
        category_base="rebar",
        material_id_col="material_rebar_id",
        default_mat_id="rebar",
        mass_cols=["rebar_mass_per_m2", "rebar_kg_per_m2", "rebar_mass", "rebar_kg"],
        vol_cols=["rebar_volume", "rebar_m3_per_m2", "rebar_m3"],
        vol_scale=_vol_scale,
    )

    # --- PT steel / tendons (PT volumes are metric regardless of system unit)
    _add_steel_like(
        category_base="pt",
        material_id_col="material_pt_id",
        default_mat_id="pt",
        mass_cols=["pt_mass_per_m2", "pt_kg_per_m2", "pt_mass", "pt_kg"],
        vol_cols=["pt_volume", "pt_m3_per_m2", "pt_m3"],
        vol_scale=1.0,  # already m³/m²; never apply imperial ft²/m² multiplier
    )

    # --- timber
    timber_m3 = _safe_float_bom(system_row.get("timber_volume", 0.0))
    timber_mat = _clean_mat_id(system_row.get("material_timber_id"), default="timber")
    if timber_m3 > 0.0 and timber_mat:
        bom[f"timber:{timber_mat}"] = timber_m3

    if _dbg_enabled(None):
        try:
            logger.debug(
                "[debug] BOM per m2: system_variant=%s keys=%s",
                system_row.get("system_variant", None),
                sorted(list(bom.keys()))
            )
        except Exception:
            logger.exception("[debug] takeoff BOM debug failed")

    return bom


@dataclass(slots=True)
class TakeoffLine:
    category: str
    material_id: str
    quantity: float
    unit: str
    source_component_id: str | None = None


@dataclass(slots=True)
class TakeoffResult:
    candidate_id: str
    lines: list[TakeoffLine]

    @property
    def totals_by_material(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for line in self.lines:
            key = f"{line.material_id}|{line.unit}"
            totals[key] = totals.get(key, 0.0) + line.quantity
        return totals


class TakeoffEngine:
    def build_component_takeoff(self, component: ComponentDesignResult) -> list[TakeoffLine]:
        lines: list[TakeoffLine] = []
        payload = component.takeoff or {}
        for item in payload.get("lines", []):
            material_id = str(item.get("material_id") or "").strip()
            if not material_id:
                continue
            lines.append(
                TakeoffLine(
                    category=str(item.get("category") or component.component_type),
                    material_id=material_id,
                    quantity=float(item.get("quantity") or 0.0),
                    unit=str(item.get("unit") or "kg"),
                    source_component_id=component.component_id,
                )
            )
        return lines

    def build_assembly_takeoff(self, assembly: AssemblyDesignResult) -> TakeoffResult:
        lines: list[TakeoffLine] = []
        for component in assembly.component_results:
            lines.extend(self.build_component_takeoff(component))
        return TakeoffResult(candidate_id=assembly.candidate_id, lines=lines)


def takeoff_result_to_rows(result: TakeoffResult) -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": result.candidate_id,
            "category": line.category,
            "material_id": line.material_id,
            "quantity": line.quantity,
            "unit": line.unit,
            "source_component_id": line.source_component_id,
        }
        for line in result.lines
    ]
