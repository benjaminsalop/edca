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
    from .physical_quantity_provisions import floor_physical_quantity_status

    physical_status = floor_physical_quantity_status(system_row)
    if not physical_status.supported:
        raise ValueError(
            "Unsupported physical quantity: "
            f"{physical_status.status} ({physical_status.evidence})"
        )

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

        # If screed_volume is explicitly set in the catalog, trust it directly.
        # Do NOT cap by (overall - slab): overall_depth may represent the structural
        # depth only (e.g. CLT + services void) while screed sits on top independently.
        if explicit_volume > 0.0:
            return explicit_volume

        # Timber-floor screed is an explicit build-up input in V3.  Its stated
        # depth is not capped by a catalogued ``overall_depth`` because that
        # field may describe only the structural panel / services zone.
        if floor_type in {"clt_floor", "lvl_panel", "solid_plank", "thermal_floor"} and screed > 0.0:
            return screed

        if overall > 0.0 and slab > 0.0:
            structural_depth = slab + (rib if floor_type in {"beam_block", "joist_slab", "waffle_slab"} else 0.0)
            implied = overall - structural_depth
            if implied > 0.0:
                if screed > 0.0:
                    return min(screed, implied)
                return implied

        return screed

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

        # A physical volume is the authoritative geometry/takeoff quantity.
        # If a row also retains a derived or stale mass field, emit the volume
        # and let the material-density layer perform mass = volume * density.
        # vol_scale preserves the existing metric/imperial volume guards.
        vol_val, _ = _first_positive(vol_cols)
        if vol_val > 0.0 and mat_id:
            bom[f"{category_base}_m3:{mat_id}"] = vol_val * vol_scale
            return

        mass_val, _ = _first_positive(mass_cols)
        if mass_val > 0.0 and mat_id:
            bom[f"{category_base}_kg:{mat_id}"] = mass_val
            return

    _row_unit = str(system_row.get("unit", "metric") or "metric").strip().lower()
    _volume_unit = str(system_row.get("volume_unit", "") or "").strip().lower()
    _vol_scale = 0.3048 if (_volume_unit == "ft3" or (_volume_unit == "" and _row_unit in ("imperial", "ft"))) else 1.0

    # --- concrete volume (explicit or geometry-derived floor systems)
    conc_m3_per_m2 = _safe_float_bom(system_row.get("concrete_volume", 0.0)) * _vol_scale
    floor_type = str(system_row.get("floor_type", "") or "").strip().lower()
    # Composite deck V3: sheet mass comes from the declared product; concrete
    # comes from a manufacturer table or documented trapezoid geometry.  The
    # legacy scalar and universal 0.50 fallback are deliberately not used.
    composite_fields = ("concrete_above_deck_volume", "concrete_in_deck_flutes_volume")
    if floor_type == "composite_deck":
        from .composite_geometry import concrete_breakdown
        def _composite_depth_m(col: str) -> float:
            value = _safe_float_bom(system_row.get(col), 0.0)
            if value <= 0:
                return 0.0
            if _row_unit in {"imperial", "ft"}:
                return value * 0.3048
            return value / 1000.0 if value > 5.0 else value
        if all(c in system_row.index and not pd.isna(system_row.get(c)) for c in composite_fields):
            above = _safe_float_bom(system_row.get(composite_fields[0])) * _vol_scale
            flutes = _safe_float_bom(system_row.get(composite_fields[1])) * _vol_scale
        else:
            deck_depth = _composite_depth_m("deck_profile_depth_m") or _composite_depth_m("deck_depth") or _composite_depth_m("rib_depth")
            # In the legacy deck catalog, slab_depth is the topping depth above
            # the profiled sheet; overall_depth includes the sheet/profile and
            # must not be differenced again.
            above = _composite_depth_m("slab_depth")
            top = _depth_m("deck_top_width_m")
            bottom = _depth_m("deck_bottom_width_m")
            pitch = _depth_m("deck_pitch_m")
            table_fill = _safe_float_bom(system_row.get("deck_flute_fill_m3_per_m2"), 0.0)
            if table_fill > 0.0:
                flutes = table_fill
            elif min(top, bottom, pitch) > 0.0:
                flutes = deck_depth * ((top + bottom) / 2.0) / pitch
            else:
                raise ValueError("composite deck requires manufacturer flute fill or documented geometry")
        composite = concrete_breakdown(above_deck_m3_per_m2=above, deck_flutes_m3_per_m2=flutes)
        conc_m3_per_m2 = composite.total_m3_per_m2
    waffle_fields = ("top_slab_depth", "rib_width", "rib_spacing_x", "rib_spacing_y")
    if floor_type == "waffle_slab" and all(_safe_float_bom(system_row.get(c), 0.0) > 0 for c in waffle_fields):
        from .waffle_geometry import WaffleGeometry, volume_per_area
        top = _depth_m("top_slab_depth")
        total_depth = _depth_m("overall_depth") or _depth_m("slab_depth")
        overall = _depth_m("overall_depth") or _depth_m("slab_depth")
        from .waffle_geometry import preliminary_solid_zone_fraction
        solid = preliminary_solid_zone_fraction(
            span_x_m=_safe_float_bom(system_row.get("project_span_x_m")),
            span_y_m=_safe_float_bom(system_row.get("project_span_y_m")),
            spacing_x_m=_depth_m("rib_spacing_x"), spacing_y_m=_depth_m("rib_spacing_y"),
            floor_area_m2=_safe_float_bom(system_row.get("project_floor_area_m2")),
            interior_columns=int(_safe_float_bom(system_row.get("project_interior_column_count"), 1.0)),
            edge_columns=int(_safe_float_bom(system_row.get("project_edge_column_count"), 0.0)),
            corner_columns=int(_safe_float_bom(system_row.get("project_corner_column_count"), 0.0)),
            override=(_safe_float_bom(system_row.get("project_solid_zone_fraction")) if _safe_float_bom(system_row.get("project_solid_zone_fraction")) > 0 else None),
        )
        published = _safe_float_bom(system_row.get("waffle_published_concrete_volume_m3_per_m2"), 0.0)
        if published > 0.0:
            # Manufacturer volume applies to the ribbed field.  Preserve the
            # frozen project-state solid-zone treatment separately.
            conc_m3_per_m2 = (1.0 - solid) * published + solid * overall
        else:
            conc_m3_per_m2 = volume_per_area(WaffleGeometry(
                top_thickness_m=top,
                rib_depth_below_top_m=max(0.0, total_depth - top),
                rib_width_m=_depth_m("rib_width"),
                rib_spacing_x_m=_depth_m("rib_spacing_x"),
                rib_spacing_y_m=_depth_m("rib_spacing_y"),
                solid_zone_fraction=solid,
            ))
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
        bom[f"screed:{screed_mat}"] = bom.get(f"screed:{screed_mat}", 0.0) + screed_m * _vol_scale

    # --- structural steel
    _add_steel_like(
        category_base="steel",
        material_id_col="material_steel_id",
        default_mat_id="steel",
        mass_cols=["steel_mass_per_m2", "steel_kg_per_m2", "steel_mass", "steel_kg"],
        vol_cols=["steel_volume", "steel_m3_per_m2", "steel_m3"],
        vol_scale=_vol_scale,
    )
    if floor_type == "composite_deck":
        deck_mass = _safe_float_bom(system_row.get("deck_sheet_mass_kg_per_m2"))
        deck_mat = _clean_mat_id(system_row.get("material_steel_id"), default="steel")
        if deck_mass > 0.0 and deck_mat:
            bom.pop(f"steel_m3:{deck_mat}", None)
            bom[f"steel_kg:{deck_mat}"] = deck_mass

    # --- rebar
    _add_steel_like(
        category_base="rebar",
        material_id_col="material_rebar_id",
        default_mat_id="rebar",
        mass_cols=["rebar_mass_per_m2", "rebar_kg_per_m2", "rebar_mass", "rebar_kg"],
        vol_cols=["rebar_volume_analytical", "rebar_volume", "rebar_m3_per_m2", "rebar_m3"],
        vol_scale=_vol_scale,
    )

    # --- PT steel / tendons
    # Legacy PT rows stored metric PT volumes even for imperial systems. The
    # normalized catalogs declare volume_unit, so use that when present.
    _pt_vol_scale = _vol_scale if _volume_unit else 1.0
    _add_steel_like(
        category_base="pt",
        material_id_col="material_pt_id",
        default_mat_id="pt",
        mass_cols=["pt_mass_per_m2", "pt_kg_per_m2", "pt_mass", "pt_kg"],
        vol_cols=["pt_volume", "pt_m3_per_m2", "pt_m3"],
        vol_scale=_pt_vol_scale,
    )

    # --- timber
    timber_m3 = _safe_float_bom(system_row.get("timber_volume", 0.0))
    timber_mat = _clean_mat_id(system_row.get("material_timber_id"), default="timber")
    if timber_m3 > 0.0 and timber_mat:
        bom[f"timber:{timber_mat}"] = timber_m3 * _vol_scale

    if floor_type == "clt_floor" and timber_m3 > 0.0 and timber_mat:
        # Stora Enso's product documentation gives approximately 470 kg/m3.
        # This is a quantity input, not a structural-size or calibration factor.
        bom.pop(f"timber:{timber_mat}", None)
        bom[f"timber_kg:{timber_mat}"] = timber_m3 * _vol_scale * 470.0

    if floor_type == "hollowcore":
        # Manufacturer declared panel mass replaces legacy concrete volume.
        panel_mass = _safe_float_bom(system_row.get("panel_mass_kg_per_m2"))
        panel_mat = _clean_mat_id(system_row.get("material_concrete_id"), default="concrete")
        bom.pop(f"concrete:{panel_mat}", None)
        if panel_mass > 0.0 and panel_mat:
            bom[f"concrete_kg:{panel_mat}"] = panel_mass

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


def _material_key_unit(material_type: str) -> str:
    if material_type.endswith("_kg") or material_type in {"steel_kg", "rebar_kg", "pt_kg"}:
        return "kg"
    if material_type in {"concrete", "timber", "screed", "deck"}:
        return "m3"
    if material_type.endswith("_m3") or material_type.endswith("m3"):
        return "m3"
    return "unknown"


def _materials_per_floor_dataframe_from_combined(
    combined_floor_boms: dict[int, dict[str, float]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for floor, bom in (combined_floor_boms or {}).items():
        for material_key, qty in (bom or {}).items():
            if not material_key or qty is None:
                continue
            material_type, material_id = (
                material_key.split(":", 1)
                if ":" in material_key
                else (material_key, "")
            )
            rows.append({
                "floor": int(floor),
                "material_key": material_key,
                "material_type": material_type,
                "material_id": material_id,
                "quantity": float(qty),
                "quantity_unit": _material_key_unit(material_type),
            })

    if not rows:
        return pd.DataFrame(columns=[
            "floor", "material_key", "material_type", "material_id",
            "quantity", "quantity_unit",
        ])
    return pd.DataFrame(rows).sort_values(
        ["floor", "material_type", "material_id"]
    ).reset_index(drop=True)


def materials_per_floor_csv(
    candidates_df: pd.DataFrame,
    materials_df: pd.DataFrame | None = None,
    out_fp: str | os.PathLike[str] | None = None,
    floor_area_lookup: dict[int, float] | None = None,
    mapping_system_to_floor: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Write a floor-level material quantity CSV from expanded winner rows.

    This compatibility wrapper is used by spans.expand_winners_and_write_materials_per_floor.
    It expects rows to contain at least floor, floor_area_m2, and component material
    quantities already normalised per m2.
    """
    if candidates_df is None or candidates_df.empty:
        df = _materials_per_floor_dataframe_from_combined({})
    else:
        work = candidates_df.copy()
        if "floor" not in work.columns:
            logger.warning("materials_per_floor_csv: missing floor column; returning empty frame")
            df = _materials_per_floor_dataframe_from_combined({})
        else:
            area_col = next(
                (c for c in ("floor_area_m2", "floor_area", "area_m2", "area", "plan_area")
                 if c in work.columns),
                None,
            )
            combined: dict[int, dict[str, float]] = {}
            for _, row in work.iterrows():
                try:
                    floor = int(row.get("floor"))
                except Exception:
                    continue
                area = _safe_float_bom(row.get(area_col), 0.0) if area_col else 0.0
                if floor_area_lookup and floor in floor_area_lookup:
                    area = _safe_float_bom(floor_area_lookup.get(floor), area)
                bom_m2 = bom_per_m2_from_system_row(row)
                floor_bom = combined.setdefault(floor, {})
                for key, qty_per_m2 in bom_m2.items():
                    floor_bom[key] = floor_bom.get(key, 0.0) + float(qty_per_m2) * area
            df = _materials_per_floor_dataframe_from_combined(combined)

    if out_fp:
        out_path = os.fspath(out_fp)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info("[takeoff] Wrote materials per-floor CSV: %s (rows=%d)", out_path, len(df))
    return df
