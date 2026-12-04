from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import csv
import json
import logging

from edca_code.scripts.core.design_results import AssemblyDesignResult, ComponentDesignResult
from edca_code.scripts.core.exceptions import RepositoryError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MaterialRecord:
    material_id: str
    material_class: str | None = None
    standard_or_grade: str | None = None
    density: float | None = None
    cost_per_kg: float | None = None
    cost_per_m3: float | None = None
    cost_per_m2: float | None = None
    ec_per_kg: float | None = None
    ec_per_m3: float | None = None
    ec_per_m2: float | None = None
    raw: dict[str, Any] | None = None


@dataclass(slots=True)
class BomLine:
    category: str
    material_id: str
    quantity: float
    unit: str
    source: str | None = None


@dataclass(slots=True)
class CarbonCostLine:
    category: str
    material_id: str
    quantity: float
    unit: str
    embodied_carbon: float
    cost: float
    source: str | None = None


class MaterialsTable:
    def __init__(self, records: dict[str, MaterialRecord]) -> None:
        self.records = records

    def get(self, material_id: str) -> MaterialRecord:
        try:
            return self.records[material_id]
        except KeyError as exc:
            raise RepositoryError(f"Unknown material_id '{material_id}'") from exc

    @classmethod
    def from_csv(cls, path: str | Path) -> "MaterialsTable":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Materials file not found: {path}")
        rows: list[dict] = []
        if path.suffix.lower() == ".parquet":
            import pandas as pd
            df = pd.read_parquet(path)
            rows = df.where(df.notna(), other=None).to_dict(orient="records")
        else:
            for enc in ("utf-8-sig", "latin-1", "cp1252"):
                try:
                    with path.open("r", encoding=enc, newline="") as handle:
                        rows = list(csv.DictReader(handle))
                    break
                except UnicodeDecodeError:
                    continue
        _LB_FT3_TO_KG_M3 = 16.01846

        records: dict[str, MaterialRecord] = {}
        for row in rows:
            material_id = str(row.get("material_id") or "").strip()
            if not material_id:
                continue
            density = _as_float(row.get("density"))
            if density is not None and str(row.get("unit") or "").strip().lower() == "imperial":
                density = density * _LB_FT3_TO_KG_M3
            records[material_id] = MaterialRecord(
                material_id=material_id,
                material_class=_clean_str(row.get("material_class")),
                standard_or_grade=_clean_str(row.get("standard_or_grade")),
                density=density,
                cost_per_kg=_first_float(row, ["cost_per_kg", "cost_mass"]),
                cost_per_m3=_first_float(row, ["cost_per_m3", "cost_volumetric"]),
                cost_per_m2=_first_float(row, ["cost_per_m2", "cost_areal"]),
                ec_per_kg=_first_float(row, ["ec_per_kg", "ec_a1a3_mass"]),
                ec_per_m3=_first_float(row, ["ec_per_m3", "ec_a1a3_volumetric"]),
                ec_per_m2=_first_float(row, ["ec_per_m2", "ec_a1a3_areal"]),
                raw=dict(row),
            )
        return cls(records)


class CarbonCostEngine:
    def __init__(self, materials: MaterialsTable) -> None:
        self.materials = materials

    def evaluate_bom(self, bom: Iterable[BomLine]) -> list[CarbonCostLine]:
        lines: list[CarbonCostLine] = []
        for line in bom:
            try:
                record = self.materials.get(line.material_id)
            except RepositoryError:
                logger.debug("Unknown material_id '%s' — skipping BOM line (category=%s)",
                             line.material_id, line.category)
                continue
            try:
                embodied_carbon = self._evaluate_intensity(record, line.quantity, line.unit, kind="carbon")
                cost = self._evaluate_intensity(record, line.quantity, line.unit, kind="cost")
            except RepositoryError as exc:
                logger.debug("Cannot evaluate intensity for material '%s': %s", line.material_id, exc)
                continue
            lines.append(
                CarbonCostLine(
                    category=line.category,
                    material_id=line.material_id,
                    quantity=line.quantity,
                    unit=line.unit,
                    embodied_carbon=embodied_carbon,
                    cost=cost,
                    source=line.source,
                )
            )
        return lines

    def evaluate_component(self, result: ComponentDesignResult) -> list[CarbonCostLine]:
        return self.evaluate_bom(_extract_bom_lines(result))

    def evaluate_assembly(self, result: AssemblyDesignResult) -> tuple[list[CarbonCostLine], dict[str, float]]:
        bom: list[BomLine] = []
        for component in result.component_results:
            bom.extend(_extract_bom_lines(component))
        lines = self.evaluate_bom(bom)
        totals = {
            "carbon_total": sum(line.embodied_carbon for line in lines),
            "cost_total": sum(line.cost for line in lines),
        }
        return lines, totals

    def _evaluate_intensity(self, record: MaterialRecord, quantity: float, unit: str, *, kind: str) -> float:
        if quantity == 0:
            return 0.0
        if kind == "carbon":
            per_kg = record.ec_per_kg
            per_m3 = record.ec_per_m3
            per_m2 = record.ec_per_m2
        else:
            per_kg = record.cost_per_kg
            per_m3 = record.cost_per_m3
            per_m2 = record.cost_per_m2

        unit_norm = unit.strip().lower()
        if unit_norm in {"kg", "kilogram", "kilograms"}:
            if per_kg is None:
                raise RepositoryError(f"Material '{record.material_id}' missing per-kg {kind} intensity")
            return quantity * per_kg
        if unit_norm in {"m3", "cubic_meter", "cubic_metre"}:
            if per_m3 is not None:
                return quantity * per_m3
            # Fallback: convert m³ → kg via density, then apply per-kg intensity.
            if per_kg is not None and record.density is not None:
                return quantity * record.density * per_kg
            raise RepositoryError(
                f"Material '{record.material_id}' has no per-m3 {kind} intensity "
                f"and cannot auto-convert (missing density or per-kg intensity)"
            )
        if unit_norm in {"m2", "square_meter", "square_metre"}:
            if per_m2 is None:
                raise RepositoryError(f"Material '{record.material_id}' missing per-m2 {kind} intensity")
            return quantity * per_m2
        raise RepositoryError(f"Unsupported BOM unit '{unit}' for material '{record.material_id}'")


def assembly_result_to_summary_row(result: AssemblyDesignResult, totals: dict[str, float]) -> dict[str, Any]:
    return {
        "candidate_id": result.candidate_id,
        "pass_overall": result.pass_overall,
        "governing_utilization": result.governing_utilization,
        "governing_limit_state": result.governing_limit_state,
        "carbon_total": totals.get("carbon_total", 0.0),
        "cost_total": totals.get("cost_total", 0.0),
        "warnings": len(result.warnings),
    }


def write_carbon_cost_report(
    result: AssemblyDesignResult,
    lines: list[CarbonCostLine],
    totals: dict[str, float],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines_path = out_dir / f"{result.candidate_id}_carbon_cost_lines.json"
    summary_path = out_dir / f"{result.candidate_id}_carbon_cost_summary.json"
    with lines_path.open("w", encoding="utf-8") as handle:
        json.dump([line.__dict__ for line in lines], handle, indent=2)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(assembly_result_to_summary_row(result, totals), handle, indent=2)
    return lines_path, summary_path


def _extract_bom_lines(result: ComponentDesignResult) -> list[BomLine]:
    bom = result.takeoff or {}
    lines: list[BomLine] = []
    for item in bom.get("lines", []):
        material_id = str(item.get("material_id") or "").strip()
        if not material_id:
            continue
        lines.append(
            BomLine(
                category=str(item.get("category") or result.component_type),
                material_id=material_id,
                quantity=float(item.get("quantity") or 0.0),
                unit=str(item.get("unit") or "kg"),
                source=result.component_id,
            )
        )
    return lines


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _first_float(row: dict[str, Any], keys: list[str]) -> float | None:
    for key in keys:
        value = _as_float(row.get(key))
        if value is not None:
            return value
    return None


# ---------------------------------------------------------------------------
# Legacy standalone functions — migrated from core/old/carbon.py
# Used by run_edca.py via carbon_mod.load_materials_table(path) and
# carbon_mod.compute_assembly_carbon_from_bom(bom, materials_df).
# Do NOT rename or change signatures.
# ---------------------------------------------------------------------------

import pandas as _pd


def _safe_float_legacy(x: Any, default: float = 0.0) -> float:
    if x is None:
        return float(default)
    try:
        if _pd.isna(x):
            return float(default)
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return float(default)


def _material_a1a3_volumetric_legacy(material_row: "_pd.Series") -> float:
    if _pd.notna(material_row.get("ec_a1a3_volumetric")):
        return _safe_float_legacy(material_row["ec_a1a3_volumetric"])
    if _pd.notna(material_row.get("ec_a1a3_mass")) and _pd.notna(material_row.get("density")):
        return _safe_float_legacy(material_row["ec_a1a3_mass"]) * _safe_float_legacy(material_row["density"])
    return 0.0


def load_materials_table(path: str) -> "_pd.DataFrame":
    """Load materials properties table from CSV or Parquet."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Materials file not found: {p}")

    if p.suffix.lower() == ".parquet":
        df = _pd.read_parquet(p)
        if "material_id" in df.columns:
            df["material_id"] = df["material_id"].astype(str)
    else:
        df = _pd.read_csv(p, dtype={"material_id": str})

    required_candidates = ["ec_a1a3_volumetric", "ec_a1a3_mass"]
    if not any(c in df.columns for c in required_candidates):
        raise ValueError(f"Materials file missing A1-A3 columns (expected one of {required_candidates}): {p}")

    if "material_id" not in df.columns:
        raise ValueError(f"Materials file must contain 'material_id' column: {p}")

    to_numeric_cols = [
        "density", "ec_a1a3_volumetric", "ec_a1a3_mass",
        "ec_a4_per_ton_km", "transport_km", "ec_a5_mass",
        "cost_volumetric", "cost_mass",
    ]
    for c in to_numeric_cols:
        if c in df.columns:
            df[c] = _pd.to_numeric(df[c], errors="coerce")

    df = df.set_index("material_id", drop=False)

    if "density" not in df.columns:
        logger.warning("load_materials_table: 'density' column missing; volumetric<->mass conversions may fail.")
    return df


def compute_assembly_carbon_from_bom(
    bom: dict[str, float],
    materials_df: "_pd.DataFrame",
    include_a4_a5: bool = True,
    default_transport_km: float = 50.0,
) -> dict[str, Any]:
    """Compute carbon for an assembly BOM mapping '<category>:<material_id>' -> quantity."""
    if not isinstance(bom, dict):
        raise TypeError("BOM must be a dict mapping '<category>:<material_id>' -> quantity")

    per_material: list[dict[str, Any]] = []
    total_a1a3 = total_a4 = total_a5 = total_cost = 0.0

    def _parse_category(raw: str) -> tuple[str, str | None]:
        c = str(raw or "").strip()
        if c.endswith("_kg"):
            return c[:-3], "kg"
        if c.endswith("_m3"):
            return c[:-3], "m3"
        return c, None

    def _lookup(mid: str) -> "_pd.Series | None":
        try:
            row = materials_df.loc[mid]
        except Exception:
            return None
        if isinstance(row, _pd.DataFrame):
            return row.iloc[0]
        return row

    for key, raw_qty in bom.items():
        if ":" not in str(key):
            continue
        raw_category, mat_id = str(key).split(":", 1)
        category_base, qty_unit = _parse_category(raw_category)
        qty = _safe_float_legacy(raw_qty)
        if qty <= 0.0:
            continue

        mat_row = _lookup(mat_id)
        if mat_row is None:
            logger.warning("Material id '%s' not found in materials table", mat_id)
            per_material.append({"material_id": mat_id, "category": raw_category,
                "category_base": category_base, "qty_m3": 0.0, "qty_kg": 0.0,
                "a1a3": 0.0, "a4": 0.0, "a5": 0.0, "total": 0.0, "cost": 0.0})
            continue

        density = _safe_float_legacy(mat_row.get("density", 0.0))
        _mat_unit = str(mat_row.get("unit", "metric") or "metric").strip().lower()
        if _mat_unit == "imperial" and density > 0.0:
            density = density * 16.01846  # lb/ft³ → kg/m³
        if qty_unit == "kg":
            qty_kg = qty
            qty_m3 = (qty_kg / density) if density > 0.0 else 0.0
        elif qty_unit == "m3":
            qty_m3 = qty
            qty_kg = qty_m3 * density if density > 0.0 else 0.0
        else:
            qty_m3 = qty
            qty_kg = qty_m3 * density if density > 0.0 else 0.0

        a1a3 = 0.0
        ec_a1a3_mass = mat_row.get("ec_a1a3_mass")
        if qty_kg > 0.0 and _pd.notna(ec_a1a3_mass):
            a1a3 = _safe_float_legacy(ec_a1a3_mass) * qty_kg
        elif qty_m3 > 0.0:
            a1a3 = _material_a1a3_volumetric_legacy(mat_row) * qty_m3

        a4 = 0.0
        if include_a4_a5:
            a4_rate = _safe_float_legacy(mat_row.get("ec_a4_per_ton_km", mat_row.get("ec_a4_ton_km", 0.0)))
            # Repair 2026-12-04: materials.csv names this column
            # ``transport_distance``; previously only ``transport_km`` /
            # ``transport_distance_km`` were read, so every material silently
            # used ``default_transport_km``.
            t_km = default_transport_km
            for _tcol in ("transport_distance", "transport_km", "transport_distance_km"):
                _tv = mat_row.get(_tcol)
                if _pd.notna(_tv) and str(_tv).strip() != "":
                    t_km = _safe_float_legacy(_tv, default_transport_km)
                    break
            a4 = a4_rate * (qty_kg / 1000.0) * t_km

        a5 = 0.0
        if include_a4_a5:
            a5 = _safe_float_legacy(mat_row.get("ec_a5_mass", 0.0)) * qty_kg

        cost = 0.0
        has_cost_mass = _pd.notna(mat_row.get("cost_mass"))
        cost_vol_val = mat_row.get("cost_volumetric", mat_row.get("cost_volume"))
        has_cost_vol = _pd.notna(cost_vol_val)
        if qty_unit == "kg" and has_cost_mass:
            cost = _safe_float_legacy(mat_row.get("cost_mass")) * qty_kg
        elif has_cost_vol and qty_m3 > 0.0:
            cost = _safe_float_legacy(cost_vol_val) * qty_m3
        elif has_cost_mass and qty_kg > 0.0:
            cost = _safe_float_legacy(mat_row.get("cost_mass")) * qty_kg

        total = a1a3 + a4 + a5
        per_material.append({"material_id": mat_id, "category": raw_category,
            "category_base": category_base, "qty_m3": float(qty_m3), "qty_kg": float(qty_kg),
            "a1a3": float(a1a3), "a4": float(a4), "a5": float(a5),
            "total": float(total), "cost": float(cost)})
        total_a1a3 += a1a3
        total_a4 += a4
        total_a5 += a5
        total_cost += cost

    totals_by_category: dict[str, float] = {}
    totals_by_material_id: dict[str, float] = {}
    for row in per_material:
        cb = str(row.get("category_base", "") or "")
        mid = str(row.get("material_id", "") or "")
        tot = _safe_float_legacy(row.get("total", 0.0))
        if cb == "steel":
            totals_by_category["structural_steel"] = totals_by_category.get("structural_steel", 0.0) + tot
            totals_by_category["steel"] = totals_by_category.get("steel", 0.0) + tot
        elif cb == "rebar":
            totals_by_category["rebar"] = totals_by_category.get("rebar", 0.0) + tot
            totals_by_category["steel"] = totals_by_category.get("steel", 0.0) + tot
        elif cb == "pt":
            totals_by_category["pt"] = totals_by_category.get("pt", 0.0) + tot
            totals_by_category["steel"] = totals_by_category.get("steel", 0.0) + tot
        elif cb:
            totals_by_category[cb] = totals_by_category.get(cb, 0.0) + tot
        if mid:
            totals_by_material_id[mid] = totals_by_material_id.get(mid, 0.0) + tot

    overall_total = total_a1a3 + (total_a4 if include_a4_a5 else 0.0) + (total_a5 if include_a4_a5 else 0.0)
    return {
        "per_material": per_material,
        "totals": {"total_a1a3": float(total_a1a3), "total_a4": float(total_a4),
                   "total_a5": float(total_a5), "total": float(overall_total),
                   "total_cost": float(total_cost)},
        "totals_by_category": totals_by_category,
        "totals_by_material_id": totals_by_material_id,
    }
