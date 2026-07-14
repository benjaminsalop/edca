from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml


MATERIALS = ("concrete", "structural_steel", "rebar", "pt", "timber", "screed")
COMPONENTS = ("floor", "beam", "sec_beam", "column", "lateral", "total")


def load_validation_profile(raw_profile: Any, *, base_dir: str | Path | None = None) -> dict[str, Any]:
    """Load an optional row-mapping profile from a dict or YAML path."""
    if raw_profile is None:
        return {}
    if isinstance(raw_profile, Mapping):
        return dict(raw_profile)
    profile_path = Path(str(raw_profile)).expanduser()
    if not profile_path.is_absolute() and base_dir is not None:
        profile_path = Path(base_dir) / profile_path
    if not profile_path.exists():
        raise FileNotFoundError(f"Validation profile not found: {profile_path}")
    with profile_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Validation profile must be a mapping: {profile_path}")
    return data


def build_validation_line_items(
    assemblies: pd.DataFrame,
    *,
    total_gfa_m2: float,
    profile: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Return row-level mass outputs suitable for reference validation.

    With no profile, this emits every non-zero component/material mass field from
    ``summary_assemblies_ranked.csv``. With a profile, each line item can select
    an exact EDCA field and optional reference mass.
    """
    if assemblies is None or assemblies.empty:
        return pd.DataFrame()
    profile = profile or {}
    line_items = profile.get("line_items")
    if isinstance(line_items, list) and line_items:
        return _profiled_items(assemblies, total_gfa_m2=total_gfa_m2, line_items=line_items)
    return _generic_items(assemblies, total_gfa_m2=total_gfa_m2)


def write_validation_line_items(
    assemblies: pd.DataFrame,
    out_path: str | Path,
    *,
    total_gfa_m2: float,
    profile: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    items = build_validation_line_items(assemblies, total_gfa_m2=total_gfa_m2, profile=profile)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items.to_csv(out_path, index=False)
    return items


def _verification_fields(asm: pd.Series) -> dict[str, Any]:
    """Extract code_verified, secondary_spacing_status, verification_exclusion_reason from an assembly row."""
    code_verified = bool(asm.get("code_verified", True))
    sec_status = str(asm.get("secondary_spacing_status") or "")
    if not code_verified and sec_status == "DECK_SPAN_CAPACITY_UNAVAILABLE":
        verif_excl = "UNVERIFIED_SECONDARY_BEAM_SPACING"
    elif not code_verified:
        verif_excl = "UNVERIFIED"
    else:
        verif_excl = ""
    return {
        "code_verified": code_verified,
        "secondary_spacing_status": sec_status,
        "verification_exclusion_reason": verif_excl,
    }


def _generic_items(assemblies: pd.DataFrame, *, total_gfa_m2: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    id_cols = [
        "rank_carbon",
        "structural_class",
        "assembly_family",
        "floor_variant",
        "beam_variant",
        "secondary_beam_variant",
        "column_variant",
        "lateral_variant",
    ]
    for asm_idx, asm in assemblies.iterrows():
        asm_meta = {c: asm.get(c) for c in id_cols if c in assemblies.columns}
        _verif = _verification_fields(asm)
        for component in COMPONENTS:
            for material in MATERIALS:
                field = f"{component}_{material}_mass_per_m2"
                if field not in assemblies.columns:
                    continue
                raw_val = asm.get(field)
                # Skip NaN: means component is not_required, not a genuine zero (item 2)
                if _maybe_num(raw_val) is None:
                    continue
                mass_per_m2 = _num(raw_val)
                if abs(mass_per_m2) <= 1e-12:
                    continue
                rows.append({
                    **asm_meta,
                    "assembly_row": int(asm_idx),
                    "line_item_id": f"{component}:{material}",
                    "component": component,
                    "material_category": material,
                    "material_id": _material_id(asm, component, material),
                    "edca_field": field,
                    "mass_per_m2": mass_per_m2,
                    "mass_t": mass_per_m2 * float(total_gfa_m2 or 0.0) / 1000.0,
                    "total_gfa_m2": float(total_gfa_m2 or 0.0),
                    **_verif,
                })
    return pd.DataFrame(rows)


def _profiled_items(
    assemblies: pd.DataFrame,
    *,
    total_gfa_m2: float,
    line_items: list[Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for asm_idx, asm in assemblies.iterrows():
        for item in line_items:
            if not isinstance(item, Mapping):
                continue
            field = str(item.get("edca_field") or "").strip()
            component = str(item.get("component") or _component_from_field(field) or "").strip()
            material = str(item.get("material_category") or _material_from_field(field) or "").strip()
            if not field or field not in assemblies.columns:
                mass_per_m2 = 0.0
            else:
                mass_per_m2 = _num(asm.get(field))
            scale = _num(item.get("scale"), 1.0)
            storey_fraction = _num(item.get("storey_fraction"), 1.0)
            mass_t = mass_per_m2 * float(total_gfa_m2 or 0.0) * scale * storey_fraction / 1000.0
            ref_mass_t = _maybe_num(item.get("reference_mass_t"))
            err_pct = None
            if ref_mass_t is not None and abs(ref_mass_t) > 1e-12:
                err_pct = (mass_t - ref_mass_t) / ref_mass_t * 100.0
            rows.append({
                "assembly_row": int(asm_idx),
                "rank_carbon": asm.get("rank_carbon"),
                "structural_class": asm.get("structural_class"),
                "assembly_family": asm.get("assembly_family"),
                "line_item_id": item.get("line_item_id") or item.get("id") or f"{component}:{material}",
                "reference_label": item.get("reference_label") or item.get("label"),
                "component": component,
                "material_category": material,
                "material_id": item.get("material_id") or _material_id(asm, component, material),
                "edca_field": field,
                "mass_per_m2": mass_per_m2,
                "mass_t": mass_t,
                "reference_mass_t": ref_mass_t,
                "pct_error": err_pct,
                "within_plus_minus_10_pct": None if err_pct is None else abs(err_pct) <= 10.0,
                "preferred_underestimate_band": None if err_pct is None else (-10.0 <= err_pct <= 5.0),
                "total_gfa_m2": float(total_gfa_m2 or 0.0),
                "scale": scale,
                "storey_fraction": storey_fraction,
                **_verification_fields(asm),
            })
    return pd.DataFrame(rows)


def _component_from_field(field: str) -> str | None:
    for component in COMPONENTS:
        if field.startswith(f"{component}_"):
            return component
    return None


def _material_from_field(field: str) -> str | None:
    marker = "_mass_per_m2"
    if not field.endswith(marker):
        return None
    component = _component_from_field(field)
    if not component:
        return None
    return field[len(component) + 1:-len(marker)]


def _material_id(row: pd.Series, component: str, material: str) -> str:
    col = f"{component}_{material}_material_id"
    raw = row.get(col, "")
    raw_s = str(raw or "").strip()
    if raw_s.lower() in {"", "nan", "none"}:
        return ""
    return raw_s


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _maybe_num(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
