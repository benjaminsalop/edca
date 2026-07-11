from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MATERIAL_MAP: dict[str, str] = {
    "concrete": "concrete",
    "rebar": "rebar",
    "screed": "screed",
    "structural_steel": "steel",
    "timber": "timber",
}

COMPONENT_MAP: dict[str, str] = {
    "floor": "floor",
    "beam": "primary_beam",
    "sec_beam": "secondary_beam",
    "column": "column",
    "lateral": "lateral",
}

STATUS_SOURCE: dict[str, str] = {
    "floor": "floor_component_status",
    "beam": "beam_component_status",
    "sec_beam": "sec_beam_component_status",
    "column": "column_component_status",
    "lateral": "lateral_component_status",
}

FAILURE_STATUSES = {
    "no_feasible_candidate",
    "quantity_failed",
    "secondary_spacing_unverified",
    "missing_required_component",
    "failed",
}


def _blank_series(df: pd.DataFrame, value: Any = "") -> pd.Series:
    return pd.Series(value, index=df.index)


def _num(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _str_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return _blank_series(df)
    return df[col].fillna("").astype(str)


def _status(df: pd.DataFrame, component: str) -> pd.Series:
    return _str_col(df, STATUS_SOURCE[component]).str.strip().str.lower()


def _bool_col(df: pd.DataFrame, col: str, default: bool = False) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    raw = df[col]
    if raw.dtype == bool:
        return raw.fillna(default).astype(bool)
    mapped = raw.astype(str).str.strip().str.lower().map(
        {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    )
    return mapped.fillna(default).astype(bool)


def _material_id_present(df: pd.DataFrame, component: str, source_material: str) -> pd.Series:
    col = f"{component}_{source_material}_material_id"
    if col not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    raw = df[col].fillna("").astype(str).str.strip().str.lower()
    return ~raw.isin({"", "nan", "none", "null"})


def _quantity_kg_or_m3(
    assemblies: pd.DataFrame,
    *,
    component: str,
    source_material: str,
    kind: str,
    normalization_area_m2: float,
) -> pd.Series:
    source = _num(assemblies, f"{component}_{source_material}_{kind}_per_m2") * normalization_area_m2
    status = _status(assemblies, component)
    failed = status.isin(FAILURE_STATUSES) | status.str.contains("failed", na=False)
    not_required = status.eq("not_required")
    complete = _bool_col(assemblies, "assembly_complete", default=True)
    present = _material_id_present(assemblies, component, source_material)

    out = source.copy()
    out = out.where(~not_required, 0.0)
    out = out.where(~(source.isna() & ~present & complete & ~failed & ~not_required), 0.0)
    out = out.where(~failed, np.nan)
    return out


def build_assembly_mass_summary(
    assemblies: pd.DataFrame,
    *,
    total_gfa_m2: float | None = None,
    case_id: str | None = None,
) -> pd.DataFrame:
    """Build an assembly-level mass/volume report from final assembly rows only.

    Material mapping:
    - ``structural_steel`` source columns are reported as ``steel``.
    - ``rebar`` remains separate from ``steel`` to avoid double counting.
    - ``pt`` is intentionally excluded from the five requested material totals.

    Component mapping:
    - source ``beam`` columns are reported as ``primary_beam``.
    - source ``sec_beam`` columns are reported as ``secondary_beam``.
    """
    if assemblies.empty:
        return pd.DataFrame()

    area = float(total_gfa_m2 or 0.0)
    out = pd.DataFrame(index=assemblies.index)
    out["case_id"] = case_id or ""
    out["assembly_id"] = assemblies.index
    out["normalization_area_m2"] = area
    out["rank"] = assemblies["rank_carbon"] if "rank_carbon" in assemblies.columns else np.nan

    identity_cols = [
        "rank_carbon",
        "structural_class",
        "assembly_family",
        "floor_family",
        "floor_variant",
        "beam_family",
        "beam_variant",
        "secondary_beam_family",
        "secondary_beam_variant",
        "column_family",
        "column_variant",
        "lateral_family",
        "lateral_variant",
        "requested_code",
        "selected_code",
        "code_verified",
        "strict_validation",
        "assembly_complete",
        "eligible_for_ranking",
        "assembly_rejection_reason",
        "total_embodied_carbon_per_m2",
    ]
    for col in identity_cols:
        if col in assemblies.columns:
            out[col] = assemblies[col]
        else:
            out[col] = np.nan if col.endswith("_per_m2") or col in {"rank_carbon"} else ""

    out["gfa_m2"] = area

    for source_component, output_component in COMPONENT_MAP.items():
        status_col = STATUS_SOURCE[source_component]
        output_status_col = (
            "primary_beam_component_status"
            if output_component == "primary_beam"
            else "secondary_beam_component_status"
            if output_component == "secondary_beam"
            else f"{output_component}_component_status"
        )
        out[output_status_col] = assemblies[status_col] if status_col in assemblies.columns else ""

        for source_material, output_material in {**MATERIAL_MAP, "pt": "pt"}.items():
            for kind, suffix in (("mass", "kg"), ("volume", "m3")):
                out[f"{output_component}_{output_material}_{kind}_{suffix}"] = _quantity_kg_or_m3(
                    assemblies,
                    component=source_component,
                    source_material=source_material,
                    kind=kind,
                    normalization_area_m2=area,
                )

    complete = _bool_col(assemblies, "assembly_complete", default=True)
    # "pt" is reported alongside the five requested material totals (its own
    # component/total columns below) but is deliberately excluded from
    # total_material_mass_kg/total_material_volume_m3 to preserve that
    # five-material grand total unchanged for existing consumers.
    for output_material in list(MATERIAL_MAP.values()) + ["pt"]:
        mass_cols = [
            f"{component}_{output_material}_mass_kg"
            for component in COMPONENT_MAP.values()
        ]
        volume_cols = [
            f"{component}_{output_material}_volume_m3"
            for component in COMPONENT_MAP.values()
        ]
        out[f"{output_material}_mass_kg"] = out[mass_cols].sum(axis=1, min_count=1)
        out[f"{output_material}_volume_m3"] = out[volume_cols].sum(axis=1, min_count=1)
        out[f"{output_material}_mass_kg"] = out[f"{output_material}_mass_kg"].where(complete, np.nan)
        out[f"{output_material}_volume_m3"] = out[f"{output_material}_volume_m3"].where(complete, np.nan)

    mass_total_cols = [f"{material}_mass_kg" for material in MATERIAL_MAP.values()]
    volume_total_cols = [f"{material}_volume_m3" for material in MATERIAL_MAP.values()]
    out["total_material_mass_kg"] = out[mass_total_cols].sum(axis=1, min_count=1).where(complete, np.nan)
    out["total_material_volume_m3"] = out[volume_total_cols].sum(axis=1, min_count=1).where(complete, np.nan)

    return out


def write_assembly_mass_summary(
    assemblies: pd.DataFrame,
    path: str | Path,
    *,
    total_gfa_m2: float | None = None,
    case_id: str | None = None,
) -> pd.DataFrame:
    summary = build_assembly_mass_summary(
        assemblies,
        total_gfa_m2=total_gfa_m2,
        case_id=case_id,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)
    return summary
