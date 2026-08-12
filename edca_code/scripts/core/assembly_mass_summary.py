from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Frozen public interface. Downstream workbooks reference
# summary_assemblies_ranked_mass.csv by column name AND position. This list
# is the single source of truth for that file's header -- exact names, exact
# order, no additions/omissions/renames/reordering. Any new field belongs in
# a separate diagnostics/extended-output file, never appended or interleaved
# here. Do not reorder, "clean up", or regenerate this list from current
# DataFrame column order; it must only ever be edited by hand against an
# explicit, reviewed contract change.
SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA: list[str] = [
    "case_id", "assembly_id", "normalization_area_m2",
    "rank", "rank_carbon", "structural_class",
    "assembly_family", "floor_family", "floor_variant",
    "beam_family", "beam_variant", "secondary_beam_family",
    "secondary_beam_variant", "column_family", "column_variant",
    "lateral_family", "lateral_variant", "requested_code",
    "selected_code", "code_verified", "strict_validation",
    "assembly_complete", "eligible_for_ranking", "assembly_rejection_reason",
    "total_embodied_carbon_per_m2", "gfa_m2", "floor_component_status",
    "floor_concrete_mass_kg", "floor_concrete_volume_m3", "floor_rebar_mass_kg",
    "floor_rebar_volume_m3", "floor_screed_mass_kg", "floor_screed_volume_m3",
    "floor_steel_mass_kg", "floor_steel_volume_m3", "floor_timber_mass_kg",
    "floor_timber_volume_m3", "floor_pt_mass_kg", "floor_pt_volume_m3",
    "primary_beam_component_status", "primary_beam_concrete_mass_kg", "primary_beam_concrete_volume_m3",
    "primary_beam_rebar_mass_kg", "primary_beam_rebar_volume_m3", "primary_beam_screed_mass_kg",
    "primary_beam_screed_volume_m3", "primary_beam_steel_mass_kg", "primary_beam_steel_volume_m3",
    "primary_beam_timber_mass_kg", "primary_beam_timber_volume_m3", "primary_beam_pt_mass_kg",
    "primary_beam_pt_volume_m3", "secondary_beam_component_status", "secondary_beam_concrete_mass_kg",
    "secondary_beam_concrete_volume_m3", "secondary_beam_rebar_mass_kg", "secondary_beam_rebar_volume_m3",
    "secondary_beam_screed_mass_kg", "secondary_beam_screed_volume_m3", "secondary_beam_steel_mass_kg",
    "secondary_beam_steel_volume_m3", "secondary_beam_timber_mass_kg", "secondary_beam_timber_volume_m3",
    "secondary_beam_pt_mass_kg", "secondary_beam_pt_volume_m3", "column_component_status",
    "column_concrete_mass_kg", "column_concrete_volume_m3", "column_rebar_mass_kg",
    "column_rebar_volume_m3", "column_screed_mass_kg", "column_screed_volume_m3",
    "column_steel_mass_kg", "column_steel_volume_m3", "column_timber_mass_kg",
    "column_timber_volume_m3", "column_pt_mass_kg", "column_pt_volume_m3",
    "lateral_component_status", "lateral_concrete_mass_kg", "lateral_concrete_volume_m3",
    "lateral_rebar_mass_kg", "lateral_rebar_volume_m3", "lateral_screed_mass_kg",
    "lateral_screed_volume_m3", "lateral_steel_mass_kg", "lateral_steel_volume_m3",
    "lateral_timber_mass_kg", "lateral_timber_volume_m3", "lateral_pt_mass_kg",
    "lateral_pt_volume_m3", "concrete_mass_kg", "concrete_volume_m3",
    "rebar_mass_kg", "rebar_volume_m3", "screed_mass_kg",
    "screed_volume_m3", "steel_mass_kg", "steel_volume_m3",
    "timber_mass_kg", "timber_volume_m3", "pt_mass_kg",
    "pt_volume_m3", "total_material_mass_kg", "total_material_volume_m3",
    "sec_beam_carbon_structural_steel_per_m2", "sec_beam_carbon_rebar_per_m2", "sec_beam_carbon_pt_per_m2",
    "sec_beam_carbon_timber_per_m2", "sec_beam_carbon_screed_per_m2", "sec_beam_concrete_volume_per_m2",
    "sec_beam_structural_steel_volume_per_m2", "sec_beam_rebar_volume_per_m2", "sec_beam_pt_volume_per_m2",
    "sec_beam_timber_volume_per_m2", "sec_beam_screed_volume_per_m2", "sec_beam_structural_steel_mass_per_m2",
    "sec_beam_rebar_mass_per_m2", "sec_beam_pt_mass_per_m2", "column_concrete_material_id",
    "column_structural_steel_material_id", "column_rebar_material_id", "column_pt_material_id",
    "column_timber_material_id", "column_screed_material_id", "column_carbon_concrete_per_m2",
    "column_carbon_structural_steel_per_m2", "column_carbon_rebar_per_m2", "column_carbon_pt_per_m2",
    "column_carbon_timber_per_m2", "column_carbon_screed_per_m2", "column_concrete_volume_per_m2",
    "column_structural_steel_volume_per_m2", "column_rebar_volume_per_m2", "column_pt_volume_per_m2",
    "column_timber_volume_per_m2", "column_screed_volume_per_m2", "column_structural_steel_mass_per_m2",
    "column_rebar_mass_per_m2", "column_pt_mass_per_m2", "lateral_concrete_material_id",
    "lateral_structural_steel_material_id", "lateral_rebar_material_id", "lateral_pt_material_id",
    "lateral_timber_material_id", "lateral_screed_material_id", "lateral_carbon_concrete_per_m2",
    "lateral_carbon_structural_steel_per_m2", "lateral_carbon_rebar_per_m2", "lateral_carbon_pt_per_m2",
    "lateral_carbon_timber_per_m2", "lateral_carbon_screed_per_m2", "lateral_concrete_volume_per_m2",
    "lateral_structural_steel_volume_per_m2", "lateral_rebar_volume_per_m2", "lateral_pt_volume_per_m2",
    "lateral_timber_volume_per_m2", "lateral_screed_volume_per_m2", "lateral_structural_steel_mass_per_m2",
    "lateral_rebar_mass_per_m2", "lateral_pt_mass_per_m2", "total_concrete_volume_per_m2",
    "total_structural_steel_volume_per_m2", "total_rebar_volume_per_m2", "total_pt_volume_per_m2",
    "total_timber_volume_per_m2", "total_screed_volume_per_m2", "total_structural_steel_mass_per_m2",
    "total_rebar_mass_per_m2", "total_pt_mass_per_m2", "total_concrete_volume_m3",
    "total_structural_steel_volume_m3", "total_rebar_volume_m3", "total_pt_volume_m3",
    "total_timber_volume_m3", "total_screed_volume_m3", "total_structural_steel_mass_kg",
    "total_rebar_mass_kg", "total_pt_mass_kg", "floor_concrete_mass_per_m2",
    "floor_timber_mass_per_m2", "floor_screed_mass_per_m2", "beam_concrete_mass_per_m2",
    "beam_timber_mass_per_m2", "beam_screed_mass_per_m2", "sec_beam_concrete_mass_per_m2",
    "sec_beam_timber_mass_per_m2", "sec_beam_screed_mass_per_m2", "column_concrete_mass_per_m2",
    "column_timber_mass_per_m2", "column_screed_mass_per_m2", "lateral_concrete_mass_per_m2",
    "lateral_timber_mass_per_m2", "lateral_screed_mass_per_m2", "total_concrete_mass_per_m2",
    "total_concrete_mass_kg", "total_timber_mass_per_m2", "total_timber_mass_kg",
    "total_screed_mass_per_m2", "total_screed_mass_kg",
]

assert len(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA) == len(set(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA)), (
    "SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA contains a duplicate column name"
)


def validate_ranked_mass_schema(actual_columns: list[str]) -> None:
    """Raise if actual_columns does not exactly match the frozen contract.

    Checked by name AND position -- a correct set of columns in the wrong
    order is still a violation.
    """
    expected = SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA
    actual = list(actual_columns)
    if actual == expected:
        return
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    misplaced = [
        (i, expected[i], actual[i])
        for i in range(min(len(expected), len(actual)))
        if expected[i] != actual[i]
    ]
    raise RuntimeError(
        "summary_assemblies_ranked_mass schema violation\n"
        f"Missing: {missing}\n"
        f"Extra: {extra}\n"
        f"Misplaced: {misplaced[:20]}"
    )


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
    # Mass calibration is calibration-aware here, by design: if
    # assembly_summary.py's mass-calibration block has run, it publishes an
    # `..._effective_mass_per_m2` field alongside the untouched raw
    # `..._mass_per_m2` analytical field (see that module for the full
    # analytical/adjusted/effective split). Aggregation must use the
    # effective value -- adjusted when calibration is enabled, analytical
    # when it is not -- so it reads that field when present and falls back to
    # the raw analytical field otherwise (e.g. assemblies produced before this
    # calibration layer existed). This changes only the VALUE feeding the
    # existing frozen output column, never the frozen schema/column names.
    effective_col = f"{component}_{source_material}_effective_mass_per_m2"
    if kind == "mass" and effective_col in assemblies.columns:
        source = _num(assemblies, effective_col) * normalization_area_m2
    else:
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
    - ``pt`` is reported as a material and included in the grand totals.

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

    # Insertion order here is irrelevant: the final column order is forced by
    # the reindex to SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA below, which
    # interleaves each status column immediately before its component's
    # quantity block (the frozen public contract). Assigned via a dict first
    # only so component_statuses can be looked up per component; do not
    # infer output order from this loop.
    component_statuses: dict[str, pd.Series] = {}
    for source_component, output_component in COMPONENT_MAP.items():
        status_col = STATUS_SOURCE[source_component]
        output_status_col = (
            "primary_beam_component_status"
            if output_component == "primary_beam"
            else "secondary_beam_component_status"
            if output_component == "secondary_beam"
            else f"{output_component}_component_status"
        )
        component_statuses[output_status_col] = (
            assemblies[status_col] if status_col in assemblies.columns else _blank_series(assemblies)
        )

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

    all_materials = list(MATERIAL_MAP.values()) + ["pt"]
    mass_total_cols = [f"{material}_mass_kg" for material in all_materials]
    volume_total_cols = [f"{material}_volume_m3" for material in all_materials]
    out["total_material_mass_kg"] = out[mass_total_cols].sum(axis=1, min_count=1).where(complete, np.nan)
    out["total_material_volume_m3"] = out[volume_total_cols].sum(axis=1, min_count=1).where(complete, np.nan)

    for status_col, values in component_statuses.items():
        out[status_col] = values

    # Passthrough fields required by the frozen public schema (per-m2 rates,
    # carbon intensities, material IDs) that are computed upstream in
    # assembly_summary.py and already present on `assemblies`, not derived
    # here. Copied verbatim, no computation -- if a schema column is not on
    # `assemblies` either, it is written as all-NaN rather than omitted
    # (contract requirement: every column present even when entirely blank).
    # Built as one concat rather than a column-at-a-time loop to avoid
    # DataFrame fragmentation from ~95 individual inserts.
    passthrough = {
        col: (assemblies[col] if col in assemblies.columns else pd.Series(np.nan, index=out.index))
        for col in SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA
        if col not in out.columns
    }
    if passthrough:
        out = pd.concat([out, pd.DataFrame(passthrough, index=out.index)], axis=1)

    out = out.reindex(columns=SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA)
    validate_ranked_mass_schema(list(out.columns))
    return out


_CALIBRATION_DETAIL_COMPONENTS = ("floor", "beam", "sec_beam", "column", "lateral")
_CALIBRATION_DETAIL_MATERIALS = ("concrete", "structural_steel", "rebar", "pt", "timber", "screed")


def build_assembly_mass_calibration_detail(
    assemblies: pd.DataFrame,
    *,
    total_gfa_m2: float | None = None,
    case_id: str | None = None,
) -> pd.DataFrame:
    """Compact, calibration-aware companion to build_assembly_mass_summary().

    summary_assemblies_ranked_mass.csv's schema is frozen by explicit contract
    (see SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA's docstring: "any new field
    belongs in a separate diagnostics/extended-output file, never appended or
    interleaved here") -- it can carry the *effective* mass (analytical when
    calibration is disabled, adjusted when enabled) but not the raw
    analytical/adjusted pair alongside it without violating that contract.

    This function is that separate file: one row per (assembly, component,
    material) with analytical_mass, adjusted_mass, effective_mass,
    calibration_group, calibration_factor, calibration_status, and
    calibration_version, at the same compact per-assembly granularity as the
    mass summary. Only rows where the source per-component/material
    analytical field is present are emitted.
    """
    if assemblies.empty:
        return pd.DataFrame(columns=[
            "case_id", "assembly_id", "component", "material", "analytical_mass_kg",
            "adjusted_mass_kg", "effective_mass_kg", "calibration_group",
            "calibration_factor", "calibration_status", "calibration_version",
        ])

    area = float(total_gfa_m2 or 0.0)
    rows: list[dict[str, Any]] = []
    for assembly_id, row in assemblies.iterrows():
        for component in _CALIBRATION_DETAIL_COMPONENTS:
            for material in _CALIBRATION_DETAIL_MATERIALS:
                prefix = f"{component}_{material}_"
                acol, dcol, ecol = (
                    f"{prefix}analytical_mass_per_m2", f"{prefix}adjusted_mass_per_m2",
                    f"{prefix}effective_mass_per_m2",
                )
                if acol not in assemblies.columns:
                    continue
                analytical = row.get(acol)
                if analytical is None or (isinstance(analytical, float) and np.isnan(analytical)):
                    continue
                rows.append({
                    "case_id": case_id or "",
                    "assembly_id": assembly_id,
                    "component": component,
                    "material": material,
                    "analytical_mass_kg": float(analytical) * area,
                    "adjusted_mass_kg": float(row.get(dcol, analytical)) * area,
                    "effective_mass_kg": float(row.get(ecol, analytical)) * area,
                    "calibration_group": row.get(f"{prefix}calibration_group", ""),
                    "calibration_factor": row.get(f"{prefix}calibration_factor", 1.0),
                    "calibration_status": row.get(f"{prefix}calibration_status", ""),
                    "calibration_version": row.get("mass_calibration_version", "none"),
                })
    return pd.DataFrame(rows)


def write_assembly_mass_calibration_detail(
    assemblies: pd.DataFrame,
    path: str | Path,
    *,
    total_gfa_m2: float | None = None,
    case_id: str | None = None,
) -> pd.DataFrame:
    complete = _bool_col(assemblies, "assembly_complete", default=True)
    exportable = assemblies.loc[complete].copy()
    detail = build_assembly_mass_calibration_detail(
        exportable, total_gfa_m2=total_gfa_m2, case_id=case_id,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(path, index=False)
    return detail


def write_assembly_mass_summary(
    assemblies: pd.DataFrame,
    path: str | Path,
    *,
    total_gfa_m2: float | None = None,
    case_id: str | None = None,
) -> pd.DataFrame:
    # A bill of materials is only defined for a complete assembly.  Rejected
    # diagnostic combinations remain available in summary_assemblies_ranked.csv
    # with their rejection reasons; exporting them here produced partially blank
    # BOM rows that could not truthfully be replaced with zero quantities.
    complete = _bool_col(assemblies, "assembly_complete", default=True)
    exportable = assemblies.loc[complete].copy()
    summary = build_assembly_mass_summary(
        exportable,
        total_gfa_m2=total_gfa_m2,
        case_id=case_id,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)

    # Read the header back from disk (not from the in-memory `summary`) so a
    # writer-side dtype coercion, encoding issue, or an out-of-band edit to
    # `path` between write and read cannot silently produce a header that
    # doesn't match what was actually persisted.
    on_disk_columns = list(pd.read_csv(path, nrows=0).columns)
    validate_ranked_mass_schema(on_disk_columns)

    return summary
