from __future__ import annotations

from dataclasses import asdict
from typing import Any, Iterable

import pandas as pd

from .design_results import AssemblyDesignResult, ComponentDesignResult
from .domain_models import AssemblyCandidate
from .output_schema import ASSEMBLY_RESULT_COLUMNS, COMPONENT_RESULT_COLUMNS

# AssemblyCandidate imported above is also used in catalog_results_to_dataframe


def candidates_to_dataframe(candidates: Iterable[AssemblyCandidate]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        rank_fields = candidate.metadata.get("rank_fields", [])
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "typology_id": candidate.typology_id,
                "floor_family_id": candidate.floor_family_id,
                "floor_variant_id": candidate.floor_variant_id,
                "primary_beam_family_id": candidate.primary_beam_family_id,
                "primary_beam_variant_id": candidate.primary_beam_variant_id,
                "secondary_beam_family_id": candidate.secondary_beam_family_id,
                "secondary_beam_variant_id": candidate.secondary_beam_variant_id,
                "column_family_id": candidate.column_family_id,
                "column_variant_id": candidate.column_variant_id,
                "lateral_family_id": candidate.lateral_family_id,
                "lateral_variant_id": candidate.lateral_variant_id,
                "load_path_method": candidate.load_path_method.value,
                "material_mix_label": candidate.material_mix_label,
                "total_penalty": candidate.total_penalty,
                "penalty_count": len(candidate.penalties),
                "penalty_sources": ";".join(p.source for p in candidate.penalties),
                "rank_fields": ";".join(f"{item['field']}:{item['direction']}" for item in rank_fields),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["total_penalty", "candidate_id"], ascending=[True, True]).reset_index(drop=True)
    return df


def component_result_to_row(candidate_id: str, result: ComponentDesignResult) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "component": result.component,
        "family_id": result.family_id,
        "variant_id": result.variant_id,
        "passed": result.passed,
        "utilization_max": result.utilization_max,
        "selected_section": result.selected_section,
        "cost": result.cost,
        "embodied_carbon": result.embodied_carbon,
        "warning_count": len(result.warnings),
    }


def assembly_results_to_dataframe(results: Iterable[AssemblyDesignResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        row: dict[str, Any] = {
            "candidate_id": result.candidate_id,
            "passed": result.passed,
            "total_cost": result.total_cost,
            "total_embodied_carbon": result.total_embodied_carbon,
            "warning_count": len(result.warnings),
        }
        for name in ("floor", "primary_beam", "secondary_beam", "column", "lateral"):
            component = getattr(result, name)
            prefix = f"{name}_"
            row[prefix + "family_id"] = component.family_id if component else None
            row[prefix + "variant_id"] = component.variant_id if component else None
            row[prefix + "passed"] = component.passed if component else None
            row[prefix + "utilization_max"] = component.utilization_max if component else None
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        preferred = [c for c in ASSEMBLY_RESULT_COLUMNS if c in df.columns]
        remainder = [c for c in df.columns if c not in preferred]
        df = df.loc[:, preferred + remainder]
    return df


def component_results_to_dataframe(results: Iterable[AssemblyDesignResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        for component in result.component_results:
            rows.append(component_result_to_row(result.candidate_id, component))
    df = pd.DataFrame(rows)
    if not df.empty:
        preferred = [c for c in COMPONENT_RESULT_COLUMNS if c in df.columns]
        remainder = [c for c in df.columns if c not in preferred]
        df = df.loc[:, preferred + remainder]
    return df


def rank_assembly_results(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=ASSEMBLY_RESULT_COLUMNS)

    ranked = df.copy()
    if "passed" in ranked.columns:
        ranked["_passed_rank"] = (~ranked["passed"].fillna(False)).astype(int)
    else:
        ranked["_passed_rank"] = 1

    numeric_sort_cols: list[str] = []
    for col in ["total_embodied_carbon", "total_cost"]:
        if col in ranked.columns:
            ranked[col] = pd.to_numeric(ranked[col], errors="coerce")
            numeric_sort_cols.append(col)

    sort_cols = ["_passed_rank"] + numeric_sort_cols + (["candidate_id"] if "candidate_id" in ranked.columns else [])
    ranked = ranked.sort_values(sort_cols, ascending=[True] * len(sort_cols)).drop(columns=["_passed_rank"])
    return ranked.reset_index(drop=True)


# Transitional wrappers for old reporting-oriented names.
def rank_candidates_by_carbon(candidates_df: pd.DataFrame, carbon_total_col: str = "total_embodied_carbon", group_by: list[str] | None = None, take_lowest_per_group: bool = True) -> pd.DataFrame:
    if candidates_df is None or candidates_df.empty:
        return pd.DataFrame(columns=list(candidates_df.columns) if candidates_df is not None else [])
    df = candidates_df.copy()
    if carbon_total_col not in df.columns:
        return df
    df[carbon_total_col] = pd.to_numeric(df[carbon_total_col], errors="coerce")
    if group_by and take_lowest_per_group:
        idx = df.groupby(group_by, dropna=False)[carbon_total_col].idxmin()
        df = df.loc[idx]
    return df.sort_values(carbon_total_col, ascending=True).reset_index(drop=True)


def rank_candidates_by_cost(candidates_df: pd.DataFrame, cost_col: str = "total_cost") -> pd.DataFrame:
    if candidates_df is None or candidates_df.empty or cost_col not in candidates_df.columns:
        return pd.DataFrame(columns=list(candidates_df.columns) if candidates_df is not None else [])
    df = candidates_df.copy()
    df[cost_col] = pd.to_numeric(df[cost_col], errors="coerce")
    return df.sort_values(cost_col, ascending=True).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Catalog-evaluation result helpers
# ---------------------------------------------------------------------------

def catalog_results_to_dataframe(
    results: Iterable[AssemblyDesignResult],
    candidates: list[AssemblyCandidate] | None = None,
) -> pd.DataFrame:
    """Flatten CatalogEvaluator results into a wide DataFrame.

    One row per variant-resolved assembly candidate.  Includes span, all
    family/variant IDs, per-component carbon, and total carbon/cost — all
    normalised to per m² of gross floor plate per storey.
    """
    candidate_index: dict[str, AssemblyCandidate] = {}
    if candidates:
        for c in candidates:
            candidate_index[c.candidate_id] = c

    rows: list[dict[str, Any]] = []
    for result in results:
        meta = result.metadata or {}
        # Recover the original family-level candidate ID so we can group later
        expanded_from = meta.get("expanded_from", result.candidate_id)

        row: dict[str, Any] = {
            "candidate_id": result.candidate_id,
            "family_combo_id": expanded_from,
            "span_x_m": meta.get("span_x_m"),
            "span_y_m": meta.get("span_y_m"),
            "total_penalty": meta.get("total_penalty", 0.0),
            "total_embodied_carbon_per_m2": result.total_embodied_carbon,
            "total_cost_per_m2": result.total_cost,
        }

        for name in ("floor", "primary_beam", "secondary_beam", "column", "lateral"):
            comp = getattr(result, name, None)
            row[f"{name}_family_id"] = comp.family_id if comp else None
            row[f"{name}_variant_id"] = comp.variant_id if comp else None
            row[f"{name}_carbon_per_m2"] = comp.embodied_carbon if comp else None
            row[f"{name}_cost_per_m2"] = comp.cost if comp else None

        # Pull material_mix_label from metadata if available
        row["material_mix_label"] = meta.get("material_mix_label")
        row["load_path_method"] = meta.get("load_path_method")
        row["structural_class"] = meta.get("structural_class")

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Coerce numeric columns
    num_cols = [c for c in df.columns if "carbon" in c or "cost" in c or "span" in c or "penalty" in c]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Add rank by carbon
    df = df.sort_values("total_embodied_carbon_per_m2", ascending=True).reset_index(drop=True)
    df["rank_carbon"] = df.index + 1
    cols = ["rank_carbon"] + [c for c in df.columns if c != "rank_carbon"]
    return df[cols]


def build_summary_tables(df_all: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build all comparison summary tables from the full results DataFrame.

    Returns a dict keyed by table name; each value is a DataFrame.

    Tables produced
    ---------------
    best_overall
        Single best assembly (lowest carbon_per_m²).
    best_by_structural_class
        One row per structural class label (e.g. "Precast Hollowcore · Steel Frame").
        This is the primary comparison table for the visualisation.
    best_by_family_combo
        One row per unique (floor_family × beam_family × column_family × lateral_family),
        selecting the variant/span combination with the lowest carbon.
    best_by_material_mix
        One row per material_mix_label.
    best_by_floor_family
        One row per floor_family_id.
    best_by_column_family
        One row per column_family_id.
    best_by_lateral_family
        One row per lateral_family_id.
    span_sweep
        All rows, sorted by (family_combo_id, span_x_m) — useful for plotting
        how carbon varies with span for each system combination.
    """
    if df_all is None or df_all.empty:
        empty: dict[str, pd.DataFrame] = {
            name: pd.DataFrame()
            for name in (
                "best_overall", "best_by_family_combo", "best_by_material_mix",
                "best_by_floor_family", "best_by_column_family", "best_by_lateral_family",
                "span_sweep",
            )
        }
        return empty

    carbon_col = "total_embodied_carbon_per_m2"
    df = df_all.copy()
    df[carbon_col] = pd.to_numeric(df[carbon_col], errors="coerce")

    def _best_per_group(group_cols: list[str]) -> pd.DataFrame:
        valid = [c for c in group_cols if c in df.columns]
        if not valid:
            return pd.DataFrame()
        idx = df.dropna(subset=[carbon_col]).groupby(valid, dropna=False)[carbon_col].idxmin()
        return df.loc[idx].sort_values(carbon_col).reset_index(drop=True)

    # family_combo_id encodes the full family combination
    family_combo_cols = ["family_combo_id"]
    if "material_mix_label" not in df.columns:
        df["material_mix_label"] = None

    tables: dict[str, pd.DataFrame] = {
        "best_overall": df.dropna(subset=[carbon_col]).sort_values(carbon_col).head(1).reset_index(drop=True),
        "best_by_structural_class": _best_per_group(["structural_class"]),
        "best_by_family_combo": _best_per_group(family_combo_cols),
        "best_by_material_mix": _best_per_group(["material_mix_label"]),
        "best_by_floor_family": _best_per_group(["floor_family_id"]),
        "best_by_column_family": _best_per_group(["column_family_id"]),
        "best_by_lateral_family": _best_per_group(["lateral_family_id"]),
        "span_sweep": df.sort_values(["family_combo_id", "span_x_m"]).reset_index(drop=True) if "span_x_m" in df.columns else df,
    }

    # Add rank columns to the by-* summaries
    for name in ("best_by_structural_class", "best_by_family_combo", "best_by_material_mix", "best_by_floor_family"):
        t = tables[name]
        if not t.empty and carbon_col in t.columns:
            t = t.sort_values(carbon_col).reset_index(drop=True)
            t["rank_carbon"] = t.index + 1
            cols = ["rank_carbon"] + [c for c in t.columns if c != "rank_carbon"]
            tables[name] = t[cols]

    return tables


# ---------------------------------------------------------------------------
# Legacy standalone functions — migrated from core/old/rank.py
# These are used by run_edca.py via `rank_mod.rank_and_export_summary(...)`.
# Do NOT rename or change signature.
# ---------------------------------------------------------------------------

import os as _os
import logging as _logging
from pathlib import Path as _Path
from typing import Dict as _Dict_r, List as _List_r, Optional as _Optional_r, Union as _Union_r


def _legacy_reorder_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Old-style column reordering for rank output CSV files."""
    prefer = [
        "system_variant", "system_family", "type", "typology",
        "max_span", "depth_mm", "slab_depth", "screed_depth",
        "steel_mass_per_m2", "concrete_volume", "carbon_total_kgCO2", "_for_floor",
    ]
    cols = list(df.columns)
    new = [c for c in prefer if c in cols] + [c for c in cols if c not in prefer]
    return df.loc[:, new]


def _legacy_infer_type(row: Any) -> str:
    txt = str(row.get("system_variant", "")).lower() + " " + str(row.get("type", "")).lower()
    if "timber" in txt or "wood" in txt:
        return "Timber"
    if "composite" in txt or "deck" in txt:
        return "Composite"
    if "steel" in txt:
        return "Steel"
    if any(s in txt for s in ("concrete", "precast", "pt", "post-tension", "post tension")):
        return "Concrete"
    return "Other"


def _legacy_to_dataframe(maybe_df_or_dict: _Union_r[pd.DataFrame, _Dict_r[int, pd.DataFrame]]) -> pd.DataFrame:
    if isinstance(maybe_df_or_dict, pd.DataFrame):
        return maybe_df_or_dict.copy()
    if isinstance(maybe_df_or_dict, dict):
        parts = []
        for floor, df in maybe_df_or_dict.items():
            d = df.copy()
            if "_for_floor" not in d.columns:
                d["_for_floor"] = int(floor)
            parts.append(d)
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)
    raise TypeError("Input must be a pandas.DataFrame or a dict[int, DataFrame]")


def _legacy_rank_candidates_by_carbon(
    candidates_df: pd.DataFrame,
    carbon_total_col: str = "carbon_total_kgCO2",
    group_by: _Optional_r[_List_r[str]] = None,
    take_lowest_per_group: bool = True,
) -> pd.DataFrame:
    df = candidates_df.copy()
    if carbon_total_col not in df.columns:
        raise KeyError(f"carbon total column '{carbon_total_col}' not found in candidates_df")
    df = df.sort_values(by=carbon_total_col, ascending=True).reset_index(drop=True)
    if group_by:
        # pandas >= 3 raises when idxmin encounters a group whose ranking
        # value is entirely missing.  Such rows are ineligible for carbon
        # ranking, so exclude them before selecting each group's minimum.
        rankable = df[df[carbon_total_col].notna()]
        if rankable.empty:
            return pd.DataFrame(columns=df.columns)
        grouped = rankable.groupby(group_by, as_index=False).idxmin()
        return grouped.sort_values(by=carbon_total_col, ascending=True).reset_index(drop=True)
    return df


def _legacy_find_lowest_by_type_and_brand(
    candidates_df: pd.DataFrame,
    type_col: str = "system_family",
    brand_col: str = "system_variant",
    carbon_col: str = "carbon_total_kgCO2",
) -> pd.DataFrame:
    if candidates_df.empty:
        return pd.DataFrame(columns=candidates_df.columns)

    grp = candidates_df.groupby([type_col, brand_col])
    missing_group_count = int(grp[carbon_col].count().eq(0).sum())
    if missing_group_count:
        _logging.getLogger("rank").warning(
            "Found %d groups where %s is all-NaN.", missing_group_count, carbon_col
        )

    rankable = candidates_df[candidates_df[carbon_col].notna()]
    if rankable.empty:
        return pd.DataFrame(columns=candidates_df.columns)

    idx = rankable.groupby([type_col, brand_col])[carbon_col].idxmin()
    out = candidates_df.loc[idx.values].reset_index(drop=True)
    return out


def _legacy_infer_material_column(df: pd.DataFrame, candidates: _Optional_r[_List_r[str]] = None) -> _Optional_r[str]:
    if candidates is None:
        candidates = ["primary_material", "dominant_material", "material_type", "main_material", "construction_material"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _legacy_lowest_per_material_category(
    candidates_df: pd.DataFrame,
    carbon_col: str = "carbon_total_kgCO2",
    material_col: _Optional_r[str] = None,
    material_map: _Optional_r[_Dict_r[str, _List_r[str]]] = None,
) -> pd.DataFrame:
    df = candidates_df.copy()
    if df.empty:
        return pd.DataFrame(columns=df.columns)

    if material_col and material_col in df.columns:
        df = df[df[material_col].notna()]
        rankable = df[df[carbon_col].notna()]
        if rankable.empty:
            return pd.DataFrame(columns=df.columns)
        idx = rankable.groupby(material_col)[carbon_col].idxmin()
        return df.loc[idx.values].reset_index(drop=True)

    if material_map:
        def match_row_to_category(row_val: str):
            if not isinstance(row_val, str):
                return None
            rv = row_val.lower()
            for cat, tokens in material_map.items():
                for t in tokens:
                    if t.lower() in rv:
                        return cat
            return None

        search_cols = ["system_family", "system_variant", "description", "notes"]
        df["_material_category"] = None
        for col in search_cols:
            if col in df.columns:
                df["_material_category"] = df["_material_category"].fillna(
                    df[col].astype(str).apply(match_row_to_category)
                )
        df2 = df[df["_material_category"].notna()]
        if df2.empty:
            return pd.DataFrame(columns=df.columns)
        rankable = df2[df2[carbon_col].notna()]
        if rankable.empty:
            return pd.DataFrame(columns=df.columns)
        idx = rankable.groupby("_material_category")[carbon_col].idxmin()
        return df2.loc[idx.values].reset_index(drop=True)

    return pd.DataFrame(columns=candidates_df.columns)


def rank_and_export_summary(
    candidates_input: _Union_r[pd.DataFrame, _Dict_r[int, pd.DataFrame]],
    out_dir: _Optional_r[_Path] = None,
    file_prefix: str = "summary",
    carbon_col: str = "carbon_total_kgCO2",
    type_col: str = "system_family",
    brand_col: str = "system_variant",
    material_col: _Optional_r[str] = None,
    material_map: _Optional_r[_Dict_r[str, _List_r[str]]] = None,
    logger: _Optional_r[Any] = None,
    write_names: _Optional_r[set] = None,
) -> _Dict_r[str, pd.DataFrame]:
    """
    Produce summary tables:
      - 'ranked_all': all candidates sorted by carbon (ascending)
      - 'lowest_overall': single-row DataFrame with lowest-carbon candidate overall
      - 'lowest_per_brand': lowest carbon row per (type, brand)
      - 'lowest_per_type': lowest carbon row per type (across brands)
      - 'lowest_per_material': lowest carbon row per material category (concrete/steel/timber)
    Input may be a DataFrame or dict floor->DataFrame (they will be concatenated).
    """
    log = logger or _logging.getLogger("rank")
    df_all = _legacy_to_dataframe(candidates_input)

    if df_all.empty:
        log.warning("rank_and_export_summary: input candidates empty; returning empty summaries.")
        empty = pd.DataFrame(columns=[])
        return {
            "ranked_all": empty,
            "lowest_overall": empty,
            "lowest_per_brand": empty,
            "lowest_per_type": empty,
            "lowest_per_material": empty,
        }

    if carbon_col not in df_all.columns:
        raise KeyError(f"rank_and_export_summary: carbon_col '{carbon_col}' not in input DataFrame")

    ranked_all = _legacy_rank_candidates_by_carbon(df_all, carbon_total_col=carbon_col, group_by=None)
    lowest_overall = ranked_all.head(1).reset_index(drop=True)

    lowest_per_brand = _legacy_find_lowest_by_type_and_brand(
        df_all, type_col=type_col, brand_col=brand_col, carbon_col=carbon_col
    )

    if not lowest_per_brand.empty:
        idx_type = lowest_per_brand.groupby(type_col)[carbon_col].idxmin()
        lowest_per_type = lowest_per_brand.loc[idx_type].reset_index(drop=True)
    else:
        lowest_per_type = pd.DataFrame(columns=df_all.columns)

    lowest_per_material = pd.DataFrame(columns=df_all.columns)
    if material_col or material_map:
        lowest_per_material = _legacy_lowest_per_material_category(
            df_all, carbon_col=carbon_col, material_col=material_col, material_map=material_map
        )
    else:
        inferred = _legacy_infer_material_column(df_all)
        if inferred:
            lowest_per_material = _legacy_lowest_per_material_category(
                df_all, carbon_col=carbon_col, material_col=inferred
            )
        else:
            basic_map = {
                "concrete": ["concrete", "block", "slab"],
                "steel": ["steel", "composite"],
                "timber": ["timber", "wood"],
            }
            lowest_per_material = _legacy_lowest_per_material_category(
                df_all, carbon_col=carbon_col, material_map=basic_map
            )

    if out_dir is not None:
        out_dir = _Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def _write(name: str, df: pd.DataFrame) -> None:
            if write_names is not None and name not in write_names:
                return
            fp = out_dir / f"{file_prefix}_{name}.csv"
            try:
                df_out = df.copy()
                try:
                    df_out = _legacy_reorder_output_columns(df_out)
                except Exception:
                    pass
                df_out.to_csv(fp, index=False)
                log.info("[rank] wrote %s (%d rows) -> %s", name, len(df_out), fp)
            except Exception:
                log.exception("[rank] failed writing %s -> %s", name, fp)

        _write("ranked_all", ranked_all)
        _write("lowest_overall", lowest_overall)
        _write("lowest_per_brand", lowest_per_brand)
        _write("lowest_per_type", lowest_per_type)
        _write("lowest_per_material", lowest_per_material)

    return {
        "ranked_all": ranked_all,
        "lowest_overall": lowest_overall,
        "lowest_per_brand": lowest_per_brand,
        "lowest_per_type": lowest_per_type,
        "lowest_per_material": lowest_per_material,
    }
