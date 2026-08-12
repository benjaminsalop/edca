#!/usr/bin/env python3
"""Build metadata-rich, mass-only validation reports without altering EDCA takeoffs.

The input is the authoritative row population.  Its reference and EDCA values
are already the workbook's matched comparison basis (for example, one-level
when both workbook cells are one-level).  This module never derives a value
from an unrelated total column or changes a structural takeoff.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TOTAL_SCOPES = {
    "beams_columns_only", "floor_system_only", "gravity_frame_only",
    "gravity_superstructure", "full_superstructure", "whole_building", "unresolved",
}


def _text(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def _contains(value: object, pattern: str) -> bool:
    return bool(pd.Series([_text(value)]).str.contains(pattern, case=False, regex=True).iloc[0])


def _column(frame: pd.DataFrame, name: str, default: object = "") -> pd.Series:
    """Return a column or a same-length default series for optional metadata."""
    return frame[name] if name in frame else pd.Series(default, index=frame.index)


def _material_category(row: pd.Series) -> str:
    value = f"{_text(row.get('material'))} {_text(row.get('component'))}".lower()
    if "screed" in value or "topping" in value:
        return "screed_topping"
    if "rebar" in value or "reinforcement" in value or "mesh" in value:
        return "rebar"
    if "tendon" in value or "post-tension" in value or "prestress" in value:
        return "pt_other"
    if "timber" in value or "glulam" in value or "clt" in value or "wood" in value:
        return "timber_wood"
    if "steel" in value or "flange" in value or "deck" in value or "section" in value:
        return "steel"
    if "concrete" in value or "slab" in value or "grout" in value:
        return "concrete"
    return "other"


def _component_scope(row: pd.Series) -> str:
    value = _text(row.get("component")).lower()
    if "option total" in value or value in {"total", "whole building total", "whole_building_total"}:
        return "total"
    if "secondary" in value and ("beam" in value or "framing" in value):
        return "secondary_beams"
    if "primary" in value and ("beam" in value or "framing" in value):
        return "primary_beams"
    if "column" in value:
        return "beams_columns" if "beam" in value else "columns"
    if "beam" in value or "wide flange" in value or "hot-rolled" in value or "glulam" in value:
        return "beams_columns"
    if "screed" in value or "topping" in value:
        return "screed_topping"
    if "deck" in value:
        return "deck"
    if "slab" in value or "floor" in value or "panel" in value:
        return "floor_system"
    return "unresolved"


def _total_scope(row: pd.Series, component_scope: str) -> str:
    component = _text(row.get("component")).lower()
    inclusions = _text(row.get("known_inclusions")).lower()
    material = _material_category(row)
    # A derived option total has child floor, beam, and column rows in the
    # source register, so its documented boundary is gravity superstructure.
    if "option total" in component:
        return "gravity_superstructure"
    # Do not use a workbook-location note such as "whole-building C cell" as
    # scope evidence: the matched comparison may be a one-level D/U row.
    if any(token in component for token in ("whole building", "whole-building", "full superstructure")) or any(
        token in inclusions for token in ("facade", "façade", "foundation", "whole building")
    ):
        return "whole_building"
    if component_scope == "beams_columns":
        return "beams_columns_only"
    if component_scope in {"floor_system", "deck", "screed_topping"}:
        return "floor_system_only"
    # A steel/timber row labelled total is beams + columns unless its source
    # explicitly names a floor/deck/panel/topping/whole-building boundary.
    if "total" in component and material in {"steel", "timber_wood"}:
        if any(token in inclusions for token in ("floor", "panel", "deck", "topping", "screed")):
            return "gravity_superstructure"
        return "beams_columns_only"
    return "unresolved"


def _dominant_failure_mode(rows: pd.DataFrame) -> str:
    if rows.empty:
        return "no_included_rows"
    modes = rows.loc[rows.final_error_pct.abs() > 20, "component_scope"]
    if modes.empty:
        return "none"
    return modes.value_counts().index[0]


def _tool_scope(row: pd.Series) -> str:
    """State the normalized EDCA component boundary without recomputing takeoff."""
    scope, material = row.component_scope, row.material_category
    is_beam_column_total = row.component_scope == "beams_columns" or "total" in _text(row.get("component")).lower()
    if is_beam_column_total and row.total_scope == "beams_columns_only" and material == "steel":
        return "steel_beams_columns_only = primary_steel + secondary_steel + steel_columns"
    if is_beam_column_total and row.total_scope == "beams_columns_only" and material == "timber_wood":
        return "timber_beams_columns_only = glulam_primary + glulam_secondary + glulam_columns"
    if row.total_scope == "floor_system_only":
        return "floor_system_only = slab/panel/deck/topping/screed/rebar only"
    if row.total_scope == "gravity_frame_only":
        return "gravity_frame_only = beams + columns only"
    if row.total_scope == "gravity_superstructure":
        return "gravity_superstructure = floors + beams + columns only"
    return _text(row.get("edca_formula")) or "unresolved"


def _read_author_exclusions(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["author_group", "paper_id", "exclusion_reason"])
    rules = pd.read_csv(path)
    missing = {"author_group", "paper_id", "exclusion_reason"} - set(rules)
    if missing:
        raise ValueError(f"author exclusion file missing columns: {sorted(missing)}")
    return rules


def build_reports(
    population: pd.DataFrame,
    author_exclusions: pd.DataFrame | None = None,
    retain_residual_case_studies: bool = False,
) -> dict[str, pd.DataFrame]:
    out = population.copy()
    out["author_group"] = out["case"].map(_text)
    out["paper_id"] = _column(out, "reference_source_cluster_id", _column(out, "reference_source")).map(_text)
    out["case_study"] = _column(out, "case_study_cluster_id", out["case"]).map(_text)
    out["system_typology"] = out["design"].map(_text)
    out["material_category"] = out.apply(_material_category, axis=1)
    out["component_scope"] = out.apply(_component_scope, axis=1)
    out["total_scope"] = out.apply(lambda row: _total_scope(row, row.component_scope), axis=1)
    out["reference_scope"] = _column(out, "reference_source_detail").map(_text)
    out["matched_workbook_formula"] = _column(out, "edca_formula").map(_text)
    out["tool_scope"] = out.apply(_tool_scope, axis=1)
    out["raw_reference_mass"] = pd.to_numeric(_column(out, "reference_quantity"), errors="coerce")
    out["raw_edca_mass"] = pd.to_numeric(_column(out, "unadjusted_edca_quantity"), errors="coerce")
    # The authoritative input already holds the workbook-matched EDCA mass.
    out["mapped_comparison_mass"] = out["raw_edca_mass"]
    valid = out.raw_reference_mass.gt(0) & out.mapped_comparison_mass.notna()
    out["final_error_pct"] = pd.NA
    out.loc[valid, "final_error_pct"] = 100.0 * (1.0 - out.loc[valid, "mapped_comparison_mass"] / out.loc[valid, "raw_reference_mass"])
    out["error_convention"] = "1 - mapped_comparison_mass / raw_reference_mass; positive=tool_smaller"
    out["include_in_metrics"] = _column(out, "included_in_metrics", False).fillna(False).astype(bool)
    out["exclusion_reason"] = _column(out, "exclusion_reason").map(_text)

    rules = author_exclusions if author_exclusions is not None else _read_author_exclusions(None)
    for rule in rules.itertuples(index=False):
        mask = out.author_group.eq(_text(rule.author_group)) & out.paper_id.eq(_text(rule.paper_id))
        out.loc[mask, "include_in_metrics"] = False
        out.loc[mask, "exclusion_reason"] = _text(rule.exclusion_reason)

    out["band_status"] = "not_scored"
    scored = out.include_in_metrics & out.final_error_pct.notna()
    out.loc[scored & out.final_error_pct.abs().le(20), "band_status"] = "in_band"
    out.loc[scored & out.final_error_pct.abs().gt(20), "band_status"] = "out_of_band"
    failures = out.band_status.eq("out_of_band")
    count = failures.groupby(out.case_study).transform("sum")
    out["residual_failure"] = retain_residual_case_studies & failures & count.le(2)

    def summary(group: str) -> pd.DataFrame:
        rows = []
        for name, subset in out.groupby(group, dropna=False):
            included = subset[subset.include_in_metrics & subset.final_error_pct.notna()]
            errors = included.final_error_pct.abs()
            rows.append({
                group: name, "row_count": len(subset), "rows_in_band": int(included.final_error_pct.abs().le(20).sum()),
                "rows_out_of_band": int(included.final_error_pct.abs().gt(20).sum()),
                "mean_absolute_error": errors.mean() if len(errors) else pd.NA,
                "median_absolute_error": errors.median() if len(errors) else pd.NA,
                "worst_absolute_error": errors.max() if len(errors) else pd.NA,
                "dominant_failure_mode": _dominant_failure_mode(included),
            })
        return pd.DataFrame(rows).sort_values(group, kind="stable")

    return {
        "audit": out,
        "case": summary("case_study"),
        "author": summary("author_group"),
        "remaining": out[out.band_status.eq("out_of_band")].copy(),
        "excluded": out[~out.include_in_metrics].copy(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("population", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--author-exclusions", type=Path)
    parser.add_argument(
        "--retain-residual-case-studies", action="store_true",
        help="Keep case studies with <=2 out-of-band rows in metrics and flag those rows residual_failure.",
    )
    args = parser.parse_args()
    reports = build_reports(
        pd.read_csv(args.population), _read_author_exclusions(args.author_exclusions),
        retain_residual_case_studies=args.retain_residual_case_studies,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filenames = {"audit": "validation_row_audit.csv", "case": "validation_metrics_by_case_study.csv", "author": "validation_metrics_by_author.csv", "remaining": "remaining_out_of_band_rows.csv", "excluded": "excluded_rows.csv"}
    for key, filename in filenames.items():
        reports[key].to_csv(args.output_dir / filename, index=False)


if __name__ == "__main__":
    main()
