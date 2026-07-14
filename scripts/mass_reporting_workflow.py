from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.reference_boundary_aggregation import aggregate_reference_aligned_quantities


MASS_MATERIALS = ["concrete", "rebar", "screed", "steel", "timber"]
VOLUME_MATERIALS = ["concrete", "rebar", "screed", "steel", "timber"]
COMPONENTS = ["floor", "primary_beam", "secondary_beam", "column", "lateral"]
VALID_REF_UNITS = {"kg", "kg/m2", "kg/m^2", "m3", "m3/m2", "m3/m^2"}


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def _clean(value: Any) -> str:
    return "" if _blank(value) else str(value).strip()


def _norm_text(value: Any) -> str:
    return re.sub(r"\s+", " ", _clean(value).lower())


def _unit(value: Any) -> str:
    return _clean(value).lower().replace(" ", "").replace("²", "2")


def _parse_list(value: Any) -> list[str]:
    if _blank(value):
        return []
    text = _clean(value)
    for delimiter in [";", "|", "+"]:
        if delimiter in text:
            return [part.strip() for part in text.split(delimiter) if part.strip()]
    return [text]


def _run_id_from_summary_path(summary_path: Path) -> str:
    return summary_path.parent.name


def _find_mass_summaries(roots: list[Path]) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if root.is_file() and root.name == "summary_assemblies_ranked_mass.csv":
            found.append(root)
        elif root.is_dir():
            found.extend(root.glob("**/summary_assemblies_ranked_mass.csv"))
    return sorted(set(found))


def _load_design_option_map(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    keep = [c for c in ["case_study", "run", "design_option", "structural_class"] if c in df.columns]
    return df[keep].drop_duplicates() if keep else pd.DataFrame()


def _summary_case_id(summary_path: Path, summary: pd.DataFrame) -> str:
    if "case_id" in summary.columns:
        vals = summary["case_id"].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if not vals.empty:
            return vals.iloc[0]
    return _run_id_from_summary_path(summary_path)


def _case_from_run_id(run_id: str, design_map: pd.DataFrame) -> str:
    if not design_map.empty and "run" in design_map.columns:
        match = design_map[design_map["run"].astype(str) == run_id]
        if not match.empty and "case_study" in match.columns:
            return _clean(match.iloc[0]["case_study"])
    low = run_id.lower()
    if "warneford" in low or re.search(r"edca_run_(6\.6|7\.5|9\.0)$", low):
        return "Warneford"
    if "hawkins" in low:
        return "Hawkins"
    if "kumar" in low:
        return "Kumar"
    if "ucsb" in low:
        return "UCSB"
    if "mka" in low:
        return "MKA"
    if "zeitz" in low:
        return "Zeitz"
    return ""


def _mass_column_from_per_m2(field: str) -> str:
    col = _clean(field)
    replacements = {
        "beam_structural_steel_": "primary_beam_steel_",
        "sec_beam_structural_steel_": "secondary_beam_steel_",
        "column_structural_steel_": "column_steel_",
        "lateral_structural_steel_": "lateral_steel_",
        "floor_structural_steel_": "floor_steel_",
        "beam_": "primary_beam_",
        "sec_beam_": "secondary_beam_",
        "total_structural_steel_": "steel_",
        "total_concrete_": "concrete_",
        "total_rebar_": "rebar_",
        "total_timber_": "timber_",
    }
    for before, after in replacements.items():
        if col.startswith(before):
            col = after + col[len(before):]
            break
    col = col.replace("_mass_per_m2", "_mass_kg")
    col = col.replace("_volume_per_m2", "_volume_m3")
    return col


def _reference_quantity_and_unit(row: pd.Series) -> tuple[float, str]:
    raw_quantity = pd.to_numeric(pd.Series([row.get("reference_quantity", row.get("ref_quantity"))]), errors="coerce").iloc[0]
    raw_unit = _unit(row.get("reference_unit", row.get("ref_unit", "")))
    area = pd.to_numeric(
        pd.Series([row.get("reference_area", row.get("correct_normalization_area_m2", row.get("ref_area_value")))]),
        errors="coerce",
    ).iloc[0]

    if raw_unit in {"t/level", "tonne/level", "tonnes/level", "t"}:
        if math.isfinite(raw_quantity) and math.isfinite(area) and area > 0:
            return raw_quantity * 1000.0 / area, "kg/m2"
        return math.nan, "kg/m2"
    if raw_unit in {"kg/m2", "kg/m^2", "kg"}:
        return float(raw_quantity), raw_unit
    if raw_unit in {"m3/m2", "m3/m^2", "m3"}:
        return float(raw_quantity), raw_unit
    return float(raw_quantity) if math.isfinite(raw_quantity) else math.nan, raw_unit


def _mapping_id(row: pd.Series, index: int) -> str:
    if not _blank(row.get("mapping_id")):
        return _clean(row.get("mapping_id"))
    if not _blank(row.get("id")):
        return _clean(row.get("id"))
    case = _clean(row.get("case_study", row.get("case study", "")))
    option = _clean(row.get("design_option", row.get("ref_design_option", "")))
    category = _clean(row.get("reference_category", row.get("ref_category", "")))
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{case}_{option}_{category}").strip("_")
    return slug or f"mapping_{index}"


def _compatible_run(mapping_run: str, run_id: str) -> bool:
    if _blank(mapping_run):
        return True
    return _clean(mapping_run) == run_id


def _select_structural_class(row: pd.Series, run_id: str, design_map: pd.DataFrame) -> str:
    if not _blank(row.get("structural_class")):
        return _clean(row.get("structural_class"))
    if design_map.empty:
        return ""
    case = _clean(row.get("case_study", ""))
    option = _clean(row.get("design_option", row.get("ref_design_option", "")))
    if not case or not option:
        return ""
    match = design_map[
        (design_map.get("case_study", "").map(_norm_text) == _norm_text(case))
        & (design_map.get("design_option", "").map(_norm_text) == _norm_text(option))
        & (design_map.get("run", "").astype(str) == run_id)
    ]
    if match.empty:
        return ""
    return _clean(match.iloc[0].get("structural_class"))


def normalize_boundary_mapping_for_run(
    mapping: pd.DataFrame,
    *,
    run_id: str,
    case_study: str,
    design_map: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convert reviewed boundary mappings into strict aggregation rows for one run."""
    design_map = design_map if design_map is not None else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for idx, row in mapping.iterrows():
        row_case = _clean(row.get("case_study", row.get("case study", "")))
        if row_case and case_study and row_case != case_study:
            continue
        if not _compatible_run(row.get("run", ""), run_id):
            continue

        source_fields = _parse_list(row.get("source_columns", row.get("tool_absolute_columns", row.get("tool_component_fields", ""))))
        source_columns = [
            field if field.endswith("_kg") or field.endswith("_m3") else _mass_column_from_per_m2(field)
            for field in source_fields
        ]
        reference_quantity, reference_unit = _reference_quantity_and_unit(row)
        area = row.get("reference_area", row.get("correct_normalization_area_m2", row.get("ref_area_value", np.nan)))
        structural_class = _select_structural_class(row, run_id, design_map)
        if not design_map.empty and not _blank(row.get("ref_design_option", row.get("design_option", ""))) and not structural_class:
            continue
        normalized = reference_unit in {"kg/m2", "kg/m^2", "m3/m2", "m3/m^2"}
        rows.append(
            {
                "mapping_id": _mapping_id(row, int(idx)),
                "case_study": row_case or case_study,
                "run_id": run_id,
                "design_option": _clean(row.get("design_option", row.get("ref_design_option", ""))),
                "reference_category": _clean(row.get("reference_category", row.get("ref_category", ""))),
                "reference_quantity": reference_quantity,
                "reference_unit": reference_unit,
                "reference_area": area,
                "reference_area_scope": row.get("reference_area_scope", row.get("ref_area_scope", "")),
                "comparison_unit": "kg/m2" if normalized else reference_unit,
                "structural_class": structural_class,
                "reference_component_scope": row.get(
                    "reference_component_scope",
                    row.get("components_explicitly_included", ""),
                ),
                "source_columns": ";".join(source_columns),
                "boundary_confidence": row.get("boundary_confidence", ""),
                "comparison_status_review": row.get("comparison_status", ""),
                "source_page_table_row": row.get("source_page_table_row", ""),
            }
        )
    return pd.DataFrame(rows)


def _record_violation(rows: list[dict[str, Any]], **kwargs: Any) -> None:
    rows.append(
        {
            "run_id": kwargs.get("run_id", ""),
            "file": kwargs.get("file", ""),
            "row": kwargs.get("row", ""),
            "invariant": kwargs.get("invariant", ""),
            "detail": kwargs.get("detail", ""),
            "severity": kwargs.get("severity", "ERROR"),
        }
    )


def audit_mass_summary(summary: pd.DataFrame, *, run_id: str, file: Path) -> pd.DataFrame:
    violations: list[dict[str, Any]] = []
    mass_cols = [c for c in summary.columns if "_mass_" in c or c.endswith("_mass_kg")]
    volume_cols = [c for c in summary.columns if "_volume_" in c or c.endswith("_volume_m3")]
    for col in mass_cols:
        if not col.endswith("_kg"):
            _record_violation(violations, run_id=run_id, file=str(file), invariant="mass_fields_kg", detail=col)
    for col in volume_cols:
        if not col.endswith("_m3"):
            _record_violation(violations, run_id=run_id, file=str(file), invariant="volume_fields_m3", detail=col)
    for required in ["assembly_id", "case_id", "rank", "rank_carbon", "structural_class"]:
        if required not in summary.columns:
            _record_violation(violations, run_id=run_id, file=str(file), invariant="joinable_assembly_identifiers", detail=required)
    for status_col in [
        "floor_component_status",
        "primary_beam_component_status",
        "secondary_beam_component_status",
        "column_component_status",
        "lateral_component_status",
    ]:
        if status_col not in summary.columns:
            _record_violation(violations, run_id=run_id, file=str(file), invariant="component_status_fields", detail=status_col)

    tol = 1e-6
    for idx, row in summary.iterrows():
        for material in MASS_MATERIALS:
            component_cols = [f"{component}_{material}_mass_kg" for component in COMPONENTS if f"{component}_{material}_mass_kg" in summary.columns]
            total_col = f"{material}_mass_kg"
            if total_col in summary.columns and component_cols:
                expected = pd.to_numeric(row[component_cols], errors="coerce").sum(min_count=1)
                actual = pd.to_numeric(pd.Series([row[total_col]]), errors="coerce").iloc[0]
                if pd.notna(expected) and pd.notna(actual) and abs(float(expected) - float(actual)) > tol:
                    _record_violation(violations, run_id=run_id, file=str(file), row=idx, invariant="material_mass_total_matches_components", detail=total_col)
        if "steel_mass_kg" in summary.columns and "rebar_mass_kg" in summary.columns and "total_material_mass_kg" in summary.columns:
            material_cols = [f"{m}_mass_kg" for m in MASS_MATERIALS if f"{m}_mass_kg" in summary.columns]
            expected = pd.to_numeric(row[material_cols], errors="coerce").sum(min_count=1)
            actual = pd.to_numeric(pd.Series([row["total_material_mass_kg"]]), errors="coerce").iloc[0]
            if pd.notna(expected) and pd.notna(actual) and abs(float(expected) - float(actual)) > tol:
                _record_violation(violations, run_id=run_id, file=str(file), row=idx, invariant="total_mass_matches_material_sums", detail="total_material_mass_kg")
        complete = str(row.get("assembly_complete", "True")).strip().lower() == "true"
        eligible = str(row.get("eligible_for_ranking", "True")).strip().lower() == "true"
        rank = pd.to_numeric(pd.Series([row.get("rank")]), errors="coerce").iloc[0]
        if (not complete or not eligible) and pd.notna(rank):
            _record_violation(violations, run_id=run_id, file=str(file), row=idx, invariant="invalid_assembly_ranked", detail=f"rank={rank}")
        for component, status_col in [
            ("floor", "floor_component_status"),
            ("primary_beam", "primary_beam_component_status"),
            ("secondary_beam", "secondary_beam_component_status"),
            ("column", "column_component_status"),
            ("lateral", "lateral_component_status"),
        ]:
            status = _norm_text(row.get(status_col))
            if "failed" in status or status in {"no_feasible_candidate", "quantity_failed", "secondary_spacing_unverified"}:
                qcols = [c for c in summary.columns if c.startswith(f"{component}_") and (c.endswith("_mass_kg") or c.endswith("_volume_m3"))]
                vals = pd.to_numeric(row[qcols], errors="coerce") if qcols else pd.Series(dtype=float)
                if not vals.empty and (vals.fillna(0.0) == 0.0).all() and vals.notna().all():
                    _record_violation(violations, run_id=run_id, file=str(file), row=idx, invariant="failed_required_quantities_not_zero_filled", detail=component)
    return pd.DataFrame(violations)


def audit_aligned_comparisons(aligned: pd.DataFrame, mapping: pd.DataFrame | None = None) -> pd.DataFrame:
    violations: list[dict[str, Any]] = []
    for idx, row in aligned.iterrows():
        run_id = _clean(row.get("run id", row.get("run_id", "")))
        status = _clean(row.get("calculation status"))
        ref_unit = _unit(row.get("reference unit"))
        comp_unit = _unit(row.get("comparison unit"))
        source_cols = _parse_list(row.get("source columns used", ""))
        if status == "CALCULATED":
            if ref_unit not in VALID_REF_UNITS or comp_unit not in VALID_REF_UNITS:
                _record_violation(violations, run_id=run_id, row=idx, invariant="reference_tool_unit_mismatch", detail=f"{ref_unit}->{comp_unit}")
            ref_norm = "/" in ref_unit
            comp_norm = "/" in comp_unit
            area = pd.to_numeric(pd.Series([row.get("reference area")]), errors="coerce").iloc[0]
            if (ref_norm or comp_norm) and not math.isfinite(area):
                _record_violation(violations, run_id=run_id, row=idx, invariant="normalized_comparison_requires_reference_area", detail=_clean(row.get("mapping ID")))
            if ref_norm != comp_norm:
                _record_violation(violations, run_id=run_id, row=idx, invariant="reference_tool_unit_mismatch", detail=f"{ref_unit}->{comp_unit}")
            if len(source_cols) == 1 and re.search(r"\\b(total|all|combined|beams and columns|beam\\+column|primary\\+secondary)\\b", _norm_text(row.get("reference category"))):
                _record_violation(violations, run_id=run_id, row=idx, invariant="combined_category_single_component_unintentional", detail=_clean(row.get("mapping ID")))
    return pd.DataFrame(violations)


def build_before_after_regression(current: dict[str, pd.DataFrame], before: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    compare_cols = [
        "total_material_mass_kg",
        "concrete_mass_kg",
        "rebar_mass_kg",
        "steel_mass_kg",
        "timber_mass_kg",
        "screed_mass_kg",
        "total_material_volume_m3",
    ]
    for run_id, cur in current.items():
        base = before.get(run_id)
        if base is None:
            for _, row in cur.iterrows():
                rows.append({
                    "run_id": run_id,
                    "assembly_id": row.get("assembly_id"),
                    "structural_class": row.get("structural_class"),
                    "quantity": "",
                    "before": np.nan,
                    "after": np.nan,
                    "delta": np.nan,
                    "status": "NO_BASELINE",
                })
            continue
        keys = ["structural_class"]
        merged = cur.merge(base, on=keys, how="outer", suffixes=("_after", "_before"), indicator=True)
        for _, row in merged.iterrows():
            for col in compare_cols:
                after = pd.to_numeric(pd.Series([row.get(f"{col}_after")]), errors="coerce").iloc[0]
                prior = pd.to_numeric(pd.Series([row.get(f"{col}_before")]), errors="coerce").iloc[0]
                rows.append({
                    "run_id": run_id,
                    "assembly_id": row.get("assembly_id_after", row.get("assembly_id_before")),
                    "structural_class": row.get("structural_class"),
                    "quantity": col,
                    "before": prior,
                    "after": after,
                    "delta": after - prior if pd.notna(after) and pd.notna(prior) else np.nan,
                    "status": row.get("_merge"),
                })
    return pd.DataFrame(rows)


def run_mass_reporting_workflow(
    *,
    current_roots: list[Path],
    mapping_path: Path,
    output_dir: Path,
    design_option_map_path: Path | None = None,
    before_roots: list[Path] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_csv(mapping_path)
    design_map = _load_design_option_map(design_option_map_path)
    aligned_parts: list[pd.DataFrame] = []
    invariant_parts: list[pd.DataFrame] = []
    current_by_run: dict[str, pd.DataFrame] = {}

    for summary_path in _find_mass_summaries(current_roots):
        summary = pd.read_csv(summary_path)
        run_id = _summary_case_id(summary_path, summary)
        case_study = _case_from_run_id(run_id, design_map)
        current_by_run[run_id] = summary
        invariant_parts.append(audit_mass_summary(summary, run_id=run_id, file=summary_path))
        normalized_mapping = normalize_boundary_mapping_for_run(
            mapping,
            run_id=run_id,
            case_study=case_study,
            design_map=design_map,
        )
        if normalized_mapping.empty:
            continue
        aligned = aggregate_reference_aligned_quantities(summary, normalized_mapping)
        aligned.insert(0, "run id", run_id)
        aligned.insert(1, "run output path", str(summary_path.parent))
        aligned_parts.append(aligned)

    aligned_all = pd.concat(aligned_parts, ignore_index=True) if aligned_parts else pd.DataFrame()
    invariant_parts.append(audit_aligned_comparisons(aligned_all, mapping))
    nonempty_invariants = [part for part in invariant_parts if not part.empty]
    invariants = pd.concat(nonempty_invariants, ignore_index=True) if nonempty_invariants else pd.DataFrame(
        columns=["run_id", "file", "row", "invariant", "detail", "severity"]
    )

    before_by_run: dict[str, pd.DataFrame] = {}
    for summary_path in _find_mass_summaries(before_roots or []):
        summary = pd.read_csv(summary_path)
        before_by_run[_summary_case_id(summary_path, summary)] = summary
    regression = build_before_after_regression(current_by_run, before_by_run)

    aligned_all.to_csv(output_dir / "mass_reference_aligned_all_cases.csv", index=False)
    invariants.to_csv(output_dir / "mass_invariant_violations.csv", index=False)
    regression.to_csv(output_dir / "mass_before_after_regression.csv", index=False)
    return aligned_all, invariants, regression


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mass-only validation/calibration reporting workflow.")
    parser.add_argument("--current-root", action="append", required=True, help="Run root or summary_assemblies_ranked_mass.csv path. Repeatable.")
    parser.add_argument("--before-root", action="append", default=[], help="Optional before/baseline root. Repeatable.")
    parser.add_argument("--mapping", required=True, help="Reviewed reference_boundary_mapping.csv.")
    parser.add_argument("--output-dir", required=True, help="Directory for consolidated mass outputs.")
    parser.add_argument("--design-option-map", default="", help="Optional calibration_dataset.csv with run/design_option/structural_class mapping.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_mass_reporting_workflow(
        current_roots=[Path(p) for p in args.current_root],
        before_roots=[Path(p) for p in args.before_root],
        mapping_path=Path(args.mapping),
        output_dir=Path(args.output_dir),
        design_option_map_path=Path(args.design_option_map) if args.design_option_map else None,
    )


if __name__ == "__main__":
    main()
