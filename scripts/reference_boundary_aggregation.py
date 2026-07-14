from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "mapping ID",
    "case study",
    "design option",
    "reference category",
    "reference quantity",
    "reference unit",
    "reference area",
    "reference area scope",
    "tool aggregation formula",
    "tool absolute quantity",
    "tool normalized quantity",
    "comparison unit",
    "signed error",
    "percentage error",
    "calculation status",
    "refusal reason",
    "source columns used",
]

IDENTITY_COLUMNS = {
    "assembly_id",
    "case_id",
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
    "rank",
    "rank_carbon",
}

MAPPING_ALIASES = {
    "mapping_id": ["mapping_id", "mapping ID", "id"],
    "case_study": ["case_study", "case study", "case"],
    "design_option": ["design_option", "design option", "ref_design_option"],
    "reference_category": ["reference_category", "reference category", "ref_category"],
    "reference_quantity": ["reference_quantity", "reference quantity", "ref_quantity"],
    "reference_unit": ["reference_unit", "reference unit", "ref_unit"],
    "reference_area": [
        "reference_area",
        "reference area",
        "correct_normalization_area_m2",
        "ref_area_value",
    ],
    "reference_area_scope": ["reference_area_scope", "reference area scope", "ref_area_scope"],
    "comparison_unit": ["comparison_unit", "comparison unit"],
    "source_columns": [
        "source_columns",
        "source columns",
        "tool_source_columns",
        "tool aggregation columns",
        "tool_absolute_columns",
    ],
    "tool_component_scope": ["tool_component_scope", "tool component scope"],
    "reference_component_scope": [
        "reference_component_scope",
        "reference component scope",
        "component_scope",
        "component scope",
    ],
}

ABSOLUTE_UNITS = {"kg", "m3"}
NORMALIZED_UNITS = {"kg/m2", "kg/m^2", "m3/m2", "m3/m^2"}
UNIT_KIND = {
    "kg": "mass",
    "kg/m2": "mass",
    "kg/m^2": "mass",
    "m3": "volume",
    "m3/m2": "volume",
    "m3/m^2": "volume",
}


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def _mapping_value(row: pd.Series, canonical: str, default: Any = "") -> Any:
    for name in MAPPING_ALIASES.get(canonical, [canonical]):
        if name in row.index and not _is_blank(row[name]):
            return row[name]
    return default


def _float_or_nan(value: Any) -> float:
    try:
        if _is_blank(value):
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _normalise_unit(unit: Any) -> str:
    text = str(unit).strip().lower().replace(" ", "")
    text = text.replace("²", "2")
    return text


def _is_normalized(unit: str) -> bool:
    return unit in NORMALIZED_UNITS


def _parse_source_columns(value: Any) -> list[str]:
    if _is_blank(value):
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    for delimiter in (";", "|", "+"):
        if delimiter in text:
            return [part.strip() for part in text.split(delimiter) if part.strip()]
    return [text]


def _source_columns_json(source_columns: list[str]) -> str:
    return json.dumps(source_columns, separators=(",", ":"))


def _formula(source_columns: list[str]) -> str:
    return " + ".join(source_columns)


def _refusal(
    row: pd.Series,
    *,
    status: str,
    reason: str,
    source_columns: list[str] | None = None,
) -> dict[str, Any]:
    source_columns = source_columns or _parse_source_columns(_mapping_value(row, "source_columns"))
    return {
        "mapping ID": _mapping_value(row, "mapping_id"),
        "case study": _mapping_value(row, "case_study"),
        "design option": _mapping_value(row, "design_option"),
        "reference category": _mapping_value(row, "reference_category"),
        "reference quantity": _mapping_value(row, "reference_quantity", np.nan),
        "reference unit": _mapping_value(row, "reference_unit"),
        "reference area": _mapping_value(row, "reference_area", np.nan),
        "reference area scope": _mapping_value(row, "reference_area_scope"),
        "tool aggregation formula": _formula(source_columns),
        "tool absolute quantity": np.nan,
        "tool normalized quantity": np.nan,
        "comparison unit": _mapping_value(row, "comparison_unit", _mapping_value(row, "reference_unit")),
        "signed error": np.nan,
        "percentage error": np.nan,
        "calculation status": status,
        "refusal reason": reason,
        "source columns used": _source_columns_json(source_columns),
    }


def _selector_columns(mapping_row: pd.Series, summary_columns: set[str]) -> dict[str, Any]:
    selectors: dict[str, Any] = {}
    for col in IDENTITY_COLUMNS & summary_columns:
        if col in mapping_row.index and not _is_blank(mapping_row[col]):
            selectors[col] = mapping_row[col]
    selector_column = mapping_row.get("selector_column", "")
    selector_value = mapping_row.get("selector_value", "")
    if not _is_blank(selector_column) and not _is_blank(selector_value):
        selectors[str(selector_column).strip()] = selector_value
    return selectors


def _select_assembly(summary: pd.DataFrame, mapping_row: pd.Series) -> tuple[pd.Series | None, str]:
    selectors = _selector_columns(mapping_row, set(summary.columns))
    if not selectors:
        return None, "unknown_assembly_mapping"

    matched = summary.copy()
    for col, expected in selectors.items():
        if col not in matched.columns:
            return None, f"selector_column_missing:{col}"
        if col == "assembly_id":
            expected_num = _float_or_nan(expected)
            if not math.isfinite(expected_num):
                return None, "assembly_id_not_numeric"
            matched = matched[pd.to_numeric(matched[col], errors="coerce") == expected_num]
        else:
            matched = matched[matched[col].fillna("").astype(str) == str(expected)]

    if len(matched) == 0:
        return None, "no_matching_assembly"
    if len(matched) > 1:
        return None, "ambiguous_assembly_mapping"
    return matched.iloc[0], ""


def _scope_parts(value: Any) -> set[str]:
    if _is_blank(value):
        return set()
    text = str(value).strip().lower()
    for sep in ["+", "|", ";", ","]:
        text = text.replace(sep, " ")
    return {part for part in text.split() if part not in {"and", "&"}}


def _column_scope(source_columns: list[str]) -> set[str]:
    scopes = set()
    for col in source_columns:
        if col.startswith("primary_beam_"):
            scopes.add("primary_beam")
        elif col.startswith("secondary_beam_"):
            scopes.add("secondary_beam")
        else:
            scopes.add(col.split("_", 1)[0])
    return scopes


def _scope_mismatch(mapping_row: pd.Series, source_columns: list[str]) -> str:
    reference_scope = _scope_parts(_mapping_value(mapping_row, "reference_component_scope"))
    tool_scope = _scope_parts(_mapping_value(mapping_row, "tool_component_scope"))
    inferred_tool_scope = _column_scope(source_columns)
    if tool_scope and tool_scope != inferred_tool_scope:
        return "tool_component_scope_mismatch"
    if reference_scope and reference_scope != inferred_tool_scope:
        return "component_scope_mismatch"
    return ""


def _validate_units(reference_unit: str, comparison_unit: str) -> str:
    if reference_unit not in ABSOLUTE_UNITS | NORMALIZED_UNITS:
        return "unknown_reference_unit"
    if comparison_unit not in ABSOLUTE_UNITS | NORMALIZED_UNITS:
        return "unknown_comparison_unit"
    if UNIT_KIND[reference_unit] != UNIT_KIND[comparison_unit]:
        return "unit_dimension_mismatch"
    if reference_unit in ABSOLUTE_UNITS and comparison_unit in NORMALIZED_UNITS:
        return "absolute_reference_to_normalized_comparison_disallowed"
    if reference_unit in NORMALIZED_UNITS and comparison_unit in ABSOLUTE_UNITS:
        return "normalized_reference_to_absolute_comparison_disallowed"
    return ""


def aggregate_reference_aligned_quantities(
    summary_assemblies_ranked_mass: pd.DataFrame,
    reference_boundary_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Align reviewed reference quantities to explicit mass-summary aggregations.

    The mapping is intentionally strict. It must provide a unique assembly selector
    and exact ``source_columns`` to sum. Area-normalized comparisons require an
    explicit finite ``reference_area``; no total-GFA fallback is used.
    """
    results: list[dict[str, Any]] = []

    for _, mapping_row in reference_boundary_mapping.iterrows():
        source_columns = _parse_source_columns(_mapping_value(mapping_row, "source_columns"))
        if not source_columns:
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason="unknown_component_mapping",
                    source_columns=source_columns,
                )
            )
            continue

        missing_cols = [col for col in source_columns if col not in summary_assemblies_ranked_mass.columns]
        if missing_cols:
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason=f"unknown_tool_columns:{','.join(missing_cols)}",
                    source_columns=source_columns,
                )
            )
            continue

        scope_reason = _scope_mismatch(mapping_row, source_columns)
        if scope_reason:
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason=scope_reason,
                    source_columns=source_columns,
                )
            )
            continue

        assembly, selector_reason = _select_assembly(summary_assemblies_ranked_mass, mapping_row)
        if assembly is None:
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason=selector_reason,
                    source_columns=source_columns,
                )
            )
            continue

        values = pd.to_numeric(assembly[source_columns], errors="coerce")
        if values.isna().any():
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason="source_quantity_nan",
                    source_columns=source_columns,
                )
            )
            continue

        reference_quantity = _float_or_nan(_mapping_value(mapping_row, "reference_quantity"))
        reference_unit = _normalise_unit(_mapping_value(mapping_row, "reference_unit"))
        comparison_unit = _normalise_unit(
            _mapping_value(mapping_row, "comparison_unit", _mapping_value(mapping_row, "reference_unit"))
        )
        unit_reason = _validate_units(reference_unit, comparison_unit)
        if unit_reason:
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason=unit_reason,
                    source_columns=source_columns,
                )
            )
            continue
        if not math.isfinite(reference_quantity):
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason="reference_quantity_missing",
                    source_columns=source_columns,
                )
            )
            continue

        reference_area = _float_or_nan(_mapping_value(mapping_row, "reference_area"))
        reference_area_scope = _mapping_value(mapping_row, "reference_area_scope")
        needs_area = _is_normalized(reference_unit) or _is_normalized(comparison_unit)
        if needs_area and not math.isfinite(reference_area):
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason="reference_area_missing",
                    source_columns=source_columns,
                )
            )
            continue
        if math.isfinite(reference_area) and reference_area <= 0:
            results.append(
                _refusal(
                    mapping_row,
                    status="REFUSED",
                    reason="reference_area_nonpositive",
                    source_columns=source_columns,
                )
            )
            continue

        tool_absolute = float(values.sum())
        tool_normalized = tool_absolute / reference_area if math.isfinite(reference_area) else np.nan
        tool_comparison = tool_normalized if _is_normalized(comparison_unit) else tool_absolute
        signed_error = tool_comparison - reference_quantity
        percentage_error = (
            signed_error / reference_quantity * 100.0
            if reference_quantity != 0
            else np.nan
        )

        results.append(
            {
                "mapping ID": _mapping_value(mapping_row, "mapping_id"),
                "case study": _mapping_value(mapping_row, "case_study"),
                "design option": _mapping_value(mapping_row, "design_option"),
                "reference category": _mapping_value(mapping_row, "reference_category"),
                "reference quantity": reference_quantity,
                "reference unit": reference_unit,
                "reference area": reference_area,
                "reference area scope": reference_area_scope,
                "tool aggregation formula": _formula(source_columns),
                "tool absolute quantity": tool_absolute,
                "tool normalized quantity": tool_normalized,
                "comparison unit": comparison_unit,
                "signed error": signed_error,
                "percentage error": percentage_error,
                "calculation status": "CALCULATED",
                "refusal reason": "",
                "source columns used": _source_columns_json(source_columns),
            }
        )

    return pd.DataFrame(results, columns=OUTPUT_COLUMNS)


def write_reference_aligned_tool_quantities(
    summary_assemblies_ranked_mass_path: str | Path,
    reference_boundary_mapping_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    summary = pd.read_csv(summary_assemblies_ranked_mass_path)
    mapping = pd.read_csv(reference_boundary_mapping_path)
    aligned = aggregate_reference_aligned_quantities(summary, mapping)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(output, index=False)
    return aligned


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build reference_aligned_tool_quantities.csv from "
            "summary_assemblies_ranked_mass.csv and reference_boundary_mapping.csv."
        )
    )
    parser.add_argument("--mass-summary", required=True, help="Path to summary_assemblies_ranked_mass.csv")
    parser.add_argument("--mapping", required=True, help="Path to reference_boundary_mapping.csv")
    parser.add_argument(
        "--output",
        default="reference_aligned_tool_quantities.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    write_reference_aligned_tool_quantities(args.mass_summary, args.mapping, args.output)


if __name__ == "__main__":
    main()
