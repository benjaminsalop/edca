from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd


PROVENANCE_COLUMNS = [
    "source",
    "source_reference",
    "source_page_or_table",
    "provenance_category",
    "applicability_note",
    "design_code",
    "active_status",
]

VALID_UNITS = {
    "length_unit": {"", "m", "mm", "cm", "ft", "in"},
    "section_dim_unit": {"", "m", "mm", "cm", "ft", "in"},
    "volume_unit": {"", "m3", "ft3"},
    "mass_unit": {"", "kg", "lb"},
}


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def _txt(value: Any) -> str:
    return "" if _blank(value) else str(value).strip()


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def validate_catalogue_rows(
    current_catalogue: pd.DataFrame,
    *,
    previous_catalogue: pd.DataFrame | None = None,
    variant_id_col: str = "beam_variant_id",
) -> pd.DataFrame:
    """Validate catalogue-row provenance and non-destructive additions.

    This reports problems only; it does not create or modify catalogue rows.
    Existing legacy rows are allowed to lack new provenance columns. Rows whose
    variant IDs are absent from *previous_catalogue* are treated as additions
    and must carry complete provenance.
    """
    violations: list[dict[str, Any]] = []
    if variant_id_col not in current_catalogue.columns:
        return pd.DataFrame([{
            "variant_id": "",
            "row": "",
            "check": "variant_id_column_missing",
            "detail": variant_id_col,
        }])

    current_ids = current_catalogue[variant_id_col].fillna("").astype(str).str.strip()
    duplicate_ids = current_ids[current_ids.duplicated(keep=False) & current_ids.ne("")]
    for idx in duplicate_ids.index:
        violations.append({"variant_id": current_ids.loc[idx], "row": idx, "check": "duplicate_variant_id", "detail": ""})

    previous_ids = set()
    if previous_catalogue is not None and variant_id_col in previous_catalogue.columns:
        previous_ids = set(previous_catalogue[variant_id_col].dropna().astype(str).str.strip())
        previous_by_id = previous_catalogue.set_index(variant_id_col, drop=False)
    else:
        previous_by_id = pd.DataFrame()

    for idx, row in current_catalogue.iterrows():
        vid = _txt(row.get(variant_id_col))
        is_new = bool(previous_ids) and vid not in previous_ids
        for col in ["beam_width", "beam_depth", "max_span"]:
            if col in current_catalogue.columns:
                val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
                if pd.notna(val) and val <= 0:
                    violations.append({"variant_id": vid, "row": idx, "check": "positive_dimensions", "detail": col})
        for col, allowed in VALID_UNITS.items():
            if col in current_catalogue.columns and _txt(row.get(col)).lower() not in allowed:
                violations.append({"variant_id": vid, "row": idx, "check": "valid_units", "detail": f"{col}={row.get(col)}"})
        span_min = pd.to_numeric(pd.Series([row.get("span_min")]), errors="coerce").iloc[0] if "span_min" in current_catalogue.columns else float("nan")
        span_max = pd.to_numeric(pd.Series([row.get("span_max")]), errors="coerce").iloc[0] if "span_max" in current_catalogue.columns else float("nan")
        if pd.notna(span_min) and pd.notna(span_max) and span_min > span_max:
            violations.append({"variant_id": vid, "row": idx, "check": "span_limits_noncontradictory", "detail": f"{span_min}>{span_max}"})
        code = _txt(row.get("design_code", row.get("selected_code", row.get("requested_code", ""))))
        if is_new and not code:
            violations.append({"variant_id": vid, "row": idx, "check": "explicit_code_family", "detail": ""})
        if is_new:
            for col in PROVENANCE_COLUMNS:
                if col not in current_catalogue.columns or _blank(row.get(col)):
                    violations.append({"variant_id": vid, "row": idx, "check": "new_row_missing_provenance", "detail": col})
        if vid in previous_ids and not previous_by_id.empty:
            old = previous_by_id.loc[vid]
            if isinstance(old, pd.DataFrame):
                old = old.iloc[0]
            for col in [c for c in current_catalogue.columns if c in previous_by_id.columns]:
                old_val = _txt(old.get(col))
                new_val = _txt(row.get(col))
                if old_val != new_val and col not in {"active_status", "calibration_cases", "validation_cases", "uncertainty_note"}:
                    violations.append({"variant_id": vid, "row": idx, "check": "existing_sourced_row_changed", "detail": col})

    dimension_cols = [c for c in ["material_timber_id", "material_steel_id", "beam_width", "beam_depth", "max_span"] if c in current_catalogue.columns]
    capacity_cols = [c for c in ["moment_capacity", "shear_capacity", "load_capacity"] if c in current_catalogue.columns]
    if dimension_cols and capacity_cols:
        grouped = current_catalogue.groupby(dimension_cols, dropna=False)
        for _, group in grouped:
            if len(group) <= 1:
                continue
            for cap in capacity_cols:
                vals = _num(group[cap]).dropna().round(6).unique()
                if len(vals) > 1:
                    for idx in group.index:
                        violations.append({
                            "variant_id": _txt(current_catalogue.loc[idx, variant_id_col]),
                            "row": idx,
                            "check": "duplicate_dimensions_conflicting_capacities",
                            "detail": cap,
                        })
    return pd.DataFrame(violations, columns=["variant_id", "row", "check", "detail"])


def build_reference_catalogue_mapping_status(
    coverage_matrix: pd.DataFrame,
    current_catalogue: pd.DataFrame,
    reference_mappings: pd.DataFrame,
) -> pd.DataFrame:
    """Report reference-to-catalogue mapping status without adding rows."""
    variant_cols = [c for c in ["mapped_catalogue_variant", "beam_variant_id", "variant_id"] if c in coverage_matrix.columns]
    map_cols = [c for c in ["mapped_catalogue_variant", "beam_variant_id", "variant_id"] if c in reference_mappings.columns]
    catalogue_ids = set()
    for col in ["beam_variant_id", "variant_id", "system_variant"]:
        if col in current_catalogue.columns:
            catalogue_ids |= set(current_catalogue[col].dropna().astype(str).str.strip())
    rows: list[dict[str, Any]] = []
    for idx, ref in coverage_matrix.iterrows():
        mapped = ""
        for col in variant_cols:
            if not _blank(ref.get(col)):
                mapped = _txt(ref.get(col))
                break
        if not mapped and map_cols:
            key = _txt(ref.get("reference_id", ref.get("mapping_id", idx)))
            for map_col in ["reference_id", "mapping_id", "id"]:
                if map_col in reference_mappings.columns:
                    match = reference_mappings[reference_mappings[map_col].astype(str) == key]
                    if not match.empty:
                        for col in map_cols:
                            if not _blank(match.iloc[0].get(col)):
                                mapped = _txt(match.iloc[0].get(col))
                                break
                    if mapped:
                        break
        required_attrs = ["material", "grade", "design_code", "source", "source_reference"]
        missing = [attr for attr in required_attrs if attr in coverage_matrix.columns and _blank(ref.get(attr))]
        approved = mapped in catalogue_ids
        excluded = str(ref.get("excluded", ref.get("remains_excluded", ""))).strip().lower() in {"true", "1", "yes", "excluded"}
        rows.append({
            "reference_row": idx,
            "reference_id": _txt(ref.get("reference_id", ref.get("mapping_id", idx))),
            "mapped_catalogue_variant": mapped,
            "mapping_type": _txt(ref.get("mapping_type", "direct" if mapped else "unmapped")),
            "match_confidence": _txt(ref.get("match_confidence", ref.get("confidence", ""))),
            "missing_attribute": ";".join(missing),
            "approved_catalogue_addition_exists": approved,
            "row_remains_excluded": excluded or not approved,
        })
    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Catalogue provenance validation and reference coverage status reporting.")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--current", required=True)
    v.add_argument("--previous", default="")
    v.add_argument("--output", required=True)
    c = sub.add_parser("coverage")
    c.add_argument("--coverage-matrix", required=True)
    c.add_argument("--catalogue", required=True)
    c.add_argument("--reference-mappings", required=True)
    c.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "validate":
        current = pd.read_csv(args.current)
        previous = pd.read_csv(args.previous) if args.previous else None
        out = validate_catalogue_rows(current, previous_catalogue=previous)
    else:
        out = build_reference_catalogue_mapping_status(
            pd.read_csv(args.coverage_matrix),
            pd.read_csv(args.catalogue),
            pd.read_csv(args.reference_mappings),
        )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


if __name__ == "__main__":
    main()
