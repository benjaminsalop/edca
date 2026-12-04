#!/usr/bin/env python3
"""Create a fail-closed, immutable reference observation crosswalk seed.

This script intentionally derives *reference* identity only.  It does not
infer an EDCA output selector from names, values, rank, or spreadsheet order.
Those selectors require explicit review before a row may be marked Verified.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "diagnostics" / "pre_adjustment_baseline_20260728" / "FROZEN_BASELINE_OBSERVATIONS.csv"
OUT = ROOT / "inputs" / "validation" / "observation_crosswalk.csv"
# A source cell can legitimately be reused for more than one declared model
# comparison.  The audited prediction cluster is therefore part of the
# immutable comparison identity; it is not an output lookup or fuzzy key.
IDENTITY = (
    "case", "workbook", "sheet", "ref_cell", "design", "component", "material",
    "reference_quantity", "units", "edca_prediction_cluster_id",
)


def stable_id(row: pd.Series) -> str:
    value = "|".join(str(row.get(column, "") if pd.notna(row.get(column, "")) else "") for column in IDENTITY)
    return "REFV1-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16].upper()


def status(row: pd.Series) -> tuple[str, str]:
    source_status = str(row.get("observation_status", "")).upper()
    reason = str(row.get("exclusion_reason", "") or "")
    if source_status in {"NOT_MODELED", "NOT_COMPARABLE", "EXCLUDED_FROM_METRICS"}:
        return "Unresolved", reason or f"authoritative register status: {source_status}"
    return "Requires manual review", "reference identity is pinned; no explicit current EDCA output selector has been reviewed"


def main() -> None:
    source = pd.read_csv(SOURCE, low_memory=False)
    records = []
    for _, row in source.iterrows():
        mapping_status, mapping_reason = status(row)
        records.append({
            "observation_id": stable_id(row),
            "legacy_observation_id": row.get("observation_id"),
            "reference_source": row.get("reference_source"),
            "reference_source_detail": row.get("reference_source_detail"),
            "project_case": row.get("case"),
            "reference_design": row.get("design"),
            "system_family": row.get("system_family"),
            "component": row.get("component"),
            "material": row.get("material"),
            "reference_quantity": row.get("reference_quantity"),
            "units": row.get("units"),
            "reference_workbook": row.get("workbook"),
            "reference_sheet": row.get("sheet"),
            "reference_cell": row.get("ref_cell"),
            "reference_scope": row.get("known_inclusions"),
            "reference_exclusions": row.get("known_exclusions"),
            "comparability_classification": row.get("comparability_grade"),
            "mapping_status": mapping_status,
            "mapping_reason": mapping_reason,
            # These are deliberately blank until a reviewer supplies an exact
            # control ID, output field, and non-rank-based assembly selector.
            "edca_case_id": "",
            "edca_output_field": "",
            "edca_component": "",
            "edca_material": "",
            "edca_scope": "",
            "assembly_selector_json": "",
            "mapping_evidence": "",
        })
    out = pd.DataFrame(records)
    if out.observation_id.duplicated().any():
        raise ValueError("stable reference identity collision")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {len(out)} fail-closed reference rows to {OUT}")


if __name__ == "__main__":
    main()
