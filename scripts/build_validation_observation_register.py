#!/usr/bin/env python3
"""Build the immutable V3 reference-observation register without predictions.

Reference identity and classification come only from the frozen authoritative
scope register.  This script deliberately has no access to EDCA quantities,
ranks, or residuals.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "diagnostics" / "pre_adjustment_baseline_20260728" / "FROZEN_BASELINE_OBSERVATIONS.csv"
OUT = ROOT / "inputs" / "validation" / "observation_register_v3.csv"
UNRESOLVED = ROOT / "inputs" / "validation" / "observation_register_v3_grade_c.csv"
EXCLUSIONS = ROOT / "inputs" / "validation" / "observation_register_v3_grade_d.csv"


def grade(row: pd.Series) -> str:
    old = str(row.get("comparability_grade", "")).upper()
    status = str(row.get("observation_status", ""))
    if status == "NOT_COMPARABLE" and old in {"B", "C"}:
        # The frozen register identifies an answerable source/workbook fact;
        # retain it as a Grade-C coverage item rather than treating the old
        # pre-repair B label as accuracy-eligible.
        return "C"
    if old in {"A", "B"}:
        return old
    if old == "C":
        return "C"
    # Old E is an explicit non-comparable/excluded package, and D has no
    # counterpart or defective source data.  Both are coverage, not accuracy.
    if old in {"D", "E"} or status in {"NOT_COMPARABLE", "EXCLUDED_FROM_METRICS"}:
        return "D"
    return "C"


def invariant(row: pd.Series) -> tuple[str, str]:
    reason = str(row.get("duplication_reason", "") or "").strip()
    duplicate = str(row.get("duplicate_or_correlated_observation", "") or "").lower()
    case = str(row.get("case", ""))
    design = str(row.get("design", ""))
    component = str(row.get("component", ""))
    one_way_design = any(token in design.lower() for token in ("composite", "hollow", "clt"))
    if case == "Warneford" and one_way_design and any(token in component.lower() for token in ("slab", "floor")) and any(x in design for x in ("7.5", "9.0")):
        return ("expected invariant", "control-file fact: ONE_WAY_SLAB_MIN_SPAN=6.6 m while ONE_WAY_BEAM_MIN_SPAN changes by design case")
    if case == "Warneford" and any(x in design for x in ("7.5", "9.0")) and any(token in component.lower() for token in ("slab", "floor")):
        return ("suspicious invariant", "two-way/flat-plate system: invariance requires a separate routing review; it is not deduplicated")
    if "derived by summation" in reason.lower():
        return ("true duplicate", reason)
    if duplicate == "y":
        return ("plausibly invariant", reason or "frozen source register marks correlation")
    return ("not invariant", reason)


def coverage_reason(row: pd.Series) -> str:
    """Keep only source/provenance blockers; never carry residual evidence."""
    reason = str(row.get("exclusion_reason") or row.get("unresolved_uncertainty") or "").strip()
    if "screed thickness/extent not stated" in reason:
        return "reference screed thickness/extent is not stated"
    if "reference C/D ratio" in reason:
        return "reference workbook contains inconsistent level-normalization divisors; repaired authoritative workbook required"
    return reason


def main() -> None:
    source = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    records = []
    for _, row in source.iterrows():
        comparability = grade(row)
        invariant_class, invariant_reason = invariant(row)
        status = str(row.get("observation_status", ""))
        coverage = "in_accuracy_candidate" if comparability in {"A", "B"} and status == "COMPARABLE" else "coverage_only"
        records.append({
            # Existing REFV1 values remain immutable reference identities.
            "observation_id": "REFV1-" + str(row["observation_id"]),
            "legacy_observation_id": row["observation_id"],
            "source": row.get("reference_source"),
            "author": "not recorded in authoritative register",
            "project": row.get("case"),
            "design_case": row.get("design"),
            "structural_system": row.get("system_family"),
            "component": row.get("component"),
            "material": row.get("material"),
            "reference_quantity": row.get("reference_quantity"),
            "reference_unit": row.get("units"),
            "reference_normalization_basis": row.get("normalization_basis") or row.get("basis"),
            "reference_workbook": row.get("workbook"),
            "reference_sheet": row.get("sheet"),
            "reference_cell": row.get("ref_cell"),
            "edca_quantity_boundary": row.get("required_mapping") or row.get("known_inclusions"),
            "edca_output_field": "",
            "transformation_required": "pending_exact_case_and_output_selector",
            "transformation_parameters": json.dumps({"reference_basis": row.get("normalization_basis") or row.get("basis")}, sort_keys=True),
            "transformation_source_provenance": row.get("source_reference_location") or row.get("reference_source_detail"),
            "comparability_grade": comparability,
            "coverage_accuracy_status": coverage,
            "coverage_reason": coverage_reason(row),
            "design_case_cluster_id": str(row.get("case_study_cluster_id")) + "::" + str(row.get("design")),
            "source_cluster_id": row.get("reference_source_cluster_id"),
            "correlation_group_id": row.get("effective_independent_unit_id"),
            "expected_invariant_classification": invariant_class,
            "expected_invariant_reason": invariant_reason,
            # No V3 control/output mapping is guessed by this builder.
            "edca_case_id": "",
            "assembly_selector_json": "",
            "mapping_evidence": "",
            "mapping_status": "Verified" if False else "Requires manual review",
        })
    out = pd.DataFrame(records)
    if out.observation_id.duplicated().any():
        raise ValueError("observation_id collision")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    out[out.comparability_grade.eq("C")].to_csv(UNRESOLVED, index=False)
    out[out.comparability_grade.eq("D")].to_csv(EXCLUSIONS, index=False)
    print(f"Wrote {len(out)} immutable observations: {OUT}")


if __name__ == "__main__":
    main()
