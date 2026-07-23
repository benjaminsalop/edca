#!/usr/bin/env python3
"""Emit a read-only integrated validation-control inventory.

This deliberately reads cached manifests/results; it never runs EDCA.  It is
the baseline handoff artifact for comparing systemic selection changes before
an authoritative pipeline run refreshes those cached outputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent.parent
CONTROLS = ROOT / "setup/control_files"
RULES = ROOT / "scripts/observation_mapping/design_option_rules.csv"
RESULTS = ROOT / "outputs/resync_20260721/validation_final_results.csv"

SOURCE_BY_CASE = {
    "UCSB": "UCSB_Comparison_populated.xlsx",
    "Warneford": "Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx",
    "MKA": "MKA_Davies_2017_Case_Study.pdf; Structural_BoM_Validation_Comparison_Format_Final.xlsx",
    "Hawkins": "Structural_BoM_Validation_Comparison_Format_Final.xlsx",
    "Kumar": "Structural_BoM_Validation_Comparison_Format_Final.xlsx",
    "Zeitz": "Structural_BoM_Validation_Comparison_Format_Final.xlsx",
}


def _occupancy(raw: dict) -> str:
    program = raw.get("PROGRAM") or []
    values = [str(x.get("occupancy")) for x in program if isinstance(x, dict) and x.get("occupancy")]
    default = raw.get("PROGRAM_DEFAULT")
    return ", ".join(values) + (f"; default={default}" if default else "")


def _control_case(name: str) -> str:
    low = name.lower()
    for case in ("warneford", "ucsb", "hawkins", "kumar", "mka", "zeitz"):
        if case in low:
            return {"mka": "MKA", "ucsb": "UCSB"}.get(case, case.title())
    return "Unmapped"


def _status_by_case() -> dict[str, str]:
    if not RESULTS.exists():
        return {}
    d = pd.read_csv(RESULTS)
    case_col = next((c for c in ("case_study", "dataset", "case") if c in d), None)
    if case_col is None:
        return {}
    out = {}
    for case, group in d.groupby(case_col):
        comparable = group[group.get("comparable", True).fillna(False)] if "comparable" in group else group
        in_band = int(comparable.get("in_band", pd.Series(False, index=comparable.index)).fillna(False).sum())
        out[str(case)] = f"cached: {in_band}/{len(comparable)} comparable observations in band"
    return out


def _rules_for_control(rules: pd.DataFrame, case: str, control_name: str) -> pd.DataFrame:
    """Return only options actually represented by a variant control file."""
    matched = rules[rules["case_study"].eq(case)]
    low = control_name.lower().replace("control_file_", "").replace(".yaml", "")
    tokens = {
        "hawkins_concrete": "Hawkins Concrete option",
        "hawkins_steel": "Hawkins Steel option",
        "hawkins_timber": "Hawkins Timber option",
        "mka_a": "MKA/CISC Design A",
        "mka_b": "MKA/CISC Design B",
        "mka_c": "MKA/CISC Design C",
        "mka_d": "MKA/CISC Design D",
        "zeitz_cellular_steel": "Zeitz Cellular steel",
        "zeitz_mass_timber": "Zeitz Mass timber",
        "zeitz_precast": "Zeitz Precast concrete",
        "zeitz_pt": "Zeitz Post-tensioned concrete",
    }
    for prefix, option in tokens.items():
        if low == prefix:
            return matched[matched["design_option"].astype(str).str.startswith(option)]
    return matched


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/codex_handoff/integrated_control_inventory.csv")
    args = parser.parse_args()

    rules = pd.read_csv(RULES).fillna("")
    statuses = _status_by_case()
    rows: list[dict[str, str]] = []
    for path in sorted(CONTROLS.glob("control_file*.yaml")):
        if path.name in {"control_file.yaml", "control_file_span_sweep.yaml"}:
            continue
        raw = yaml.safe_load(path.read_text()) or {}
        case = _control_case(path.name)
        matched = _rules_for_control(rules, case, path.name)
        if matched.empty:
            matched = pd.DataFrame([{"design_option": "(no semantic rule)", "structural_class_pattern": "",
                                     "rationale": "No mapped validation option", "resolution_type": "unmapped"}])
        for _, rule in matched.iterrows():
            rows.append({
                "control": path.name,
                "case_study": case,
                "project": str(raw.get("PROJECT_NAME", "")),
                "source_reference": SOURCE_BY_CASE.get(case, "unknown"),
                "occupancy_load_preset": _occupancy(raw),
                "expected_assembly": str(rule.get("structural_class_pattern", "")),
                "reference_component_boundary": "See source workbook/component rows; do not infer missing boundaries",
                "cached_validation_status": statuses.get(case, "no cached result"),
                "known_unresolved_issue": str(rule.get("rationale", "")),
                "mapping_status": str(rule.get("resolution_type", "")),
            })
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
