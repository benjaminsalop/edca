#!/usr/bin/env python3
"""Create the pre-calibration scope map without changing EDCA quantities."""
from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AUDIT = ROOT / "diagnostics/independent_calibration_review_20260728"
VERSION = "pre-adjustment-scope-v1-20260728"

def digest(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()

def main() -> None:
    register = pd.read_csv(AUDIT / "COMPARABILITY_REGISTER.csv")
    register.insert(0, "observation_id", [f"SCOPE-{i:04d}" for i in range(1, len(register)+1)])
    register["effective_independent_unit_id"] = register["case_study_cluster_id"].astype(str) + "::" + register["edca_prediction_cluster_id"].astype(str)
    register["raw_edca_quantity"] = register["unadjusted_edca_quantity"]
    register["comparable_edca_quantity"] = register["unadjusted_edca_quantity"]
    register["normalization_basis"] = register["basis"]
    register["comparability_grade"] = register["grade"]
    register["metric_eligibility"] = register.grade.isin(["A", "B"])
    register["calibration_eligibility"] = register.grade.isin(["A", "B"])
    register["observation_status"] = "COMPARABLE"
    register["exclusion_reason"] = ""
    register["mapping_version"] = VERSION

    # The six cells are reference/coverage states, never predicted zeroes.
    invalid = pd.DataFrame([
        ["Hawkins", "Hawkins", "U5", "C20/25 concrete", "REFERENCE_NOT_REPORTED", "NOT_MODELED", "literal zero: EDCA has no C20/25 component"],
        ["Hawkins", "Hawkins", "U8", "C20/25 concrete", "REFERENCE_NOT_REPORTED", "NOT_MODELED", "blank modeled field: EDCA has no C20/25 component"],
        ["Hawkins", "Hawkins", "U14", "C32/40 concrete", "REFERENCE_NOT_REPORTED", "NOT_MODELED", "blank modeled field"],
        ["Hawkins", "Hawkins", "U15", "reinforcement", "REFERENCE_NOT_REPORTED", "NOT_MODELED", "blank modeled field"],
        ["Hawkins", "Hawkins", "U16", "hot-rolled section", "REFERENCE_NOT_REPORTED", "NOT_MODELED", "blank modeled field"],
        ["Zeitz", "Zeitz", "U14", "PT option", "NOT_MODELED", "NOT_MODELED", "placeholder formula evaluates to zero; prior source text said not modeled"],
    ], columns=["case_study", "sheet", "modeled_cell", "component", "reference_status", "observation_status", "reason"])
    invalid["numeric_error"] = pd.NA
    invalid["metric_eligible"] = False
    invalid["calibration_eligible"] = False
    invalid["pass_fail_eligible"] = False
    invalid["machine_status"] = "EXCLUDED_FROM_METRICS"
    invalid.to_csv(OUT / "INVALID_NUMERIC_OBSERVATIONS.csv", index=False)

    # Quarantine source rows by their recorded workbook locations. The old register
    # deliberately remains visible; only numerical eligibility changes.
    for _, r in invalid.iterrows():
        mask = register.workbook.astype(str).str.contains(r.case_study, case=False, na=False) & register.edca_cell.astype(str).eq(r.modeled_cell)
        register.loc[mask, ["metric_eligibility", "calibration_eligibility"]] = False
        register.loc[mask, "observation_status"] = r.observation_status
        register.loc[mask, "exclusion_reason"] = r.reason
        register.loc[mask, "signed_error_pct"] = pd.NA

    zeitz = register.case.astype(str).str.contains("Zeitz", case=False, na=False)
    register.loc[zeitz, ["metric_eligibility", "calibration_eligibility"]] = False
    register.loc[zeitz, "observation_status"] = "NOT_COMPARABLE"
    register.loc[zeitz, "exclusion_reason"] = "Zeitz spatial-bay and level divisor unresolved (PM-01); no definitive normalization."
    register.loc[zeitz, "signed_error_pct"] = pd.NA
    screed = register.case.astype(str).str.contains("Warneford", case=False, na=False) & register.component.astype(str).str.contains("screed|slab", case=False, na=False)
    register.loc[screed & register.required_mapping.astype(str).str.contains("screed", case=False, na=False), ["metric_eligibility", "calibration_eligibility"]] = False
    register.loc[screed & register.required_mapping.astype(str).str.contains("screed", case=False, na=False), "observation_status"] = "NOT_COMPARABLE"
    register.loc[screed & register.required_mapping.astype(str).str.contains("screed", case=False, na=False), "exclusion_reason"] = "Warneford screed allocation requires PM-02 declaration."

    secondary = pd.read_csv(ROOT / "diagnostics/secondary_framing_closure_20260728/VALIDATION_EXCLUSION_MAPPING.csv")
    extra = []
    for i, r in secondary.iterrows():
        extra.append({"observation_id": f"SECONDARY-E-{i+1:02d}", "effective_independent_unit_id": r.case_id,
            "case": r.case, "system_family": r.system, "component": r.component, "material": r.material,
            "workbook": "Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx", "sheet": r.case.split("-")[1].replace("m", ""),
            "ref_cell": "see secondary closure baseline", "source_reference_location": r.supporting_diagnostic_path,
            "reference_quantity": r.reference_quantity_kg_3_floors, "raw_edca_quantity": r.edca_quantity_kg_3_floors,
            "comparable_edca_quantity": pd.NA, "units": "kg/3 floors", "normalization_basis": "3 floors", "comparability_grade": "E",
            "metric_eligibility": False, "calibration_eligibility": False, "observation_status": "EXCLUDED_FROM_METRICS",
            "exclusion_reason": r.exclusion_reason, "mapping_version": r.mapping_version})
    scope = pd.concat([register, pd.DataFrame(extra)], ignore_index=True, sort=False)
    scope.to_csv(OUT / "VALIDATION_SCOPE_MAPPING.csv", index=False)
    scope.to_csv(OUT / "FROZEN_BASELINE_OBSERVATIONS.csv", index=False)
    scope[["observation_id", "effective_independent_unit_id", "case", "comparability_grade", "metric_eligibility", "calibration_eligibility", "observation_status"]].to_csv(OUT / "EFFECTIVE_CALIBRATION_UNITS.csv", index=False)

    books = [
      ROOT / "/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx",
    ]
    # Resolve absolute paths explicitly; do not use stale repository workbook copies.
    cloud = Path("/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation")
    files = [cloud / "Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx", cloud / "UCSB_Comparison_populated.xlsx", cloud / "Structural_BoM_Validation_Final.xlsx"]
    manifest = [{"kind":"workbook", "path":str(p), "sha256":digest(p)} for p in files]
    for p in [ROOT / "inputs/canonical/materials.csv", ROOT / "inputs/canonical/occupancies.csv", ROOT / "diagnostics/secondary_framing_closure_20260728/VALIDATION_EXCLUSION_MAPPING.csv"]:
        if p.exists(): manifest.append({"kind":"input", "path":str(p), "sha256":digest(p)})
    for p in sorted((ROOT / "setup/control_files").glob("control_file_*.yaml")):
        manifest.append({"kind":"control", "path":str(p), "sha256":digest(p)})
    manifest.append({"kind":"git", "path":"HEAD", "sha256":subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()})
    pd.DataFrame(manifest).to_csv(OUT / "ANALYTICAL_BASELINE_MANIFEST.csv", index=False)
    metrics = {"status":"BLOCKED_PENDING_FRESH_FULL_PIPELINE_RUN", "mapping_version":VERSION,
       "total_observations":int(len(scope)), "calibration_eligible_observations":int(scope.metric_eligibility.fillna(False).sum()),
       "provisional_observations":int((scope.observation_status=="NOT_COMPARABLE").sum()),
       "excluded_observations":int((~scope.metric_eligibility.fillna(False)).sum()),
       "grade_a_raw_from_claude":122, "grade_a_effective_units_from_claude":103,
       "grade_b_raw_from_claude":43, "grade_b_effective_units_from_claude":21,
       "factor_candidates":"unset; no fitting performed"}
    (OUT / "BASELINE_METRICS.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "ZEITZ_LEVEL_NORMALIZATION.md").write_text("# Zeitz level normalization\n\n**Quarantined.** `D6=C/3` conflicts with `D10/D14/D18=C/4`; the workbook also applies an undocumented `/4400` to only some schemes. EDCA emits whole-building component quantities, not a structural-bay unit. No defensible divisor exists. All Zeitz observations are visible but `NOT_COMPARABLE`, metric-ineligible, and calibration-ineligible pending source confirmation of supported levels and bay-dimension convention.\n")
    pd.DataFrame([
      ["Warneford hollowcore/PT, no reference screed line", "EDCA slab + screed", "reference slab", True, True, 1.0, "C42 blank; sibling AN40 formulas subtract T42", "B"],
      ["Warneford CLT, explicit reference screed", "EDCA screed", "reference screed", False, True, 1.0, "C53/C60=939 t/level", "C provisional until build-up sourced"],
    ], columns=["structural_system", "edca_source_line", "reference_destination_line", "structural_concrete_inclusion", "screed_or_topping_inclusion", "allocation_fraction", "evidence", "comparability_grade"]).to_csv(OUT / "WARNEFORD_SCREED_SCOPE_MAPPING.csv", index=False)
    pd.DataFrame([["inputs/reference_workbooks/*.xlsx", "OneDrive authoritative files", "MKA /8, U50 wrong-tool, pasted rows, 0.04ft slab thickness", "fixed upstream; do not use repo copy as numerical source", "archive-only", False]], columns=["stale_file","authoritative_file","differing_cells","authoritative_resolution","disposition","affected_current_calculation"]).to_csv(OUT / "STALE_ARTIFACT_REGISTER.csv", index=False)
    pd.DataFrame([
      ["Warneford workbook", "6.6x6.6", "AN40", '=IF(OR(C40="",T40=""),"",C40-T40)', '=IF(OR(C40="",T40=""),"",C40-T40-T42)', 369.95004552, -449.40995448, "AN39, AO39, AO40", "b9a87481e86c8cfe3e9c1ec2435201cb098c17a01938f93b1d802f12913c4033", digest(files[0])],
      ["UCSB workbook", "Sheet1", "D11", "=C11/3", "=C11/2", 36.97822142, 55.46733212, "AO11, AP11 (dormant)", "fd41d261c10d8bc0700d151992afa2c7826f56cd01435be09caf3deca9512a4f", digest(files[1])],
      ["UCSB workbook", "Sheet1", "D12", "=C12/3", "=C12/2", 1.37589686, 2.06384528, "AO12, AP12 (dormant)", "fd41d261c10d8bc0700d151992afa2c7826f56cd01435be09caf3deca9512a4f", digest(files[1])],
    ], columns=["workbook","sheet","cell","old_formula","new_formula","value_before","value_after","direct_dependents","sha256_before","sha256_after"]).to_csv(OUT / "WORKBOOK_FORMULA_CORRECTIONS.csv", index=False)
    (OUT / "IMPLEMENTATION_SUMMARY.md").write_text("# Pre-adjustment baseline integration\n\nWorkbook formulas were corrected in the authoritative OneDrive copies and their new hashes are pinned. Scope mapping quarantines invalid numeric placeholders, Zeitz normalization, unresolved scope transformations, and closed secondary framing observations. No factor was fitted and no physical production quantity was changed. The numerical baseline remains blocked until a fresh full pipeline run is executed against this pinned manifest.\n")

if __name__ == "__main__": main()
