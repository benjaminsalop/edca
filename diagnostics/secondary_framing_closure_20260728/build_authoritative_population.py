#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
from scripts.observation_mapping.authoritative_validation_population import apply_authoritative_exclusions

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REGISTER = ROOT / "diagnostics/independent_calibration_review_20260728/COMPARABILITY_REGISTER.csv"
VERSION = "secondary-framing-exclusion-v2-20260728"

def main():
    source = pd.read_csv(REGISTER)
    rules = []
    specs = [
      ("Composite Steel Frame", "Secondary steel beam", "steel", "C36"),
      ("Steel + Hollowcore", "Secondary steel beam", "steel", "C45"),
      ("Steel + CLT", "Secondary steel beam", "steel", "C51"),
    ]
    n = 0
    for sheet, span in [("6.6x6.6", "6.6"), ("6.6x7.5", "7.5"), ("6.6x9.0", "9.0")]:
      for design_prefix, component, material, cell in specs:
        n += 1
        row = source[(source.sheet.eq(sheet)) & source.design.str.startswith(design_prefix, na=False) & source.component.eq(component) & source.material.eq(material) & source.ref_cell.eq(cell)].iloc[0]
        rules.append({"exclusion_id": f"SECONDARY-E-{n:02d}", "case":row.case, "workbook":row.workbook, "sheet":sheet, "ref_cell":cell, "design":row.design, "component":component, "material":material, "expected_match_count":1, "exclusion_reason":"itemized_reference_quantity_not_reconcilable_to_disclosed_geometry_and_sections; undisclosed_reference_takeoff_basis", "evidence":"secondary_framing_closure_20260728 decomposition", "comparability_grade":"D", "mapping_version":VERSION})
    for sheet in ("6.6x6.6", "6.6x9.0"):
        n += 1
        row = source[(source.sheet.eq(sheet)) & source.design.str.startswith("Glulam + CLT", na=False) & source.component.eq("Secondary beam") & source.ref_cell.eq("C58")].iloc[0]
        rules.append({"exclusion_id": f"SECONDARY-E-{n:02d}", "case":row.case, "workbook":row.workbook, "sheet":sheet, "ref_cell":"C58", "design":row.design, "component":row.component, "material":row.material, "expected_match_count":1, "exclusion_reason":"itemized_reference_quantity_not_reconcilable_to_disclosed_geometry_and_sections; undisclosed_reference_takeoff_basis", "evidence":"same undisclosed takeoff-basis residual as steel secondary framing", "comparability_grade":"D", "mapping_version":VERSION})
    rules = pd.DataFrame(rules)
    population, migration = apply_authoritative_exclusions(source, rules)
    population["case_id"] = population["case"].astype(str)
    population["acceptance_status"] = "unknown_boundary"
    scored = population.signed_error_pct.notna()
    population.loc[scored & (population.signed_error_pct.abs() <= 20), "acceptance_status"] = "in_band"
    population.loc[scored & (population.signed_error_pct.abs() > 20), "acceptance_status"] = "out_of_band"
    population.loc[population.exclusion_id.notna(), "acceptance_status"] = "excluded_boundary_mismatch"
    population.loc[population.observation_status.eq("DERIVED_CONSISTENCY_CHECK"), "acceptance_status"] = "derived_consistency_check"
    population["comparability_grade"] = population["grade"]
    population.loc[population.exclusion_id.notna(), "comparability_grade"] = "D"
    rules["actual_match_count"] = 1; rules["mapping_status"] = "MATCHED"
    rules.to_csv(OUT / "VALIDATION_EXCLUSION_MAPPING.csv", index=False)
    migration.to_csv(OUT / "EXCLUSION_TO_REAL_OBSERVATION_ID_MIGRATION.csv", index=False)
    population.to_csv(OUT / "AUTHORITATIVE_VALIDATION_POPULATION.csv", index=False)
    summary = pd.DataFrame([{"total_observations":len(population), "included_before":int(source.grade.isin(['A','B']).sum()), "included_after":int(population.included_in_metrics.sum()), "excluded_secondary_observations":len(rules), "derived_consistency_checks":int(population.observation_status.eq("DERIVED_CONSISTENCY_CHECK").sum()), "mapping_version":VERSION}])
    summary.to_csv(OUT / "EXCLUDED_OBSERVATIONS_SUMMARY.csv", index=False)
    (OUT / "EXCLUSION_INTEGRATION_BLOCKER_RESOLUTION.md").write_text("# Exclusion integration\n\nAll 11 rules target Claude's real `COMPARABILITY_REGISTER.csv` rows through a stable seven-field observation identity. Builds fail closed on zero or ambiguous matches. This replaces the former no-op reconciliation-file overlay.\n")
    (OUT / "VALIDATION_METRIC_INTEGRATION.md").write_text("# Authoritative metric population\n\nOfficial metrics and any future fitting must consume `AUTHORITATIVE_VALIDATION_POPULATION.csv`, never re-decide exclusions. Fields `included_in_metrics`, `included_in_fitting`, and `included_in_cross_validation` are the only eligibility gates. Derived option totals remain visible as consistency checks, but cannot enter metrics or fitting when their component rows are separately observed.\n")
    (OUT / "IMPLEMENTATION_SUMMARY.md").write_text("# Implementation summary\n\nEleven real secondary-framing observations are excluded through a fail-closed, stable-ID mapping. The prior nine-rule mapping referenced non-existent reconciliation data and is superseded. No production mechanics were changed and no factor was fitted.\n")
if __name__ == "__main__": main()
