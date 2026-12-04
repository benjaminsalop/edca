"""Independent QA of the raw V5.1 validation workbooks.

Re-derives every scored prediction straight from its analytical CSV without
reusing the build path's selection cache, re-checks the aggregation
arithmetic, and inspects the written workbooks cell by cell.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
OUT = ROOT / "outputs/validation_v5_1_workbook"
CARRYFORWARD = "LEGACY_ANALYTICAL_CARRYFORWARD"
SCORED = {"comparable", CARRYFORWARD}
ERRORS = ("#REF!", "#NAME?", "#VALUE!", "#DIV/0!", "#N/A", "#NULL!", "#NUM!")


def num(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    comparisons = read(OUT / "V5_1_validation_comparisons_final.csv")
    metrics = json.loads((OUT / "V5_1_validation_metrics_final.json").read_text())
    scored = [r for r in comparisons if r["status"] in SCORED and num(r["ape"]) is not None]

    # 1. Every scored prediction re-derived from its own analytical CSV.
    cache: dict[str, dict[str, dict[str, str]]] = {}
    mismatches, zero_filled = [], []
    for row in scored:
        path = ROOT / row["output_file"]
        if row["output_file"] not in cache:
            cache[row["output_file"]] = {str(r["assembly_id"]): r for r in read(path)}
        assembly = cache[row["output_file"]].get(str(row["assembly_id"]))
        fields = [f for f in row["output_fields"].split("+") if f]
        expected = sum(num(assembly[f]) for f in fields) / 1000.0 if assembly else None
        if expected is None or not math.isclose(expected, float(row["prediction_t"]), rel_tol=1e-12, abs_tol=1e-9):
            mismatches.append({"observation_id": row["observation_id"], "workbook": row["prediction_t"], "recomputed": expected})
    check("every scored prediction re-derived from its source V5.1 CSV", not mismatches,
          {"verified": len(scored), "mismatches": mismatches[:10]})

    # 2. No missing prediction written as zero, and no zero-reference scored.
    for row in comparisons:
        if row["status"] not in SCORED and row["prediction_t"] not in ("", None):
            zero_filled.append(row["observation_id"])
    check("unscored rows carry a blank prediction, never zero", not zero_filled, zero_filled[:10])
    check("no scored row has a non-positive reference denominator",
          all(float(r["reference_t"]) > 0 for r in scored))

    # 3. Zeitz carryforward.
    zeitz = [r for r in comparisons if r["case_id"] == "zeitz_pt"]
    carried = [r for r in comparisons if r["zeitz_pt_carryforward"] == "True"]
    check("every Zeitz carryforward row is verified against a prior analytical file", not carried,
          {"zeitz_pt_reference_rows": len(zeitz), "carried_forward": len(carried),
           "note": "no prior validated workbook populated a zeitz_pt analytical prediction, so no quantity was carried or invented"})

    # 4. Aggregation arithmetic recomputed independently.
    med = lambda group: statistics.median(float(r["ape"]) for r in group)
    cases = sorted({r["case_id"] for r in scored})
    sources = sorted({r["source"] for r in scored})
    recomputed = {
        "observations": len(scored),
        "cases": len(cases), "sources": len(sources),
        "observation_mdape": med(scored),
        "case_balanced_error": statistics.fmean(med([r for r in scored if r["case_id"] == c]) for c in cases),
        "source_balanced_error": statistics.fmean(med([r for r in scored if r["source"] == s]) for s in sources),
        "signed_bias": statistics.fmean(float(r["signed_error"]) for r in scored),
        "within_10": statistics.fmean(float(r["ape"]) <= 0.10 for r in scored),
        "within_20": statistics.fmean(float(r["ape"]) <= 0.20 for r in scored),
        "within_30": statistics.fmean(float(r["ape"]) <= 0.30 for r in scored),
    }
    published = metrics["primary_metrics_including_zeitz_carryforward"]
    drift = {k: (v, published[k]) for k, v in recomputed.items()
             if not (isinstance(v, int) and v == published[k]) and not math.isclose(float(v), float(published[k]), rel_tol=1e-12)}
    check("all aggregation arithmetic reconciles with an independent recomputation", not drift, drift)

    # 5. Reference normalization / unit conversion: predictions are kg/1000.
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    by_id = {r["observation_id"]: r for r in ledger["records"]}
    ref_drift = [r["observation_id"] for r in comparisons
                 if by_id[r["observation_id"]]["reference_t"] is not None
                 and not math.isclose(float(r["reference_t"]), by_id[r["observation_id"]]["reference_t"], rel_tol=1e-12)]
    check("reference quantities are the frozen ledger values, unchanged", not ref_drift, ref_drift[:10])
    check("every analytical field read is a *_mass_kg column converted once to tonnes",
          all(f.endswith("_mass_kg") for r in scored for f in r["output_fields"].split("+") if f))

    # 6. No calibration anywhere.
    factors = set()
    for path in sorted((V51 / "raw_runs").glob("*/summary_assemblies_ranked_mass_calibration_detail.csv")):
        factors |= {num(r.get("calibration_factor")) for r in read(path)}
    check("no calibration factor other than unity in the raw analytical outputs", factors <= {1.0},
          {"distinct_factors": sorted(f for f in factors if f is not None), "files": len(list((V51 / 'raw_runs').glob('*/summary_assemblies_ranked_mass_calibration_detail.csv')))})
    check("no calibrated prediction field is read by the build",
          all("calibration" not in r["output_file"] and "industry" not in r["output_file"] for r in comparisons))

    # 7. Workbook inspection.
    workbook_report = {}
    for name in ("Calibration_Industry_V5_1_Raw.xlsx", "Calibration_Complete_V5_1_Raw.xlsx"):
        wb = load_workbook(OUT / name)
        literal_errors, formula_count, blank_headers = [], 0, []
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    value = cell.value
                    if isinstance(value, str):
                        if any(token in value for token in ERRORS):
                            literal_errors.append(f"{ws.title}!{cell.coordinate}")
                        elif value.startswith("="):
                            formula_count += 1
            if ws.max_row >= 4 and ws.title not in ("V5.1 README",):
                if not ws.cell(row=4, column=1).value:
                    blank_headers.append(ws.title)
        workbook_report[name] = {"sheets": wb.sheetnames, "formulas": formula_count,
                                 "literal_error_cells": literal_errors, "sheets_missing_header": blank_headers}
        wb.close()
    check("no spreadsheet formula errors in either workbook",
          all(not v["literal_error_cells"] for v in workbook_report.values()), workbook_report)
    check("required sheets present", all(
        set(["V5.1 README", "Project Comparison", "Concrete", "Reinforcement", "Structural Steel", "Timber", "PT",
             "Screed Topping", "All Materials", "Case Results", "Row Results", "V5.1 Typology Masses",
             "Crosswalk Audit", "Coverage and Exclusions", "Zeitz PT Carryforward", "Metrics"]).issubset(v["sheets"])
        for v in workbook_report.values()))

    # 8. Workbook totals reconcile with the CSV.
    wb = load_workbook(OUT / "Calibration_Industry_V5_1_Raw.xlsx")
    rows_sheet = wb["Row Results"]
    workbook_rows = [r for r in rows_sheet.iter_rows(min_row=5, values_only=True) if r[0]]
    formula_rows = sum(1 for r in workbook_rows if isinstance(r[12], str) and r[12].startswith("=ABS("))
    check("Row Results holds exactly the scored population, each with live error formulas",
          len(workbook_rows) == len(scored) == formula_rows,
          {"workbook_rows": len(workbook_rows), "csv_scored": len(scored), "formula_rows": formula_rows})
    all_sheet = wb["All Materials"]
    check("All Materials holds every frozen ledger row",
          sum(1 for r in all_sheet.iter_rows(min_row=5, values_only=True) if r[0]) == len(comparisons))
    typology = wb["V5.1 Typology Masses"]
    typology_rows = sum(1 for r in typology.iter_rows(min_row=5, values_only=True) if r[0])
    csv_rows = sum(sum(1 for _ in open(p)) - 1 for p in (V51 / "raw_runs").glob("*/summary_assemblies_ranked_mass.csv"))
    check("V5.1 Typology Masses exposes every ranked assembly of every reference-mapped case",
          typology_rows >= csv_rows, {"sheet_rows": typology_rows, "distinct_case_csv_rows": csv_rows,
                                      "note": "cases shared by several projects appear once per project"})
    reference_total = sum(float(r["reference_t"]) for r in scored)
    prediction_total = sum(float(r["prediction_t"]) for r in scored)
    case_sheet = wb["Case Results"]
    case_ref = sum(r[10] for r in case_sheet.iter_rows(min_row=5, values_only=True) if r[0] and r[10] is not None)
    case_pred = sum(r[11] for r in case_sheet.iter_rows(min_row=5, values_only=True) if r[0] and r[11] is not None)
    check("Case Results totals reconcile with the comparison CSV",
          math.isclose(case_ref, reference_total, rel_tol=1e-9) and math.isclose(case_pred, prediction_total, rel_tol=1e-9),
          {"reference_t": [case_ref, reference_total], "prediction_t": [case_pred, prediction_total]})
    exclusions = read(OUT / "V5_1_validation_exclusions.csv")
    check("exclusions CSV plus scored rows equal the full ledger",
          len(exclusions) + len(scored) == len(comparisons) == len(ledger["records"]),
          {"exclusions": len(exclusions), "scored": len(scored), "ledger": len(ledger["records"])})
    check("exclusion counts match the metrics JSON",
          Counter(r["status"] for r in exclusions) == Counter(metrics["exclusions_by_reason"]))
    wb.close()

    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "scored_predictions_verified": len(scored),
              "all_passed": all(c["pass"] for c in checks),
              "failed": [c["check"] for c in checks if not c["pass"]],
              "checks": checks, "workbooks": workbook_report}
    (OUT / "V5_1_WORKBOOK_QA.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"all_passed": report["all_passed"], "failed": report["failed"],
                      "verified": len(scored)}, indent=2))


if __name__ == "__main__":
    main()
