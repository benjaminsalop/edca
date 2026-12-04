"""Independent QA of the corrected, raw_runs-recovered V5.1 workbook."""
from __future__ import annotations

import csv, hashlib, json, math, statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
OUT = ROOT / "outputs/validation_v5_1_workbook"
COMPLETE = OUT / "Calibration_Industry_V5_1_Raw_Complete.xlsx"
BASELINE = OUT / "Calibration_Industry_V5_1_Raw.xlsx"
FROZEN_BASELINE_SHA = "23336c89297bbd9aa87ff7b57439f81bea37af8de7c04d985e6fe38fa814b835"
PRIOR, HIST = "PRIOR_RAW_ANALYTICAL_CARRYFORWARD", "HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD"
NOT_CARRIED = "HISTORICAL_ROW_NOT_CARRIED_ZERO_QUANTITY"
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

    rows = read(OUT / "V5_1_validation_comparisons_corrected.csv")
    audit = read(OUT / "V5_1_HISTORICAL_CARRYFORWARD_AUDIT.csv")
    result = json.loads((OUT / "V5_1_validation_metrics_corrected.json").read_text())
    reconciliation = read(OUT / "V5_1_V5_COMPARISON_RECONCILIATION.csv")
    corrected = json.loads((OUT / "_corrected_population.json").read_text())

    scored = [r for r in rows if r["status"] == "comparable"]
    blanks_before = [r for r in rows if r["frozen_prediction_t"] in ("", None)]

    # 1. every row's case directory was actually opened and searched
    inspection = {i["observation_id"]: i for i in corrected["inspection"]}
    check("every reference row was inspected against its own raw_runs case directory",
          len(inspection) == len(rows) and all(i["files_inspected"] > 0 for i in inspection.values()),
          {"rows": len(rows), "inspected": len(inspection),
           "blank_rows_inspected": sum(1 for r in blanks_before if inspection[r["observation_id"]]["files_inspected"] > 0),
           "blank_rows": len(blanks_before)})

    # 2. every scored prediction re-derived from its own case CSV
    cache: dict[str, dict[str, dict[str, str]]] = {}
    mismatches = []
    for row in scored:
        path = row["output_file"]
        if path not in cache:
            cache[path] = {str(r["assembly_id"]): r for r in read(ROOT / path)}
        assembly = cache[path].get(str(row["assembly_id"]))
        fields = [f for f in row["output_fields"].split("+") if f]
        expected = sum(num(assembly[f]) for f in fields) / 1000.0 if assembly else None
        if expected is None or not math.isclose(expected, float(row["prediction_t"]), rel_tol=1e-12, abs_tol=1e-9):
            mismatches.append({"observation_id": row["observation_id"], "workbook": row["prediction_t"], "recomputed": expected})
    check("every scored prediction re-derived from its source V5.1 CSV", not mismatches,
          {"verified": len(scored), "mismatches": mismatches[:8]})

    # 3. the frozen 364 are untouched
    frozen = [r for r in rows if r["frozen_status"] == "comparable"]
    drifted = [r["observation_id"] for r in frozen
               if r["status"] != "comparable" or not math.isclose(float(r["prediction_t"]), float(r["frozen_prediction_t"]), rel_tol=1e-12)]
    check("all 364 frozen analytical predictions are preserved unchanged",
          len(frozen) == 364 and not drifted, {"frozen": len(frozen), "drifted": drifted})
    check("the frozen baseline workbook is still untouched", hashlib.sha256(BASELINE.read_bytes()).hexdigest() == FROZEN_BASELINE_SHA)

    # 4. recoveries are genuine and deterministic
    recovered = [r for r in scored if r["selection_tier"] == "B"]
    check("every recovery comes from the row's own case directory",
          all(r["case_id"] in r["output_file"] for r in recovered), {"recoveries": len(recovered)})
    check("no recovery displaced or altered a frozen comparison",
          all(r["frozen_status"] != "comparable" for r in recovered))

    # 5. no zeros, no fabricated quantities
    check("no scored prediction is zero or negative", all(float(r["prediction_t"]) > 0 for r in scored))
    check("no unscored row without a prediction was zero-filled",
          all(r["prediction_t"] in ("", None) for r in rows if r["status"] != "comparable" and r["prediction_provenance"].startswith("no V5.1")))
    check("zero-valued prior rows are recorded but never written",
          all(a["carried_prediction_t"] in ("", None) for a in audit if a["prediction_status"] == NOT_CARRIED),
          {"zero_valued_prior_rows": sum(1 for a in audit if a["prediction_status"] == NOT_CARRIED)})

    # 6. carryforwards used only where V5.1 has nothing, and match their source
    ids = {r["observation_id"]: r for r in rows}
    check("no carryforward is used where a V5.1 analytical quantity exists",
          all(ids[a["observation_id"]]["prediction_t"] in ("", None) for a in audit))
    check("every carryforward is excluded from the V5.1 metrics",
          all(a["included_in_v5_1_raw_metrics"] == "NO" for a in audit))
    legacy = {}
    book = load_workbook(ROOT / "inputs/reference_workbooks/Calibration_Industry.xlsx", data_only=True, read_only=True)
    for index, row in enumerate(book["All Materials"].iter_rows(min_row=1, values_only=True), start=1):
        row = (list(row) + [None] * 16)[:16]
        if row[0] and row[2]:
            legacy[f"Calibration_Industry.xlsx·All Materials!A{index}"] = row
    book.close()
    prior_books: dict[str, dict[int, list[Any]]] = {}
    bad = []
    for item in audit:
        published = num(item["quantity_as_published"])
        if item["prediction_version"] == "historical industry_calibration":
            expected = num(legacy[item["historical_row_reference"]][6])
        else:
            path, cell = item["historical_row_reference"].split("·All Materials!A")
            if path not in prior_books:
                b = load_workbook(ROOT / path, data_only=True, read_only=True)
                prior_books[path] = {i: (list(r) + [None] * 25)[:25]
                                     for i, r in enumerate(b["All Materials"].iter_rows(min_row=5, values_only=True), start=5)}
                b.close()
            expected = num(prior_books[path][int(cell)][8])
        if expected is None or published is None or not math.isclose(expected, published, rel_tol=1e-12, abs_tol=1e-9):
            bad.append(item["observation_id"])
    check("every carryforward exactly matches its prior workbook row", not bad, {"verified": len(audit), "bad": bad[:8]})

    # 7. no calibration anywhere
    factors = set()
    for path in sorted((V51 / "raw_runs").glob("*/summary_assemblies_ranked_mass_calibration_detail.csv")):
        factors |= {num(r.get("calibration_factor")) for r in read(path)}
    check("no calibration factor other than unity in the analytical outputs", factors <= {1.0},
          {"distinct_factors": sorted(f for f in factors if f is not None)})
    check("no prediction is read from a calibrated or industry file",
          all("industry" not in r["output_file"] and "calibration_detail" not in r["output_file"] for r in scored))

    # 8. metrics reconcile
    med = lambda group: statistics.median(float(r["ape"]) for r in group)
    cases = sorted({r["case_id"] for r in scored})
    sources = sorted({r["source"] for r in scored})
    recomputed = {
        "observations": len(scored), "cases": len(cases), "sources": len(sources),
        "observation_mdape": med(scored),
        "case_balanced_error": statistics.fmean(med([r for r in scored if r["case_id"] == c]) for c in cases),
        "source_balanced_error": statistics.fmean(med([r for r in scored if r["source"] == s]) for s in sources),
        "signed_bias": statistics.fmean(float(r["signed_error"]) for r in scored),
        "within_10": statistics.fmean(float(r["ape"]) <= 0.10 for r in scored),
        "within_20": statistics.fmean(float(r["ape"]) <= 0.20 for r in scored),
        "within_30": statistics.fmean(float(r["ape"]) <= 0.30 for r in scored),
    }
    published = result["corrected_metrics"]
    drift = {k: (v, published[k]) for k, v in recomputed.items() if not math.isclose(float(v), float(published[k]), rel_tol=1e-12)}
    check("corrected metrics reconcile with an independent recomputation", not drift, drift or recomputed)

    # 9. reconciliation completeness
    check("all 415 previous V5 comparisons are individually reconciled",
          len(reconciliation) == 415 and all(r["reason"] for r in reconciliation),
          {"rows": len(reconciliation)})

    # 10. workbook integrity
    wb = load_workbook(COMPLETE)
    literal = [f"{ws.title}!{c.coordinate}" for ws in wb.worksheets for row in ws.iter_rows() for c in row
               if isinstance(c.value, str) and any(t in c.value for t in ERRORS)]
    check("no spreadsheet formula errors", not literal, literal[:8])
    check("required sheets present",
          {"V5.1 README", "Project Comparison", "Concrete", "Reinforcement", "Structural Steel", "Timber", "PT",
           "All Materials", "Case Results", "Row Results", "V5.1 Typology Masses", "Crosswalk Audit",
           "Coverage and Exclusions", "Metrics", "Historical Carryforwards", "raw_runs Inspection",
           "V5 to V5.1 Reconciliation", "Zeitz & Hafez Historical"}.issubset(wb.sheetnames), {"sheets": wb.sheetnames})
    focus = read(OUT / "V5_1_ZEITZ_HAFEZ_HISTORICAL_AUDIT.csv")
    check("every Zeitz and Hafez historical row is audited with an explicit disposition",
          len(focus) == 25 and all(f["disposition"] and f["provenance"] for f in focus),
          {"rows": len(focus),
           "zeitz_carried": sum(1 for f in focus if f["source"] == "Zeitz" and f["prediction_status"]),
           "hafez_carried": sum(1 for f in focus if f["source"] == "Hafez" and f["prediction_status"]),
           "dispositions": dict(Counter(f["disposition"].split(" — ")[0] for f in focus))})
    check("no Zeitz or Hafez historical row displaced a current V5.1 analytical prediction",
          all(not f["prediction_status"] for f in focus
              if ids.get(f["v5_1_observation_id"], {}).get("prediction_t") not in ("", None)))
    check("the scored population is 415 observations / 106 cases / 15 sources",
          len(scored) == 415 and len({r["case_id"] for r in scored}) == 106 and len({r["source"] for r in scored}) == 15,
          {"observations": len(scored), "cases": len({r["case_id"] for r in scored}),
           "sources": len({r["source"] for r in scored})})
    inspect_sheet = wb["raw_runs Inspection"]
    check("the raw_runs inspection ledger covers every reference row",
          sum(1 for r in inspect_sheet.iter_rows(min_row=5, values_only=True) if r[0]) == len(rows))
    row_sheet = wb["Row Results"]
    check("Row Results holds exactly the corrected scored population",
          sum(1 for r in row_sheet.iter_rows(min_row=5, values_only=True) if r[0]) == len(scored))
    wb.close()

    bundles = [r for r in scored if "+" in r["output_fields"]]
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "blank_rows_reviewed": len(blanks_before),
        "blank_rows_inspected_against_raw_runs": sum(1 for r in blanks_before if inspection[r["observation_id"]]["files_inspected"] > 0),
        "recovered_directly_from_v5_1_single_field": sum(1 for r in recovered if "+" not in r["output_fields"]),
        "recovered_via_deterministic_bundles": sum(1 for r in recovered if "+" in r["output_fields"]),
        "scored_rows_using_deterministic_bundles_total": len(bundles),
        "requiring_prior_raw_analytical": sum(1 for a in audit if a["prediction_status"] == PRIOR),
        "requiring_historical_industry_calibration": sum(1 for a in audit if a["prediction_status"] == HIST),
        "zero_valued_prior_rows_not_carried": sum(1 for a in audit if a["prediction_status"] == NOT_CARRIED),
        "genuinely_unavailable": sum(1 for r in rows if r["prediction_t"] in ("", None)
                                     and r["observation_id"] not in {a["observation_id"] for a in audit
                                                                     if a["prediction_status"] in (PRIOR, HIST)}),
        "previous_scored_population": result["frozen_scored"],
        "corrected_scored_population": result["corrected_scored"],
        "corrected_metrics": published,
        "all_passed": all(c["pass"] for c in checks),
        "failed": [c["check"] for c in checks if not c["pass"]],
        "checks": checks,
    }
    (OUT / "V5_1_HISTORICAL_CARRYFORWARD_QA.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2, default=str))


if __name__ == "__main__":
    main()
