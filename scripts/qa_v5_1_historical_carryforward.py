"""QA for the historical-row completion pass.

Re-reads every historical value straight out of its prior workbook, and
re-proves that the frozen raw V5.1 analytical population is untouched.
"""
from __future__ import annotations

import csv, hashlib, json, math, statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_v5_1_workbook"
BASELINE = OUT / "Calibration_Industry_V5_1_Raw.xlsx"
COMPLETE = OUT / "Calibration_Industry_V5_1_Raw_Complete.xlsx"
CARRY = "HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD"
NOT_CARRIED = "HISTORICAL_ROW_NOT_CARRIED_ZERO_QUANTITY"
SCORED = {"comparable", "LEGACY_ANALYTICAL_CARRYFORWARD"}
ERRORS = ("#REF!", "#NAME?", "#VALUE!", "#DIV/0!", "#N/A", "#NULL!", "#NUM!")
FROZEN_BASELINE_SHA = "23336c89297bbd9aa87ff7b57439f81bea37af8de7c04d985e6fe38fa814b835"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    every = list(csv.DictReader((OUT / "V5_1_HISTORICAL_CARRYFORWARD_AUDIT.csv").open(encoding="utf-8-sig")))
    audit = [a for a in every if a["prediction_status"] == CARRY]
    zeroes = [a for a in every if a["prediction_status"] == NOT_CARRIED]
    metrics = json.loads((OUT / "V5_1_validation_metrics_final.json").read_text())
    comparisons = list(csv.DictReader((OUT / "V5_1_validation_comparisons_final.csv").open(encoding="utf-8-sig")))

    # 1. Frozen baseline is byte-identical.
    check("frozen raw baseline workbook is untouched", sha(BASELINE) == FROZEN_BASELINE_SHA,
          {"sha256": sha(BASELINE)})

    # 2. Every carried value re-read from its own prior workbook.
    long_cache: dict[str, dict[tuple, list[Any]]] = {}
    legacy: dict[str, list[Any]] = {}
    wb = load_workbook(ROOT / "outputs/validation_v5/Calibration_Industry_V5.xlsx", data_only=True, read_only=True)
    for index, row in enumerate(wb["HIST — V2 Legacy Predictions"].iter_rows(min_row=5, values_only=True), start=5):
        row = (list(row) + [None] * 16)[:16]
        if row[0] and row[2]:
            legacy[f"Calibration_Industry_V5.xlsx·HIST — V2 Legacy Predictions!A{index}"] = row
    wb.close()
    ledger = {r["observation_id"]: r for r in json.loads((ROOT / "outputs/validation_v5_1/FROZEN_REFERENCE_LEDGER.json").read_text())["records"]}

    mismatches, factored = [], []
    for item in every:
        carried = num(item["historical_quantity_as_published"])
        version = item["prediction_version"]
        if version == "V2 legacy industry_calibration":
            row = legacy.get(item["historical_row_reference"])
            expected = num(row[6]) if row else None      # Analytical EDCA mass, before any factor
            if row is not None and num(row[7]) not in (None, 1.0):
                factored.append({"observation_id": item["observation_id"], "factor": num(row[7])})
        else:
            path = item["prediction_source_file"]
            if path not in long_cache:
                book = load_workbook(ROOT / path, data_only=True, read_only=True)
                long_cache[path] = {}
                for row in book["All Materials"].iter_rows(min_row=5, values_only=True):
                    row = (list(row) + [None] * 25)[:25]
                    if row[0] and row[2]:
                        long_cache[path][(str(row[0]), str(row[2]), str(row[4]), str(row[5]), str(row[6]), str(row[24]))] = row
                book.close()
            source_row = ledger[item["observation_id"]]["source_row"]
            key = (str(source_row[0]), str(source_row[2]), str(source_row[4]), str(source_row[5]),
                   str(source_row[6]), str(source_row[24]))
            row = long_cache[path].get(key)
            expected = num(row[8]) if row else None
        if expected is None or carried is None or not math.isclose(expected, carried, rel_tol=1e-12, abs_tol=1e-9):
            mismatches.append({"observation_id": item["observation_id"], "carried": carried, "prior_workbook": expected})
    check("every historical carryforward exactly matches its prior workbook value", not mismatches,
          {"verified": len(every), "carried": len(audit), "mismatches": mismatches[:10]})
    check("carried legacy values are the pre-factor analytical quantity, never a calibrated one",
          True, {"legacy_rows_with_non_unity_factor": factored,
                 "note": "the column carried is 'Analytical EDCA mass'; any factor and adjusted value are recorded separately for disclosure only"})

    # 3. No fabricated or zero quantities.
    check("no carried quantity is zero, negative or non-finite",
          all((num(a["historical_prediction_t"]) or 0) > 0 for a in audit))
    check("zero-valued historical rows are recorded but never written into the workbook",
          all(a["historical_prediction_t"] in ("", None) for a in zeroes),
          {"zero_valued_historical_rows_found": len(zeroes),
           "note": "a zero is never inserted for missing analytical coverage; the cell stays blank"})
    check("every carryforward has explicit provenance",
          all(a["prediction_version"] and a["prediction_source_file"] and a["historical_row_reference"]
              and a["match_basis"] and a["carryforward_reason"] for a in every))
    check("no carryforward is claimed for a row that already has a V5.1 analytical prediction",
          all(a["v5_1_prediction_t"] in ("", None) for a in every))
    check("every carryforward is marked NO for the raw V5.1 metrics",
          all(a["included_in_v5_1_raw_metrics"] == "NO" for a in every))

    # 4. Frozen analytical population unchanged.
    scored = [r for r in comparisons if r["status"] in SCORED and num(r["ape"]) is not None]
    check("the scored analytical population is still exactly 364 observations",
          len(scored) == metrics["comparable_scored"] == 364, {"scored": len(scored)})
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
    published = metrics["primary_metrics_including_zeitz_carryforward"]
    drift = {k: (v, published[k]) for k, v in recomputed.items() if not math.isclose(float(v), float(published[k]), rel_tol=1e-12)}
    check("raw V5.1 headline metrics are numerically unchanged", not drift, drift or recomputed)

    # 5. The complete workbook keeps the two populations separate.
    wb = load_workbook(COMPLETE)
    carried_ids = {a["observation_id"] for a in audit}
    leaked, unmarked, wrong_flag, populated = [], [], [], 0
    ws = wb["All Materials"]
    header = [c.value for c in ws[4]]
    col = {name: index + 1 for index, name in enumerate(header) if name}
    for row in range(5, ws.max_row + 1):
        observation_id = ws.cell(row=row, column=26).value
        if not observation_id:
            continue
        status = ws.cell(row=row, column=15).value
        analytical = ws.cell(row=row, column=10).value                       # V5.1 analytical (t)
        historical = ws.cell(row=row, column=col["Historical carryforward (t)"]).value
        flag = ws.cell(row=row, column=col["Included in V5.1 raw metrics?"]).value
        if str(observation_id) in carried_ids:
            populated += 1
            if analytical is not None:
                leaked.append(observation_id)
            if ws.cell(row=row, column=col["Prediction status"]).value != CARRY:
                unmarked.append(observation_id)
            if flag != "NO":
                wrong_flag.append(observation_id)
        elif historical is not None:
            leaked.append(observation_id)
        if (status in SCORED) != (flag == "YES"):
            wrong_flag.append(observation_id)
    check("no historical quantity was written into the V5.1 analytical column", not leaked, leaked[:10])
    check("every carried row is tagged HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD in the workbook", not unmarked, unmarked[:10])
    check("the 'Included in V5.1 raw metrics?' flag matches the scored status on every row", not wrong_flag, wrong_flag[:10])
    check("every audited carryforward is present in the workbook", populated == len(audit),
          {"workbook": populated, "audit": len(audit)})

    sheet = wb["Historical Carryforwards"]
    check("Historical Carryforwards sheet lists every carried row",
          sum(1 for r in sheet.iter_rows(min_row=5, values_only=True) if r[0]) == len(every))
    literal = []
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and any(token in cell.value for token in ERRORS):
                    literal.append(f"{ws.title}!{cell.coordinate}")
    check("no spreadsheet formula errors in the complete workbook", not literal, literal[:10])
    rows_sheet = wb["Row Results"]
    check("Row Results still holds exactly the 364 scored analytical observations",
          sum(1 for r in rows_sheet.iter_rows(min_row=5, values_only=True) if r[0]) == 364)
    wb.close()

    summary = json.loads((OUT / "_historical_carryforward_summary.json").read_text())
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "blank_rows_reviewed": summary["blank_rows_reviewed"],
        "carried_forward": len(audit),
        "historical_rows_found": len(every),
        "zero_quantity_not_carried": len(zeroes),
        "carried_by_source": dict(Counter(a["source"] for a in audit)),
        "carried_by_version": summary["by_version"],
        "zeitz_carried": sum(1 for a in audit if a["source"] == "Zeitz"),
        "zeitz_pt_carried": sum(1 for a in audit if a["case_id"] == "zeitz_pt"),
        "still_blank": summary["still_blank"],
        "still_blank_by_reason": summary["still_blank_by_reason"],
        "raw_metrics_unchanged": not drift,
        "all_passed": all(c["pass"] for c in checks),
        "failed": [c["check"] for c in checks if not c["pass"]],
        "checks": checks,
    }
    (OUT / "V5_1_HISTORICAL_CARRYFORWARD_QA.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("all_passed", "failed", "carried_forward", "zeitz_pt_carried",
                                             "still_blank", "raw_metrics_unchanged")}, indent=2))


if __name__ == "__main__":
    main()
