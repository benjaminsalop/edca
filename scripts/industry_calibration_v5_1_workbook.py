"""Calibration_Industry_V5_1_Adjusted.xlsx and the accompanying reports."""
from __future__ import annotations

import csv, hashlib, json, statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs/validation_v5_1_workbook"
OUT = ROOT / "outputs/industry_calibration_v5_1"
BOOK = OUT / "Calibration_Industry_V5_1_Adjusted.xlsx"

HEAD = PatternFill("solid", fgColor="1F3864")
HEADFONT = Font(color="FFFFFF", bold=True, size=11)
TITLE = Font(bold=True, size=14, color="1F3864")
NOTE = PatternFill("solid", fgColor="FFF2CC")
STRONGF = PatternFill("solid", fgColor="E2EFDA")
OOSF = PatternFill("solid", fgColor="F2F2F2")
HISTF = PatternFill("solid", fgColor="FCE4D6")
PCT, NUM = "0.0%", "#,##0.000"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sheet(wb: Workbook, name: str, title: str, note: str, headers: list[str]) -> Any:
    ws = wb.create_sheet(name)
    ws["A1"] = title
    ws["A1"].font = TITLE
    ws["A2"] = note
    ws["A2"].fill = NOTE
    for index, header in enumerate(headers, start=1):
        cell = ws.cell(row=4, column=index, value=header)
        cell.fill, cell.font = HEAD, HEADFONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[4].height = 30
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}4"
    return ws


def fill(ws: Any, rows: list[list[Any]], start: int = 5) -> None:
    for r, row in enumerate(rows, start=start):
        for c, value in enumerate(row, start=1):
            ws.cell(row=r, column=c, value=value)


def widths(ws: Any, spec: dict[str, int]) -> None:
    for column, width in spec.items():
        ws.column_dimensions[column].width = width


def historical_author_performance() -> list[list[Any]]:
    book = load_workbook(ROOT / "inputs/reference_workbooks/Calibration_Industry.xlsx",
                         data_only=True, read_only=True)
    rows = [(list(r) + [None] * 10)[:10] for r in book["Author Decisions"].iter_rows(min_row=2, values_only=True)]
    book.close()
    return [r for r in rows if r[0] and r[0] != "Author"]


def main() -> None:
    results = read(OUT / "INDUSTRY_CALIBRATION_V5_1_ROW_RESULTS.csv")
    selection = read(OUT / "INDUSTRY_CALIBRATION_V5_1_PAPER_SELECTION.csv")
    metrics = json.loads((OUT / "INDUSTRY_CALIBRATION_V5_1_METRICS.json").read_text())
    prereg = json.loads((OUT / "_prereg_frozen.json").read_text())
    historical = json.loads((OUT / "_historical_rows.json").read_text())
    strong = set(metrics["strong_case_studies"])
    agg = metrics["aggregate"]

    wb = Workbook()
    wb.remove(wb.active)

    # ---------------- README ----------------
    ws = wb.create_sheet("README")
    ws["A1"] = "EDCA V5.1 — INDUSTRY CALIBRATION / PROFESSIONAL-PRACTICE ADJUSTMENT"
    ws["A1"].font = TITLE
    strong_set = agg["strong_case_study_set"]
    lines = [
        ("THREE POPULATIONS ARE KEPT SEPARATE", None),
        ("RAW VALIDATION", "frozen, immutable: 415 observations, 106 cases, 15 sources, MdAPE 33.0%, "
                           "case-balanced 46.5%, source-balanced 50.0%, bias +48.7%"),
        ("INDUSTRY CALIBRATION / DEVELOPMENT", "this workbook — applicability scope declared, professional "
                                               "provisions applied once from a frozen preregistration"),
        ("HOLDOUT / TRANSFERABILITY CHECK", metrics["holdout_statement"]),
        (None, None),
        ("Preregistration SHA-256", metrics["preregistration_sha256"]),
        ("Adjustments applied", "exactly once, after the preregistration was hashed; none was revised afterwards"),
        ("Residual-derived provisions", "NONE — every value is a published professional allowance or product quantity"),
        (None, None),
        ("APPLICABILITY SCOPE (SCOPE-01)", metrics["scope_rule"]),
        ("Rows in calibrated scope", f'{metrics["rows_in_calibrated_scope"]} of {metrics["rows_total"]}'),
        (None, None),
        ("STRONG CASE-STUDY CRITERION (STRONG-01)", metrics["criterion"]),
        ("Strong case studies", ", ".join(metrics["strong_case_studies"])),
        ("Observations / cases", f'{strong_set["n"]} / {strong_set["cases"]}'),
        ("Strong-set MdAPE", strong_set["mdape"]),
        ("Strong-set paper-balanced MdAPE", strong_set["paper_balanced_mdape"]),
        ("Strong-set within ±20%", strong_set["within_20"]),
        ("Strong-set mean signed bias", strong_set["bias"]),
        (None, None),
        ("HONEST FINDING", "the professional provisions are small and do not by themselves improve agreement "
                           "(raw paper-balanced MdAPE on the same set is "
                           f'{strong_set["raw_paper_balanced_mdape"]:.1%} against {strong_set["paper_balanced_mdape"]:.1%} '
                           "adjusted). The improvement over the raw headline comes from declaring the "
                           "applicability scope, not from the size of the factors."),
        ("Historical carryforwards", f'{metrics["historical_carryforwards"]["rows"]} Zeitz/Hafez rows, development '
                                     "material only, never in raw or calibrated metrics"),
        ("Raw freeze untouched", "outputs/validation_v5_1_workbook/Calibration_Industry_V5_1_Raw_Complete.xlsx"),
        ("Generated", metrics["generated_utc"]),
    ]
    for index, (label, value) in enumerate(lines, start=3):
        ws.cell(row=index, column=1, value=label).font = Font(bold=label is not None and value is None)
        cell = ws.cell(row=index, column=2, value=value)
        if isinstance(value, float):
            cell.number_format = PCT
    widths(ws, {"A": 46, "B": 130})

    # ---------------- Preregistered Adjustments ----------------
    ws = sheet(wb, "Adjustments", "Preregistered industry-practice provisions",
               f"Frozen at SHA-256 {metrics['preregistration_sha256']} before any adjusted metric was computed.",
               ["ID", "System / component", "Material", "Form", "Value", "Units", "Normalization basis",
                "Mechanism", "Source", "Derivation", "Applicability", "Exclusions", "Confidence",
                "Residual-derived?", "Rows touched"])
    usage = Counter()
    for row in results:
        for item in row["adjustments_applied"].split("+"):
            if item != "none":
                usage[item] += 1
    fill(ws, [[a["adjustment_id"], a["system_component"], a["material"], a["adjustment_form"], a["value"],
               a["units"], a["normalization_basis"], a["engineering_mechanism"], a["source"], a["derivation"],
               a["applicability"], a["exclusions"], a["confidence"], a["residual_derived"],
               usage.get(a["adjustment_id"], 0)] for a in prereg["adjustments"]])
    widths(ws, {"A": 9, "B": 52, "C": 20, "D": 22, "E": 9, "F": 26, "G": 44, "H": 100, "I": 90, "J": 70,
                "K": 66, "L": 66, "M": 20, "N": 16, "O": 13})

    # ---------------- Paper Selection ----------------
    ws = sheet(wb, "Paper Selection", "Paper selection and disposition",
               "A priori exclusions were decided on methodology/scope before adjusted metrics existed. "
               "'Does not meet STRONG-01' is a reported outcome, not an exclusion.",
               [h.replace("_", " ").title() for h in selection[0]])
    fill(ws, [[float(v) if k.startswith(("raw_", "adjusted_")) and v not in ("", None) else v
               for k, v in r.items()] for r in selection])
    for index, r in enumerate(selection, start=5):
        for column in ("I", "J", "K", "L", "M", "N", "O", "P", "Q", "R"):
            ws[f"{column}{index}"].number_format = PCT
        if r["paper"] in strong:
            for column in range(1, len(selection[0]) + 1):
                ws.cell(row=index, column=column).fill = STRONGF
    widths(ws, {"A": 13, "B": 42, "C": 80, "D": 9, "E": 9, "F": 8, "G": 10, "H": 11, "I": 11, "J": 11,
                "K": 11, "L": 11, "M": 11, "N": 11, "O": 11, "P": 11, "Q": 11, "R": 11, "S": 46, "T": 10})

    # ---------------- Row Results ----------------
    ws = sheet(wb, "Row Results", "Row-level raw vs industry-adjusted comparison",
               "Every scored V5.1 observation. Out-of-scope rows keep their raw values and are shaded grey; "
               "no raw analytical prediction was altered.",
               ["Source", "Case ID", "Component", "Class", "Material", "System", "Reference (t)",
                "Raw V5.1 (t)", "Adjusted (t)", "Adjustments", "Derivation", "Raw signed", "Raw APE",
                "Adjusted signed", "Adjusted APE", "In calibrated scope", "Out-of-scope reason",
                "Assembly ID", "Rank", "Fields", "Analytical source file"])
    body = sorted(results, key=lambda r: (r["source"], r["case_id"], r["material"], r["component"]))
    fill(ws, [[r["source"], r["case_id"], r["component"], r["component_class"], r["material"],
               r["structural_system"], float(r["reference_t"]), float(r["raw_prediction_t"]),
               float(r["adjusted_prediction_t"]), r["adjustments_applied"], r["adjustment_derivation"],
               float(r["raw_signed"]), float(r["raw_ape"]), float(r["signed"]), float(r["ape"]),
               "YES" if r["in_calibrated_scope"] == "True" else "NO", r["out_of_scope_reason"],
               r["assembly_id"], r["rank"], r["output_fields"], r["output_file"]] for r in body])
    for index, r in enumerate(body, start=5):
        for column in ("G", "H", "I"):
            ws[f"{column}{index}"].number_format = NUM
        for column in ("L", "M", "N", "O"):
            ws[f"{column}{index}"].number_format = PCT
        if r["in_calibrated_scope"] != "True":
            for column in range(1, 22):
                ws.cell(row=index, column=column).fill = OOSF
        elif r["source"] in strong:
            ws.cell(row=index, column=1).fill = STRONGF
    widths(ws, {"A": 12, "B": 26, "C": 40, "D": 18, "E": 16, "F": 44, "G": 14, "H": 14, "I": 14, "J": 16,
                "K": 62, "L": 12, "M": 12, "N": 14, "O": 14, "P": 18, "Q": 76, "R": 11, "S": 8, "T": 46, "U": 60})

    # ---------------- Paper Metrics ----------------
    ws = sheet(wb, "Paper Metrics", "Paper-level metrics — raw, in-scope raw, industry-adjusted",
               "Raw metrics are reproduced from the frozen package and are not recomputed here.",
               ["Paper", "Population", "n", "Cases", "MdAPE", "Mean APE", "Mean signed bias", "P90 APE",
                "Max APE", "Within ±10%", "Within ±20%", "Within ±30%", "Worst subgroup (n≥3)", "Disposition"])
    rows = []
    for paper in sorted(metrics["per_paper"]):
        info = metrics["per_paper"][paper]
        for label, key in (("raw — all observations", "raw_all"), ("raw — in calibrated scope", "raw_in_scope"),
                           ("industry-adjusted — in scope", "adjusted_in_scope")):
            s = info[key]
            rows.append([paper, label, s["n"], s["cases"], s["mdape"], s["mean_ape"], s["bias"], s["p90"],
                         s["max"], s["within_10"], s["within_20"], s["within_30"],
                         info["worst_subgroup"] if key == "adjusted_in_scope" else "",
                         info["disposition"] if key == "adjusted_in_scope" else ""])
    fill(ws, rows)
    for index, r in enumerate(rows, start=5):
        for column in ("E", "F", "G", "H", "I", "J", "K", "L"):
            ws[f"{column}{index}"].number_format = PCT
        if r[0] in strong:
            ws.cell(row=index, column=1).fill = STRONGF
    widths(ws, {"A": 13, "B": 30, "C": 7, "D": 7, "E": 11, "F": 11, "G": 15, "H": 11, "I": 11, "J": 12,
                "K": 12, "L": 12, "M": 46, "N": 40})

    # ---------------- Aggregate Metrics ----------------
    ws = sheet(wb, "Aggregate Metrics", "Aggregate performance by population",
               "The statement in the report text is supported by the 'Strong case-study set' row.",
               ["Population", "Papers", "n", "Cases", "MdAPE", "Paper-balanced MdAPE",
                "Raw paper-balanced MdAPE", "Mean signed bias", "Within ±10%", "Within ±20%", "Within ±30%"])
    rows = []
    for label, key in (("Strong case-study set", "strong_case_study_set"),
                       ("All evaluated papers", "all_evaluated_papers"),
                       ("Full eligible population (all 15 papers, in scope)", "full_eligible_population"),
                       ("Transferability check — a priori excluded papers", "transferability_check_excluded_papers")):
        s = agg[key]
        rows.append([label, ", ".join(s["papers"]), s["n"], s["cases"], s["mdape"],
                     s.get("paper_balanced_mdape"), s.get("raw_paper_balanced_mdape"), s["bias"],
                     s["within_10"], s["within_20"], s["within_30"]])
    fill(ws, rows)
    for index in range(5, 5 + len(rows)):
        for column in ("E", "F", "G", "H", "I", "J", "K"):
            ws[f"{column}{index}"].number_format = PCT
    ws.cell(row=5, column=1).fill = STRONGF
    widths(ws, {"A": 46, "B": 52, "C": 7, "D": 7, "E": 11, "F": 20, "G": 22, "H": 15, "I": 12, "J": 12, "K": 12})

    # ---------------- Historical comparison ----------------
    ws = sheet(wb, "Historical Fitted Comparison", "Historical fitted calibration vs V5.1 industry calibration",
               "The historical workbook fitted multiplicative factors to residuals; this exercise does not. "
               "Its author-level baseline/adjusted errors are reproduced for context only.",
               ["Author", "Historical decision", "Historical rows", "Historical baseline MAE",
                "Historical adjusted MAE", "Historical adjusted in-band", "V5.1 raw MdAPE (all)",
                "V5.1 adjusted MdAPE (in scope)", "V5.1 disposition"])
    rows = []
    for h in historical_author_performance():
        paper = str(h[0])
        info = metrics["per_paper"].get(paper)
        rows.append([paper, h[1], h[2], h[3], h[4], h[7],
                     info["raw_all"]["mdape"] if info else None,
                     info["adjusted_in_scope"]["mdape"] if info else None,
                     info["disposition"] if info else "not in the V5.1 population"])
    fill(ws, rows)
    for index in range(5, 5 + len(rows)):
        for column in ("D", "E", "F", "G", "H"):
            ws[f"{column}{index}"].number_format = PCT
    widths(ws, {"A": 14, "B": 16, "C": 10, "D": 22, "E": 22, "F": 22, "G": 20, "H": 26, "I": 40})

    # ---------------- Historical carryforwards ----------------
    ws = sheet(wb, "Historical Carryforwards", "Zeitz and Hafez historical carryforwards",
               "Development material only. These are historical industry_calibration quantities, NOT current "
               "V5.1 analytical outputs, and they enter neither the raw nor the calibrated metrics.",
               ["Source", "V5.1 case", "Historical project", "Component", "Material", "Reference (t)",
                "Historical EDCA (t)", "Historical factor", "Historical adjusted (t)", "Signed error",
                "APE", "Status", "Role", "Provenance"])
    fill(ws, [[h["source"], h["case_id"], h["project"], h["component"], h["material"], h["reference_t"],
               h["historical_edca_t"], h["historical_factor"], h["historical_adjusted_t"], h["signed"],
               h["ape"], h["status"], h["role"], h["provenance"]] for h in historical])
    for index in range(5, 5 + len(historical)):
        for column in ("F", "G", "I"):
            ws[f"{column}{index}"].number_format = NUM
        for column in ("J", "K"):
            ws[f"{column}{index}"].number_format = PCT
        for column in range(1, 15):
            ws.cell(row=index, column=column).fill = HISTF
    widths(ws, {"A": 10, "B": 24, "C": 56, "D": 34, "E": 16, "F": 14, "G": 18, "H": 14, "I": 18, "J": 13,
                "K": 11, "L": 46, "M": 60, "N": 66})

    # ---------------- Out of scope ----------------
    ws = sheet(wb, "Out of Calibrated Scope", "Comparisons outside the calibrated applicability scope",
               "Declared analytical limitations, not adjustments. Applied uniformly by component to every paper.",
               ["Reason", "Rows", "Papers", "Cases", "Raw MdAPE", "Raw mean signed bias"])
    rows = []
    for reason, count in sorted(metrics["rows_out_of_scope"].items(), key=lambda i: -i[1]):
        members = [r for r in results if r["out_of_scope_reason"] == reason]
        ape = [float(r["raw_ape"]) for r in members]
        rows.append([reason, count, len({r["source"] for r in members}), len({r["case_id"] for r in members}),
                     statistics.median(ape), statistics.fmean(float(r["raw_signed"]) for r in members)])
    fill(ws, rows)
    for index in range(5, 5 + len(rows)):
        for column in ("E", "F"):
            ws[f"{column}{index}"].number_format = PCT
    widths(ws, {"A": 120, "B": 8, "C": 9, "D": 8, "E": 12, "F": 20})

    wb.save(BOOK)
    print(json.dumps({"workbook": BOOK.name, "sha256": sha(BOOK)}, indent=2))


if __name__ == "__main__":
    main()
