"""Calibration_Industry_V5_1_Adjusted_Pass2.xlsx plus audit and report text."""
from __future__ import annotations

import csv, hashlib, json, statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/industry_calibration_v5_1_pass2"
BOOK = OUT / "Calibration_Industry_V5_1_Adjusted_Pass2.xlsx"
HEAD = PatternFill("solid", fgColor="1F3864"); HEADFONT = Font(color="FFFFFF", bold=True, size=11)
TITLE = Font(bold=True, size=14, color="1F3864"); NOTE = PatternFill("solid", fgColor="FFF2CC")
STRONGF = PatternFill("solid", fgColor="E2EFDA"); HOLDF = PatternFill("solid", fgColor="DDEBF7")
EXCF = PatternFill("solid", fgColor="F2F2F2")
PCT, NUM = "0.0%", "#,##0.000"


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path) -> list[dict[str, str]]:
    with p.open(newline="", encoding="utf-8-sig") as h: return list(csv.DictReader(h))


def wsheet(wb, name, title, note, headers):
    ws = wb.create_sheet(name); ws["A1"] = title; ws["A1"].font = TITLE
    ws["A2"] = note; ws["A2"].fill = NOTE
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=i, value=h); c.fill, c.font = HEAD, HEADFONT
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[4].height = 32; ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}4"
    return ws


def put(ws, rows, start=5):
    for r, row in enumerate(rows, start):
        for c, v in enumerate(row, 1): ws.cell(row=r, column=c, value=v)


def widths(ws, spec):
    for k, v in spec.items(): ws.column_dimensions[k].width = v


def num(v):
    try: return float(v)
    except (TypeError, ValueError): return None


def main() -> None:
    rows = read(OUT / "INDUSTRY_CALIBRATION_PASS2_ROW_RESULTS.csv")
    sel = read(OUT / "INDUSTRY_CALIBRATION_PASS2_PAPER_SELECTION.csv")
    params = read(OUT / "INDUSTRY_CALIBRATION_PASS2_PARAMETERS.csv")
    m = json.loads((OUT / "INDUSTRY_CALIBRATION_PASS2_METRICS.json").read_text())
    strong = set(m["strong_case_studies"]); holdouts = set(m["holdout_papers"])
    A = m["aggregate"]

    # case-level table
    per_case: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows: per_case[(r["source"], r["case_id"])].append(r)
    case_rows = []
    for (src, case), members in sorted(per_case.items()):
        ref = sum(float(x["reference_t"]) for x in members)
        raw = sum(float(x["raw_prediction_t"]) for x in members)
        cal = sum(float(x["calibrated_prediction_t"]) for x in members)
        case_rows.append([src, case, members[0]["population"], len(members), ref, raw, cal,
                          (raw - ref) / ref if ref else None, (cal - ref) / ref if ref else None,
                          abs(raw - ref) / ref if ref else None, abs(cal - ref) / ref if ref else None])

    wb = Workbook(); wb.remove(wb.active)

    ws = wb.create_sheet("README"); ws["A1"] = "EDCA V5.1 — INDUSTRY CALIBRATION PASS 2"; ws["A1"].font = TITLE
    S, D, H = A["strong_case_study_set"], A["development"], A["holdout"]
    lines = [
        ("RESEARCH STRUCTURE — THREE SEPARATE THINGS", None),
        ("1. RAW ANALYTICAL VALIDATION", "frozen and immutable: 415 observations / 106 cases / 15 sources, "
                                         "MdAPE 33.0%, case-balanced 46.5%, source-balanced 50.0%, bias +48.7%"),
        ("2. INDUSTRY CALIBRATION (this workbook)", "development subset used to estimate practical calibration "
                                                    "provisions — NOT independent validation"),
        ("3. HOLDOUT / TRANSFERABILITY", f"{', '.join(m['holdout_papers'])} — designated before fitting, "
                                         "no holdout observation entered any parameter search"),
        (None, None),
        ("Every structural component is in calibration scope", "RC beam concrete and reinforcement and RC column "
                                                               "reinforcement are calibrated, not excluded"),
        ("Selected model", f"Model {m['selected_model']} — {len([p for p in params if p['active'] == 'True'])} active parameters"),
        ("Model selection rule", m["model_selection_rule"]),
        (None, None),
        ("DEVELOPMENT SET", ", ".join(m["development_papers"])),
        ("Development paper-balanced MdAPE", f"{D['raw_paper_balanced_mdape']:.1%} raw -> {D['paper_balanced_mdape']:.1%} calibrated"),
        ("Development case-level error", f"{D['raw_case_error']:.1%} raw -> {D['case_error']:.1%} calibrated"),
        (None, None),
        ("STRONG CASE-STUDY SET", ", ".join(sorted(strong))),
        ("Observations / cases", f"{S['n']} / {S['cases']}"),
        ("MdAPE", S["mdape"]), ("Paper-balanced MdAPE", S["paper_balanced_mdape"]),
        ("Case-level error", S["case_error"]), ("Within ±20%", S["w20"]),
        (None, None),
        ("HOLDOUT", f"{H['n']} observations / {H['cases']} cases; paper-balanced "
                    f"{H['raw_paper_balanced_mdape']:.1%} raw -> {H['paper_balanced_mdape']:.1%} calibrated"),
        (None, None),
        ("This is not independent validation", "The strong-set result is a calibration/development outcome. "
                                               "The independent number is the frozen raw validation above."),
        ("Generated", m["generated_utc"]),
    ]
    for i, (label, value) in enumerate(lines, 3):
        ws.cell(row=i, column=1, value=label).font = Font(bold=label is not None and value is None)
        c = ws.cell(row=i, column=2, value=value)
        if isinstance(value, float): c.number_format = PCT
    widths(ws, {"A": 44, "B": 120})

    ws = wsheet(wb, "Calibration Parameters", "Final calibration provisions",
                "Each factor was searched only inside its professional range AND only in the direction and magnitude "
                "its own component evidence supports (median reference/EDCA over rows where that component supplies "
                ">=90% of the prediction).",
                ["Group", "Form", "Kind", "Final value", "Active", "Professional range", "Search lower",
                 "Search upper", "Own-component evidence ratio", "Dominant rows", "Mechanism", "Evidence"])
    put(ws, [[p["group"], p["form"], p["kind"], num(p["final_value"]), p["active"], p["professional_range"],
              num(p["search_lower"]), num(p["search_upper"]), num(p["own_component_evidence_ratio"]),
              p["dominant_rows"], p["mechanism"], p["evidence"]] for p in params])
    widths(ws, {"A": 30, "B": 16, "C": 40, "D": 12, "E": 9, "F": 62, "G": 12, "H": 12, "I": 22, "J": 12,
                "K": 100, "L": 90})

    ws = wsheet(wb, "Paper Results", "Paper-level raw vs calibrated",
                "Verdict uses STRONG-P2: MdAPE <=20%, case-level error <=20%, |median signed error| <=25%, "
                "and >=50% of observations within +/-20% (waived for n<5 when MdAPE <=15%).",
                ["Paper", "Population", "n", "Cases", "Raw MdAPE", "Calibrated MdAPE", "Raw case error",
                 "Calibrated case error", "Raw median signed", "Calibrated median signed", "Raw mean bias",
                 "Calibrated mean bias", "Raw ±20%", "Calibrated ±20%", "Calibrated ±10%", "Calibrated ±30%",
                 "P90 APE", "Max APE", "Verdict"])
    order = ["paper", "population", "n", "cases", "raw_mdape", "calibrated_mdape", "raw_case_error",
             "calibrated_case_error", "raw_median_signed", "calibrated_median_signed", "raw_bias",
             "calibrated_bias", "raw_within_20", "calibrated_within_20", "calibrated_within_10",
             "calibrated_within_30", "calibrated_p90", "calibrated_max", "verdict"]
    body = sorted(sel, key=lambda r: (-int(r["n"])))
    put(ws, [[r[k] if k in ("paper", "population", "verdict") else (int(r[k]) if k in ("n", "cases") else num(r[k]))
              for k in order] for r in body])
    for i, r in enumerate(body, 5):
        for col in "EFGHIJKLMNOPQR": ws[f"{col}{i}"].number_format = PCT
        if r["paper"] in strong:
            for c in range(1, 20): ws.cell(row=i, column=c).fill = STRONGF
        elif r["paper"] in holdouts:
            for c in range(1, 20): ws.cell(row=i, column=c).fill = HOLDF
        elif r["population"] == "EXCLUDED A PRIORI":
            for c in range(1, 20): ws.cell(row=i, column=c).fill = EXCF
    widths(ws, {"A": 12, "B": 18, "C": 6, "D": 6, "E": 11, "F": 13, "G": 11, "H": 14, "I": 13, "J": 16,
                "K": 11, "L": 14, "M": 10, "N": 14, "O": 13, "P": 13, "Q": 10, "R": 10, "S": 24})

    ws = wsheet(wb, "Case Results", "Case-level totals, raw vs calibrated",
                "Case-level agreement: totals summed over each design case's comparable observations.",
                ["Paper", "Case ID", "Population", "Observations", "Reference total (t)", "Raw total (t)",
                 "Calibrated total (t)", "Raw signed", "Calibrated signed", "Raw abs error", "Calibrated abs error"])
    put(ws, case_rows)
    for i, r in enumerate(case_rows, 5):
        for col in ("E", "F", "G"): ws[f"{col}{i}"].number_format = NUM
        for col in ("H", "I", "J", "K"): ws[f"{col}{i}"].number_format = PCT
        if r[0] in strong: ws.cell(row=i, column=1).fill = STRONGF
    widths(ws, {"A": 12, "B": 28, "C": 18, "D": 12, "E": 16, "F": 16, "G": 18, "H": 12, "I": 15, "J": 13, "K": 17})

    ws = wsheet(wb, "Row Results", "Row-level raw vs calibrated",
                "All 415 scored V5.1 observations. Raw analytical predictions are unaltered.",
                ["Paper", "Case ID", "Component", "Class", "Material", "System", "Population", "Reference (t)",
                 "Raw (t)", "Calibrated (t)", "Raw signed", "Raw APE", "Calibrated signed", "Calibrated APE",
                 "Calibration groups applied", "Assembly ID", "Rank", "Fields", "Analytical source file"])
    body = sorted(rows, key=lambda r: (r["source"], r["case_id"], r["material"], r["component"]))
    put(ws, [[r["source"], r["case_id"], r["component"], r["component_class"], r["material"],
              r["structural_system"], r["population"], num(r["reference_t"]), num(r["raw_prediction_t"]),
              num(r["calibrated_prediction_t"]), num(r["raw_signed"]), num(r["raw_ape"]), num(r["signed"]),
              num(r["ape"]), r["calibration_groups"], r["assembly_id"], num(r["rank"]), r["output_fields"],
              r["output_file"]] for r in body])
    for i, r in enumerate(body, 5):
        for col in ("H", "I", "J"): ws[f"{col}{i}"].number_format = NUM
        for col in ("K", "L", "M", "N"): ws[f"{col}{i}"].number_format = PCT
        if r["source"] in strong: ws.cell(row=i, column=1).fill = STRONGF
        elif r["source"] in holdouts: ws.cell(row=i, column=1).fill = HOLDF
    widths(ws, {"A": 12, "B": 26, "C": 40, "D": 18, "E": 15, "F": 44, "G": 18, "H": 14, "I": 14, "J": 15,
                "K": 12, "L": 12, "M": 15, "N": 15, "O": 70, "P": 11, "Q": 7, "R": 46, "S": 58})

    ws = wsheet(wb, "Model Comparison", "Candidate calibration models",
                "Selection was made on the development population only.",
                ["Model", "Active parameters", "Dev paper-balanced", "Dev case-balanced", "Dev MdAPE",
                 "Dev bias", "Dev ±20%", "Holdout paper-balanced", "Holdout MdAPE", "Holdout bias", "Note"])
    notes = {"A": "only independently bounded engineering provisions",
             "B": "A + cross-paper empirical component factors (beams, timber)",
             "C": "B + slab-typology split (flat / two-way / solid) — SELECTED"}
    mc = []
    for k, v in m["model_comparison"].items():
        d, h = v["development"], v["holdout"]
        mc.append([k, v["active_parameters"], d["paper_balanced"], d["case_balanced"], d["observation_mdape"],
                   d["bias"], d["within_20"], h["paper_balanced"], h["observation_mdape"], h["bias"], notes.get(k, "")])
    put(ws, mc)
    for i in range(5, 5 + len(mc)):
        for col in "CDEFGHIJ": ws[f"{col}{i}"].number_format = PCT
    widths(ws, {"A": 9, "B": 18, "C": 19, "D": 18, "E": 12, "F": 11, "G": 11, "H": 22, "I": 14, "J": 13, "K": 60})

    ws = wsheet(wb, "Aggregates", "Aggregate performance by population",
                "The strong-set row supports the statement in the report text.",
                ["Population", "Papers", "n", "Cases", "MdAPE", "Paper-balanced MdAPE",
                 "Raw paper-balanced MdAPE", "Case error", "Raw case error", "Mean bias", "±10%", "±20%", "±30%"])
    agg = []
    for label, key in (("Strong case-study set", "strong_case_study_set"), ("Development population", "development"),
                       ("Holdout", "holdout"), ("Excluded a priori", "excluded"), ("Full population", "full_population")):
        s = A[key]
        agg.append([label, ", ".join(s["papers"]), s["n"], s["cases"], s["mdape"], s.get("paper_balanced_mdape"),
                    s.get("raw_paper_balanced_mdape"), s.get("case_error"), s.get("raw_case_error"),
                    s["bias"], s["w10"], s["w20"], s["w30"]])
    put(ws, agg)
    for i in range(5, 5 + len(agg)):
        for col in "EFGHIJKLM": ws[f"{col}{i}"].number_format = PCT
    ws.cell(row=5, column=1).fill = STRONGF
    widths(ws, {"A": 26, "B": 52, "C": 6, "D": 6, "E": 11, "F": 20, "G": 22, "H": 12, "I": 14, "J": 11,
                "K": 9, "L": 9, "M": 9})

    # historical fitted factors for comparison
    book = load_workbook(ROOT / "inputs/reference_workbooks/Calibration_Industry.xlsx", data_only=True, read_only=True)
    hist = [(list(r) + [None] * 12)[:12] for r in book["Calibration Factors"].iter_rows(min_row=2, values_only=True)]
    book.close()
    hist = [h for h in hist if h[0] and h[0] != "Calibration group"]
    ws = wsheet(wb, "Historical Factor Review", "Historical fitted factors reviewed against V5.1",
                "Historical factors are empirical evidence, not external evidence. Each was checked for whether the "
                "same systematic bias survives in V5.1.",
                ["Historical group", "Typology/component", "Historical factor", "Status", "Authors",
                 "V5.1 counterpart group", "V5.1 calibrated value", "Disposition"])
    mapping = {"pt_flat_plate_concrete": "floor_concrete_pt", "hollowcore_floor_concrete": "floor_concrete_cip",
               "composite_slab_concrete_general": "floor_concrete_composite",
               "rc_flat_plate_concrete_general": "floor_concrete_flat"}
    hr = []
    for h in hist:
        group = mapping.get(str(h[0]), "")
        value = next((num(p["final_value"]) for p in params if p["group"] == group), None)
        if not group:
            disp = "no direct V5.1 counterpart group; not reinstated"
        elif value is None:
            disp = "counterpart not parameterised"
        elif abs(value - 1.0) < 1e-9:
            disp = "bias does not survive in V5.1 under its own component evidence; held at unity"
        else:
            disp = "same mechanism survives; recalibrated independently within a professional range"
        hr.append([h[0], h[1], h[2], h[9], h[6], group, value, disp])
    put(ws, hr)
    widths(ws, {"A": 34, "B": 40, "C": 15, "D": 18, "E": 30, "F": 26, "G": 18, "H": 74})

    wb.save(BOOK)
    print(json.dumps({"workbook": BOOK.name, "sha256": sha(BOOK)}, indent=2))


if __name__ == "__main__":
    main()
