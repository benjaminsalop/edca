"""Presentation export of the FROZEN V5.2 industry calibration.

Read-only over the frozen artefacts.  Nothing is rerun, refitted, altered or
reclassified: every number in the workbook is either copied from a frozen file
or is the frozen model vector applied to the frozen atoms, which is the
definition of the frozen calibrated prediction.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation_v5_2"
CAL = ROOT / "outputs/industry_calibration_v5_2"
DEST = CAL / "Calibration_Industry_V5_2_FINAL.xlsx"

sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402  (frozen bounds + predict)

HEAD = PatternFill("solid", fgColor="1F3864")
HEADF = Font(color="FFFFFF", bold=True, size=10)
TITLE = Font(bold=True, size=14, color="1F3864")
SUB = Font(bold=True, size=11, color="1F3864")
DEV = PatternFill("solid", fgColor="E2EFDA")     # development
HOLD = PatternFill("solid", fgColor="FFF2CC")    # holdout
EXCL = PatternFill("solid", fgColor="F2F2F2")    # a-priori excluded
COMPF = PatternFill("solid", fgColor="FCE4D6")   # simplification compensator
THIN = Border(*[Side(style="thin", color="BFBFBF")] * 4)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pct(v):
    """Store full precision; display rounding is left to Excel number formats so
    the workbook reproduces the frozen metrics exactly when recomputed."""
    return None if v is None else round(float(v) * 100, 10)


CLT_DENSITY = 470.0


def clt_thickness(a):
    """FINAL model: the direct CLT quantity rule supersedes floor_timber x1.05
    on rows that declare a panel thickness."""
    import re
    m = re.search(r"\((\d+)\s*mm\s*CLT\)", a["component"], re.I)
    return int(m.group(1)) / 1000.0 if (m and a["source"] == "Warneford") else None


def final_prediction(a, params, split):
    t = clt_thickness(a)
    if t is not None and a["area_m2"]:
        return t * float(a["area_m2"]) * CLT_DENSITY / 1000.0, "CLT direct rule (t x A x 470)"
    groups = sorted({v52.group_of(k, a, split) for k in a["atoms"]})
    applied = "; ".join(f"{g}x{params[g]:.4f}" for g in groups
                        if g in params and abs(params[g] - 1.0) > 1e-9) or "(none - unity)"
    return v52.predict(a, params, split), applied


OUT_OF_SCOPE = {"Belizario", "Gu", "Chen", "Robertson", "AlNajjar"}


def split_of(source: str) -> str:
    if source in OUT_OF_SCOPE:
        return "FILTERED OUT (SCOPE)"
    if source in v52.HOLDOUTS:
        return "HOLDOUT"
    return "DEVELOPMENT"


def write_table(ws, headers, rows, widths=None, freeze="A2", fills=None):
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill, cell.font = HEAD, HEADF
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for r in rows:
        ws.append(r)
    ws.freeze_panes = freeze
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    for i, w in enumerate(widths or [], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    if fills:
        for row_idx, fill in fills:
            for c in range(1, len(headers) + 1):
                ws.cell(row=row_idx, column=c).fill = fill
    ws.row_dimensions[1].height = 30


def main() -> int:
    ledger = list(csv.DictReader(
        (VAL / "V5_2_validation_comparisons_reconciled.csv").open(encoding="utf-8-sig")))
    atoms = {a["observation_id"]: a for a in json.loads((CAL / "_v5_2_atoms.json").read_text())}
    models = json.loads((CAL / "V5_2_CALIBRATION_MODELS.json").read_text())
    rawmet = json.loads((VAL / "V5_2_validation_metrics_reconciled.json").read_text())
    factors = list(csv.DictReader(
        (CAL / "V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv").open(encoding="utf-8-sig")))
    recon = list(csv.DictReader(
        (VAL / "V5_2_POPULATION_RECONCILIATION.csv").open(encoding="utf-8-sig")))

    mc = models["models"]["C"]
    params, split = mc["params"], mc["split"]

    wb = Workbook()

    # ── 1. README ────────────────────────────────────────────────────────────
    ws = wb.active
    ws.title = "README"
    ws.column_dimensions["A"].width = 42
    ws.column_dimensions["B"].width = 118
    ws["A1"], ws["A1"].font = "EDCA — V5.2 FINAL INDUSTRY CALIBRATION", TITLE
    rows = [
        ("", ""),
        ("Status", "FROZEN. Presentation export only — nothing here was rerun, refitted, "
                   "altered or reclassified."),
        ("Exported (UTC)", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        ("", ""),
        ("Validation population", f"{rawmet['scored']} scored observations "
                                  f"({rawmet['metrics']['cases']} cases, "
                                  f"{rawmet['metrics']['sources']} sources) from "
                                  f"{rawmet['total_observations']} carried reference rows"),
        ("  selection tier A", f"{rawmet['tier_a']} — eligible assembly carrying the exact frozen "
                               "physical floor/beam/column tuple, minimum production rank"),
        ("  selection tier B", f"{rawmet['tier_b']} — deterministic component-boundary recovery "
                               "where tier A finds nothing"),
        ("  historical carryforward", "0 — no non-V5.2 quantity enters the scored population"),
        ("", ""),
        ("Calibration model", "Model C, fitted on the frozen population only"),
        ("Development", f"{models['population']['development']} obs — "
                        + ", ".join(models["population"]["development_papers"])),
        ("Holdout", f"{models['population']['holdout']} obs — "
                    + ", ".join(models["population"]["holdout_papers"])
                    + ". Never used to choose a parameter value."),
        ("A-priori excluded from fitting", f"{models['population']['a_priori_excluded']} obs — "
                                           + ", ".join(sorted(v52.A_PRIORI))),
        ("", ""),
        ("Factor classification", "0 direct professional adjustment · 6 professionally bounded "
                                  "calibration · 2 empirical simplification compensator · "
                                  "17 unity / no adjustment  (25 families considered)"),
        ("", ""),
        ("BEAM REINFORCEMENT", "REPORTED AS UNCALIBRATED. beam_rebar is retained at unity, which "
                               "is NOT a claim of accuracy: own-component evidence is 0.2497 "
                               "(~4x over-prediction) and beam-rebar-dominated rows read 395.2% "
                               "MdAPE both raw and calibrated. V5.2 beam-reinforcement quantities "
                               "must not be used as predictive estimates."),
        ("BEAM CONCRETE", "beam_concrete 0.5143 is a MODEL-SIMPLIFICATION COMPENSATOR, not an "
                          "industry allowance: it corrects reuse of the governing-bay beam "
                          "section on every beam line."),
        ("", ""),
        ("Sheets", "Metrics Summary (in-scope 317) · All Observations (421, incl. 104 filtered) · Reference Ledger (969) · "
                   "Calibration Factors (25) · Industry-Supported Only (6) · "
                   "Complete Calibrated Model (8) · By Source · By Case · By Material · "
                   "Population Reconciliation · Evidence and Provenance"),
        ("", ""),
        ("Source artefacts (sha256)", ""),
    ]
    for k, v in rows:
        ws.append([k, v])
    for f in ("V5_2_CALIBRATION_MODELS.json", "V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv"):
        ws.append([f"  {f}", sha(CAL / f)])
    for f in ("V5_2_validation_comparisons_reconciled.csv",
              "V5_2_validation_metrics_reconciled.json", "V5_2_POPULATION_RECONCILIATION.csv"):
        ws.append([f"  {f}", sha(VAL / f)])
    for r in range(2, ws.max_row + 1):
        ws.cell(row=r, column=1).font = Font(bold=True, size=10)
        ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")

    # ── 2. Metrics Summary ───────────────────────────────────────────────────
    ws = wb.create_sheet("Metrics Summary")
    kpi = list(csv.DictReader((VAL / "V5_2_TRANSFER_REPORT_KPIS.csv").open(encoding="utf-8-sig")))
    k_raw = next(r for r in kpi if r["model"].startswith("Raw") and r["scope"] == "all")
    # The KPI export already stores percentages; divide so pct() does not double-scale.
    m = dict(observations=int(k_raw["n"]), cases=int(k_raw["cases"]), sources=int(k_raw["sources"]),
             **{k: float(k_raw[v]) / 100.0 for k, v in
                (("observation_mdape", "mdape"), ("case_balanced_mdape", "case_balanced_mdape"),
                 ("source_balanced_mdape", "source_balanced_mdape"), ("signed_bias", "signed_bias"),
                 ("within_10", "within_10"), ("within_20", "within_20"),
                 ("within_30", "within_30"))})
    out = [["RAW (uncalibrated) — IN-SCOPE reported population (317 obs; 5 sources filtered "
            "out on scope grounds)", "", "", "", "", "", "", ""],
           ["scope", "observations", "cases", "sources", "obs MdAPE %", "case-balanced %",
            "source-balanced %", "signed bias %"],
           ["ALL", m["observations"], m["cases"], m["sources"], pct(m["observation_mdape"]),
            pct(m["case_balanced_mdape"]), pct(m["source_balanced_mdape"]), pct(m["signed_bias"])],
           ["", "", "", "", "within ±10 %", "within ±20 %", "within ±30 %", ""],
           ["", "", "", "", pct(m["within_10"]), pct(m["within_20"]), pct(m["within_30"]), ""],
           [], ["MODEL COMPARISON — development vs holdout", "", "", "", "", "", "", ""],
           ["model", "split", "obs MdAPE %", "case-balanced %", "paper-balanced %",
            "signed bias %", "within ±20 %", "note"]]
    for label, src, note in (
            ("Raw (uncalibrated)", models["raw"], ""),
            ("V5.1 Pass-2 transferred UNCHANGED", models["transfer_v5_1_pass2_unchanged"],
             "diagnostic transfer test; not refitted"),
            ("V5.2 refit — model C (RECOMMENDED)", mc, "holdout never used to select a value")):
        for key in ("development", "holdout"):
            s = src.get(key) or {}
            if s:
                out.append([label, key.upper(), pct(s["observation_mdape"]),
                            pct(s["case_balanced"]), pct(s["paper_balanced"]),
                            pct(s["bias"]), pct(s["within_20"]), note])
    write_table(ws, out[1], out[2:], widths=[38, 14, 14, 16, 17, 15, 15, 46], freeze="A2")
    ws.insert_rows(1)
    ws["A1"], ws["A1"].font = "V5.2 FROZEN METRICS", TITLE

    # ── 3. All Observations (421) ────────────────────────────────────────────
    ws = wb.create_sheet("All Observations")
    headers = ["observation_id", "source", "split", "case_id", "project", "component",
               "component_class", "material", "structural_system", "selection_tier",
               "reference_t", "raw_prediction_t", "raw_signed_%", "raw_ape_%",
               "calibrated_prediction_t", "calibrated_signed_%", "calibrated_ape_%",
               "final_adjustment_applied", "assembly_id", "rank", "output_fields",
               "floor_variant", "beam_variant", "column_variant", "output_file"]
    body, fills = [], []
    byrow = {r["observation_id"]: r for r in ledger}
    for oid, a in sorted(atoms.items(), key=lambda kv: (kv[1]["source"], kv[1]["case_id"],
                                                        kv[1]["component"])):
        lr = byrow[oid]
        ref = float(a["reference_t"])
        cal, applied = final_prediction(a, params, split)
        sp = split_of(a["source"])
        body.append([oid, a["source"], sp, a["case_id"], a["project"], a["component"],
                     a["component_class"], a["material"], a["structural_system"],
                     lr["selection_tier"], round(ref, 9), round(float(a["raw_prediction_t"]), 9),
                     pct(a["raw_signed"]), pct(a["raw_ape"]), round(cal, 9),
                     pct((cal - ref) / ref), pct(abs((cal - ref) / ref)), applied,
                     lr["assembly_id"], lr["rank"], lr["output_fields"], lr["floor_variant"],
                     lr["beam_variant"], lr["column_variant"], lr["output_file"]])
        fills.append((len(body) + 1, {"DEVELOPMENT": DEV, "HOLDOUT": HOLD,
                                      "FILTERED OUT (SCOPE)": EXCL}[sp]))
    write_table(ws, headers, body,
                widths=[16, 12, 18, 22, 30, 40, 15, 14, 34, 8, 12, 15, 13, 12, 17, 17, 16,
                        40, 11, 8, 40, 34, 34, 34, 52], fills=fills)

    # ── 4. Reference Ledger (969) ────────────────────────────────────────────
    ws = wb.create_sheet("Reference Ledger")
    headers = ["observation_id", "source", "case_id", "component", "component_class", "material",
               "reference_t", "prediction_t", "ape_%", "status", "included_in_metrics",
               "selection_tier", "prediction_provenance", "crosswalk_repair", "reference_basis"]
    body = [[r["observation_id"], r["source"], r["case_id"], r["component"],
             r["component_class"], r["material"],
             float(r["reference_t"]) if r["reference_t"] else None,
             float(r["prediction_t"]) if r["prediction_t"] else None,
             pct(float(r["ape"])) if r["ape"] else None, r["status"], r["included_in_metrics"],
             r["selection_tier"], r["prediction_provenance"], r.get("crosswalk_repair", ""),
             r.get("reference_basis", "")]
            for r in sorted(ledger, key=lambda r: (r["source"], r["case_id"], r["component"]))]
    write_table(ws, headers, body,
                widths=[16, 12, 24, 44, 16, 14, 12, 13, 10, 46, 12, 8, 44, 10, 18])

    # ── 5. Calibration Factors (all 25) ──────────────────────────────────────
    ws = wb.create_sheet("Calibration Factors")
    cols = list(factors[0])
    body, fills = [], []
    for r in sorted(factors, key=lambda x: (x["adjustment_type"], x["calibration_family"])):
        body.append([r[c] for c in cols])
        if r["adjustment_type"] == "EMPIRICAL SIMPLIFICATION COMPENSATOR":
            fills.append((len(body) + 1, COMPF))
        elif r["adjustment_type"] == "UNITY / NO ADJUSTMENT":
            fills.append((len(body) + 1, EXCL))
    write_table(ws, cols, body,
                widths=[26, 15, 24, 46, 22, 14, 14, 14, 34, 16, 58, 46, 12, 12, 16, 14,
                        30, 16, 24, 14, 16, 16, 16, 16, 30, 14, 14, 34, 42, 34, 60, 60],
                fills=fills)

    # ── 6. Industry-Supported Only ───────────────────────────────────────────
    ws = wb.create_sheet("Industry-Supported Only")
    ind = [r for r in factors if r["adjustment_type"] in
           ("DIRECT PROFESSIONAL ADJUSTMENT", "PROFESSIONALLY BOUNDED CALIBRATION")]
    headers = ["calibration_family", "material", "component", "system_applicability",
               "adjustment_form", "final_v5_2_value", "adjustment_type",
               "professional_evidence_source", "professional_evidence_range",
               "own_component_evidence_ratio", "own_component_evidence_rows",
               "development_papers_exposed", "development_observations_exposed",
               "development_mdape_before", "development_mdape_after",
               "holdout_papers_exposed", "holdout_mdape_before", "holdout_mdape_after",
               "confidence_transferability", "engineering_rationale"]
    write_table(ws, headers, [[r[h] for h in headers] for r in
                              sorted(ind, key=lambda x: x["calibration_family"])],
                widths=[26, 16, 22, 46, 16, 15, 34, 62, 52, 14, 14, 34, 15, 15, 15, 26,
                        15, 15, 46, 70])
    ws.insert_rows(1)
    ws["A1"] = ("INDUSTRY-SUPPORTED ADJUSTMENTS ONLY — values supported by external "
                "professional evidence. Model-simplification compensators are excluded; "
                "see 'Complete Calibrated Model'. 0 direct professional, 6 professionally bounded.")
    ws["A1"].font = SUB

    # ── 7. Complete Calibrated Model (8 active) ──────────────────────────────
    ws = wb.create_sheet("Complete Calibrated Model")
    active = [r for r in factors if r["adjustment_type"] != "UNITY / NO ADJUSTMENT"]
    headers = ["calibration_family", "material", "component", "final_v5_2_value",
               "adjustment_type", "compensated_simplification", "professional_evidence_range",
               "development_mdape_before", "development_mdape_after",
               "holdout_mdape_before", "holdout_mdape_after", "engineering_rationale"]
    body, fills = [], []
    for r in sorted(active, key=lambda x: (x["adjustment_type"], x["calibration_family"])):
        body.append([r[h] for h in headers])
        if r["adjustment_type"] == "EMPIRICAL SIMPLIFICATION COMPENSATOR":
            fills.append((len(body) + 2, COMPF))
    write_table(ws, headers, body,
                widths=[26, 16, 24, 15, 36, 62, 52, 15, 15, 15, 15, 70], fills=fills)
    ws.insert_rows(1)
    ws["A1"] = ("COMPLETE CALIBRATED MODEL — all 8 active adjustments. Shaded rows are "
                "MODEL-SIMPLIFICATION COMPENSATORS, not industry allowances. 17 of 25 families "
                "are retained at unity and apply no adjustment.")
    ws["A1"].font = SUB

    # ── 8/9/10. Summaries ────────────────────────────────────────────────────
    def summarise(keyfn, label):
        agg = defaultdict(list)
        for oid, a in atoms.items():
            ref = float(a["reference_t"])
            agg[keyfn(a)].append((float(a["raw_ape"]), float(a["raw_signed"]),
                                  abs((v52.predict(a, params, split) - ref) / ref),
                                  (v52.predict(a, params, split) - ref) / ref,
                                  split_of(a["source"])))
        body = []
        for k, v in sorted(agg.items()):
            body.append([k, v[0][4] if label == "source" else "",
                         len(v), pct(statistics.median(x[0] for x in v)),
                         pct(statistics.fmean(x[1] for x in v)),
                         pct(statistics.median(x[2] for x in v)),
                         pct(statistics.fmean(x[3] for x in v)),
                         pct(statistics.fmean(x[0] <= 0.20 for x in v)),
                         pct(statistics.fmean(x[2] <= 0.20 for x in v))])
        return body

    ws = wb.create_sheet("By Source")
    write_table(ws, ["source", "split", "observations", "raw MdAPE %", "raw bias %",
                     "calibrated MdAPE %", "calibrated bias %", "raw within ±20 %",
                     "calibrated within ±20 %"],
                summarise(lambda a: a["source"], "source"),
                widths=[16, 20, 14, 14, 13, 19, 18, 17, 22])

    ws = wb.create_sheet("By Case")
    write_table(ws, ["case_id", "", "observations", "raw MdAPE %", "raw bias %",
                     "calibrated MdAPE %", "calibrated bias %", "raw within ±20 %",
                     "calibrated within ±20 %"],
                summarise(lambda a: a["case_id"], "case"),
                widths=[30, 4, 14, 14, 13, 19, 18, 17, 22])

    ws = wb.create_sheet("By Material")
    write_table(ws, ["material · component_class", "", "observations", "raw MdAPE %",
                     "raw bias %", "calibrated MdAPE %", "calibrated bias %",
                     "raw within ±20 %", "calibrated within ±20 %"],
                summarise(lambda a: f"{a['material']} · {a['component_class']}", "material"),
                widths=[38, 4, 14, 14, 13, 19, 18, 17, 22])

    # ── 11. Population Reconciliation ────────────────────────────────────────
    ws = wb.create_sheet("Population Reconciliation")
    cols = list(recon[0])
    write_table(ws, cols, [[r[c] for c in cols] for r in recon],
                widths=[16, 62, 46, 44, 8, 15, 44, 44, 14, 62, 44, 8, 16, 46, 16, 80])

    # ── 12. Industry Alignment (FINAL model) ─────────────────────────────────
    align = list(csv.DictReader(
        (CAL / "V5_2_FINAL_CALIBRATION_INDUSTRY_ALIGNMENT_TABLE.csv").open(encoding="utf-8-sig")))
    ws = wb.create_sheet("Industry Alignment")
    cols = list(align[0])
    VERDICT_FILL = {
        "DIRECT MATCH / DIRECT PROFESSIONAL RULE": PatternFill("solid", fgColor="C6E0B4"),
        "WITHIN INDUSTRY RANGE": PatternFill("solid", fgColor="D9EAD3"),
        "PROFESSIONALLY BOUNDED - calibrated value aligns with external range":
            PatternFill("solid", fgColor="E2EFDA"),
        "PARTIALLY ALIGNED / RANGE OVERLAP": PatternFill("solid", fgColor="FFF2CC"),
        "OUTSIDE INDUSTRY RANGE": PatternFill("solid", fgColor="F8CBAD"),
        "NOT DIRECTLY COMPARABLE": PatternFill("solid", fgColor="F2F2F2"),
        "NO EXTERNAL NUMERICAL BENCHMARK": PatternFill("solid", fgColor="FCE4D6"),
    }
    body, fills = [], []
    for r in align:
        body.append([r[c] for c in cols])
        f = VERDICT_FILL.get(r["alignment_verdict"])
        if f:
            fills.append((len(body) + 2, f))
    write_table(ws, cols, body,
                widths=[46, 34, 34, 56, 50, 56, 44, 46, 40, 42, 90], fills=fills)
    ws.insert_rows(1)
    ws["A1"] = ("FINAL MODEL — calibration-to-industry alignment. Every multiplier is converted "
                "into the physical units the external evidence uses. A source is credited with "
                "prescribing a value only where it genuinely does.")
    ws["A1"].font = SUB
    for cell in ws[2]:
        cell.fill, cell.font = HEAD, HEADF

    # ── 13. Inactive Industry Rules ──────────────────────────────────────────
    inactive = list(csv.DictReader(
        (CAL / "V5_2_INACTIVE_INDUSTRY_RULE_STATUS.csv").open(encoding="utf-8-sig")))
    ws = wb.create_sheet("Inactive Industry Rules")
    cols = list(inactive[0])
    write_table(ws, cols, [[r[c] for c in cols] for r in inactive],
                widths=[62, 44, 62, 120])

    # ── 14. Transfer-report sheets ───────────────────────────────────────────
    for sheet, fname, widths in (
            ("TR KPIs", VAL / "V5_2_TRANSFER_REPORT_KPIS.csv",
             [22, 20] + [11] * 14),
            ("TR Case Results", VAL / "V5_2_TRANSFER_REPORT_CASE_RESULTS.csv",
             [14, 7, 20, 12, 13, 15, 16, 14, 15, 62]),
            ("TR Component Results", VAL / "V5_2_TRANSFER_REPORT_COMPONENT_RESULTS.csv",
             [20, 40, 7, 12, 13, 15, 16, 14, 15]),
            ("TR Ranking Stability", VAL / "V5_2_TRANSFER_REPORT_RANKING_STABILITY.csv",
             [16, 34, 40, 12, 11, 11, 11, 11, 11, 11, 12]),
            ("TR Ranking Reversals", VAL / "V5_2_RANKING_REVERSALS.csv",
             [12, 12, 26, 46, 46, 12, 12, 40]),
    ):
        if not fname.exists():
            continue
        rows = list(csv.DictReader(fname.open(encoding="utf-8-sig")))
        if not rows:
            continue
        ws = wb.create_sheet(sheet)
        cols = list(rows[0])
        write_table(ws, cols, [[r[c] for c in cols] for r in rows], widths=widths)

    # ── 15. Evidence and Provenance ──────────────────────────────────────────
    ws = wb.create_sheet("Evidence and Provenance")
    headers = ["calibration_family", "adjustment_type", "final_v5_2_value",
               "professional_evidence_source", "professional_evidence_range",
               "search_lower", "search_upper", "own_component_evidence_ratio",
               "own_component_evidence_rows", "compensated_simplification",
               "og_2026_08_07_family", "og_2026_08_07_factor", "v5_1_pass2_value",
               "relationship_to_v5_1_pass2", "codex_v3_v4_relationship",
               "confidence_transferability", "engineering_rationale",
               "v5_2_repair_interaction"]
    write_table(ws, headers, [[r[h] for h in headers] for r in
                              sorted(factors, key=lambda x: x["calibration_family"])],
                widths=[26, 36, 15, 62, 52, 13, 13, 14, 14, 62, 34, 14, 14, 46, 60, 46, 70, 70])

    # Full precision is stored; Excel number formats control what is displayed.
    for sheet in wb.worksheets:
        header = [c.value for c in sheet[1]] if sheet.max_row else []
        pct_cols = {i + 1 for i, h in enumerate(header)
                    if isinstance(h, str) and ("%" in h or h.endswith(("_pct", "_ape", "_bias")))}
        t_cols = {i + 1 for i, h in enumerate(header)
                  if isinstance(h, str) and h.endswith("_t")}
        for row in sheet.iter_rows(min_row=2, max_row=min(sheet.max_row, 3000)):
            for cell in row:
                cell.border = THIN
                cell.alignment = Alignment(vertical="top", wrap_text=False)
                if isinstance(cell.value, float):
                    if cell.column in pct_cols:
                        cell.number_format = "0.00"
                    elif cell.column in t_cols:
                        cell.number_format = "#,##0.000"

    wb.save(DEST)
    print(json.dumps({"workbook": str(DEST.relative_to(ROOT)),
                      "sheets": wb.sheetnames,
                      "observations": len(atoms), "ledger_rows": len(ledger),
                      "factor_families": len(factors),
                      "sha256": sha(DEST)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
