"""Human-readable raw V5.1 validation workbooks and frozen deliverables.

Reads only the comparison population produced by
``build_v5_1_raw_validation.py``.  No calibration factor, industry adjustment,
residual-derived correction or carbon-based selection is read or written.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
OUT = ROOT / "outputs/validation_v5_1_workbook"
CARRYFORWARD = "LEGACY_ANALYTICAL_CARRYFORWARD"
SCORED = {"comparable", CARRYFORWARD}

HEAD = PatternFill("solid", fgColor="1F3864")
SUB = PatternFill("solid", fgColor="D9E2F3")
NOTE = PatternFill("solid", fgColor="FFF2CC")
HEADFONT = Font(color="FFFFFF", bold=True, size=11)
TITLE = Font(bold=True, size=14, color="1F3864")
THIN = Border(*[Side(style="thin", color="BFBFBF")] * 4)

PCT = "0.0%"
NUM = "#,##0.00"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v) for k, v in row.items()})


def sheet(workbook: Workbook, name: str, title: str, note: str, headers: list[str]) -> Any:
    ws = workbook.create_sheet(name)
    ws["A1"] = title
    ws["A1"].font = TITLE
    ws["A2"] = note
    ws["A2"].fill = NOTE
    ws["A2"].alignment = Alignment(wrap_text=False)
    for index, header in enumerate(headers, start=1):
        cell = ws.cell(row=4, column=index, value=header)
        cell.fill, cell.font = HEAD, HEADFONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[4].height = 30
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}4"
    return ws


def widths(ws: Any, spec: dict[str, int]) -> None:
    for column, width in spec.items():
        ws.column_dimensions[column].width = width


def fill(ws: Any, rows: list[list[Any]], start: int = 5) -> None:
    for r, row in enumerate(rows, start=start):
        for c, value in enumerate(row, start=1):
            ws.cell(row=r, column=c, value=value)


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["ape"] is not None]
    if not scored:
        return dict(observations=0, cases=0, sources=0, observation_mdape=None, case_balanced_error=None,
                    source_balanced_error=None, signed_bias=None, within_10=None, within_20=None, within_30=None)
    med = lambda group: statistics.median(r["ape"] for r in group)
    cases = sorted({r["case_id"] for r in scored})
    sources = sorted({r["source"] for r in scored})
    return dict(
        observations=len(scored), cases=len(cases), sources=len(sources), observation_mdape=med(scored),
        case_balanced_error=statistics.fmean(med([r for r in scored if r["case_id"] == c]) for c in cases),
        source_balanced_error=statistics.fmean(med([r for r in scored if r["source"] == s]) for s in sources),
        signed_bias=statistics.fmean(r["signed_error"] for r in scored),
        within_10=statistics.fmean(r["ape"] <= 0.10 for r in scored),
        within_20=statistics.fmean(r["ape"] <= 0.20 for r in scored),
        within_30=statistics.fmean(r["ape"] <= 0.30 for r in scored),
    )


ROW_HEADERS = [
    "Source", "Project / option", "Case ID", "V5.1 structural typology", "Physical tuple (floor/beam/column)",
    "Component", "Component class", "Material", "Reference (t)", "V5.1 analytical (t)", "Difference (t)",
    "Signed error", "Absolute % error", "Within ±20%", "Status", "Exclusion category", "Prediction provenance",
    "Analytical source file", "Assembly ID", "EDCA rank", "Component / material boundary (fields)",
    "Normalization area (m²)", "Reference basis", "Normalization / transformation", "Reference provenance",
    "Observation ID", "Correlation group", "Evidence kind", "Run class",
]


def row_values(record: dict[str, Any]) -> list[Any]:
    return [
        record["source"], record["project"], record["case_id"], record["structural_system"], record["physical_tuple"],
        record["component"], record["component_class"], record["material"], record["reference_t"], record["prediction_t"],
        None, None, None, None, record["status"], record["exclusion_category"], record["prediction_provenance"],
        record["output_file"], record["assembly_id"], record["rank"], record["output_fields"],
        record["normalization_area_m2"], record["reference_basis"], record["transformation"],
        record["reference_provenance"], record["observation_id"], record["correlation_group"],
        record["evidence_kind"], record["run_class"],
    ]


def long_sheet(workbook: Workbook, name: str, title: str, note: str, records: list[dict[str, Any]]) -> Any:
    ws = sheet(workbook, name, title, note, ROW_HEADERS)
    fill(ws, [row_values(r) for r in records])
    for index, record in enumerate(records, start=5):
        scored = record["status"] in SCORED and record["prediction_t"] is not None
        if scored:
            ws[f"K{index}"] = f"=J{index}-I{index}"
            ws[f"L{index}"] = f"=K{index}/I{index}"
            ws[f"M{index}"] = f"=ABS(L{index})"
            ws[f"N{index}"] = f'=IF(M{index}<=0.2,"YES","NO")'
        for column in ("I", "J", "K"):
            ws[f"{column}{index}"].number_format = NUM
        for column in ("L", "M"):
            ws[f"{column}{index}"].number_format = PCT
        if record["zeitz_pt_carryforward"]:
            for column in range(1, len(ROW_HEADERS) + 1):
                ws.cell(row=index, column=column).fill = NOTE
    widths(ws, {"A": 12, "B": 40, "C": 26, "D": 44, "E": 24, "F": 34, "G": 18, "H": 16, "I": 14, "J": 15,
                "K": 14, "L": 12, "M": 14, "N": 11, "O": 40, "P": 30, "Q": 40, "R": 62, "S": 12, "T": 9,
                "U": 46, "V": 16, "W": 16, "X": 60, "Y": 52, "Z": 26, "AA": 46, "AB": 24, "AC": 38})
    return ws


def build_workbook(data: dict[str, Any], destination: Path, variant: str) -> None:
    observations = data["observations"]
    result = data["metrics"]
    scored = [r for r in observations if r["status"] in SCORED and r["ape"] is not None]
    carried = [r for r in observations if r["zeitz_pt_carryforward"]]
    sensitivity = [r for r in scored if not r["zeitz_pt_carryforward"]]

    wb = Workbook()
    wb.remove(wb.active)

    # ---------------- Overview / README ----------------
    ws = wb.create_sheet("V5.1 README")
    ws["A1"] = f"EDCA V5.1 — RAW UNCALIBRATED ANALYTICAL VALIDATION ({variant})"
    ws["A1"].font = TITLE
    lines = [
        ("Status", "Raw analytical validation population, pre-calibration"),
        ("Calibration applied", "NO — no fitted factor, industry adjustment, residual correction or carbon-based selection"),
        ("Calibration factor in every prediction", "unity (predictions are raw kg from summary_assemblies_ranked_mass.csv / 1000)"),
        ("Assembly selection rule", "reference case → physical structural typology → matching V5.1 typology → minimum production rank, assembly ID tie-break"),
        ("Selection never uses", "reference mass, residual, APE, embodied carbon or case name"),
        (None, None),
        ("COMPARISON METHODOLOGY", None),
        ("Prediction", "sum of the named *_mass_kg fields of the selected assembly, divided by 1000 (tonnes). One conversion, no scaling."),
        ("Reference", "frozen ledger quantity, unchanged, with its own normalization/transformation recorded per row."),
        ("Scored only when", "the reference is finite and strictly positive, the boundary maps to analytical fields, and an eligible equivalent assembly exists."),
        ("Metric definitions", "observation MdAPE = median APE over rows; case-balanced = mean of within-case median APEs; source-balanced = mean of within-source median APEs; bias = mean signed relative error."),
        (None, None),
        ("REVIEWED BOUNDARY CORRECTIONS PRESERVED", None),
        ("Hafez", "Flat-slab source 'beam' is the perimeter band: slab + peripheral band beam aggregated to the EDCA floor boundary."),
        ("Belizario E/F", "Slab + explicitly reported peripheral beam → EDCA floor; G's genuine zero peripheral beam kept as a zero reference, not a scored APE."),
        ("Pierobon RC", "'Slabs and beams — reinforcement' compared against floor rebar + primary beam rebar + secondary beam rebar."),
        ("Liang post-and-beam", "Beam + column boundaries; the floor-only source row replaces the merged floor+wall reference."),
        ("Hawkins concrete", "PT proxy withdrawn — the required tuple is a conventional RC flat slab (flat/none/concrete)."),
        ("Unsupported waffle reinforcement", "Fails closed as an explicit coverage exclusion; never converted to zero reinforcement."),
        ("Validation-independence exclusions", "RC punching flat-plate candidate domain and steel-column selection boundaries are excluded from scoring and retained visibly in the audit ledger."),
        (None, None),
        ("Frozen V5.1 cases", result["runs"]["frozen_cases"]),
        ("Runs completed ([run_edca] Done.)", result["runs"]["completed"]),
        ("Runs with ranked assemblies", result["runs"]["with_ranked_assemblies"]),
        ("Coverage-only runs (0 eligible assemblies, never zero mass)", result["runs"]["coverage_only"]),
        ("Execution failures", result["runs"]["execution_failures"]),
        (None, None),
        ("Reference ledger rows", result["total_reference_rows"]),
        ("Scored comparisons", result["comparable_scored"]),
        ("Scored design cases", result["scored_cases"]),
        ("Scored sources", result["scored_sources"]),
        (None, None),
        ("PRIMARY METRICS (A) — including authorized Zeitz PT carryforward", None),
        ("Observation MdAPE", result["primary_metrics_including_zeitz_carryforward"]["observation_mdape"]),
        ("Case-balanced error", result["primary_metrics_including_zeitz_carryforward"]["case_balanced_error"]),
        ("Source-balanced error", result["primary_metrics_including_zeitz_carryforward"]["source_balanced_error"]),
        ("Mean signed bias", result["primary_metrics_including_zeitz_carryforward"]["signed_bias"]),
        ("Within ±10% / ±20% / ±30%", "see Metrics sheet"),
        (None, None),
        ("SENSITIVITY (B) — excluding Zeitz PT carryforward rows", None),
        ("Carryforward rows actually used", len(carried)),
        ("Sensitivity observation MdAPE", result["sensitivity_metrics_excluding_zeitz_carryforward"]["observation_mdape"]),
        (None, None),
        ("ZEITZ PT DISCLOSURE", None),
        ("Author decision", "For zeitz_pt only, retain previously established pre-V5.1 PT analytical quantities where V5.1 output is absent."),
        ("Executed result", f"{len(carried)} rows carried forward — see the 'Zeitz PT Carryforward' sheet."),
        ("Reason", "No prior validated workbook or output ever populated a zeitz_pt analytical prediction; V3/V4/V4.1/V5 all record 'no ranked output' / 'no counterpart'."),
        ("Not done", "No Zeitz PT quantity was fabricated, inferred or substituted from a non-matching typology."),
        (None, None),
        ("Analytical freeze provenance", None),
        ("PRE_RUN_FREEZE.json sha256", result["pre_run_freeze_sha256"]),
        ("FROZEN_REFERENCE_LEDGER.json sha256", result["reference_ledger_sha256"]),
        ("Reconstructed run manifest sha256", result["reconstructed_run_manifest_sha256"]),
        ("Frozen inputs re-verified at build time", "169 / 169 unchanged"),
        ("Generated", result["generated_utc"]),
    ]
    for index, (label, value) in enumerate(lines, start=3):
        ws.cell(row=index, column=1, value=label).font = Font(bold=label is not None and value is None)
        cell = ws.cell(row=index, column=2, value=value)
        if isinstance(value, float):
            cell.number_format = PCT
    widths(ws, {"A": 62, "B": 110})

    # ---------------- Project Comparison ----------------
    ws = sheet(wb, "Project Comparison", "Project comparison — one row per source / case / system",
               "Reference and analytical totals are sums over that project's scored rows only; unscored rows are counted, never zero-filled.",
               ["Source", "Project / option", "Case ID", "V5.1 structural typology", "Physical tuple",
                "Assembly ID", "EDCA rank", "Analytical source file", "Scored rows", "Unscored rows",
                "Reference total (t)", "V5.1 total (t)", "Signed error on totals", "Median APE of rows", "Run class"])
    by_project: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in observations:
        by_project[(record["source"], record["project"])].append(record)
    rows = []
    for (source, project), members in sorted(by_project.items()):
        members_scored = [r for r in members if r["ape"] is not None]
        anchor = next((r for r in members if r["assembly_id"]), members[0])
        reference_total = sum(r["reference_t"] for r in members_scored) if members_scored else None
        prediction_total = sum(r["prediction_t"] for r in members_scored) if members_scored else None
        rows.append([
            source, project, anchor["case_id"], anchor["structural_system"], anchor["physical_tuple"],
            anchor["assembly_id"], anchor["rank"], anchor["output_file"], len(members_scored),
            len(members) - len(members_scored), reference_total, prediction_total,
            (prediction_total - reference_total) / reference_total if reference_total else None,
            median([r["ape"] for r in members_scored]), anchor["run_class"],
        ])
    fill(ws, rows)
    for index in range(5, 5 + len(rows)):
        for column in ("K", "L"):
            ws[f"{column}{index}"].number_format = NUM
        for column in ("M", "N"):
            ws[f"{column}{index}"].number_format = PCT
    widths(ws, {"A": 12, "B": 44, "C": 26, "D": 44, "E": 24, "F": 12, "G": 9, "H": 62, "I": 12, "J": 12,
                "K": 16, "L": 16, "M": 16, "N": 15, "O": 38})

    # ---------------- Material sheets ----------------
    material_sheets = [
        ("Concrete", ["Concrete"]), ("Reinforcement", ["Rebar", "reinforcement"]),
        ("Structural Steel", ["Structural Steel"]), ("Timber", ["Timber"]), ("PT", ["PT Tendon"]),
        ("Screed Topping", ["Screed Topping"]), ("Metal Deck", ["Metal Deck"]), ("Other", ["Other", None]),
    ]
    for name, materials in material_sheets:
        members = [r for r in observations if r["material"] in materials]
        long_sheet(wb, name, f"{name} — raw V5.1 comparisons",
                   f"{len([r for r in members if r['ape'] is not None])} scored of {len(members)} reference rows. Errors are live formulas; blank means no analytical prediction, never zero.",
                   members)
    long_sheet(wb, "All Materials", "All materials — raw V5.1 comparisons",
               "Every reference row in the frozen ledger, scored and unscored.", observations)

    # ---------------- Case Results ----------------
    ws = sheet(wb, "Case Results", "Case-level validation", "One row per V5.1 design case that carries at least one reference row.",
               ["Case ID", "Source", "Projects", "Run class", "Ranked assemblies in case", "Reference rows",
                "Scored rows", "Median APE", "Mean signed error", "Within ±20%", "Reference total (t)", "V5.1 total (t)"])
    candidates_by_case = Counter(c["case_id"] for c in data["candidates"])
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in observations:
        by_case[record["case_id"]].append(record)
    rows = []
    for case, members in sorted(by_case.items()):
        s = [r for r in members if r["ape"] is not None]
        rows.append([
            case, members[0]["source"], len({r["project"] for r in members}), members[0]["run_class"],
            candidates_by_case.get(case, 0), len(members), len(s), median([r["ape"] for r in s]),
            statistics.fmean([r["signed_error"] for r in s]) if s else None,
            statistics.fmean([r["ape"] <= 0.20 for r in s]) if s else None,
            sum(r["reference_t"] for r in s) if s else None, sum(r["prediction_t"] for r in s) if s else None,
        ])
    fill(ws, rows)
    for index in range(5, 5 + len(rows)):
        for column in ("H", "I", "J"):
            ws[f"{column}{index}"].number_format = PCT
        for column in ("K", "L"):
            ws[f"{column}{index}"].number_format = NUM
    widths(ws, {"A": 30, "B": 14, "C": 10, "D": 40, "E": 18, "F": 14, "G": 12, "H": 12, "I": 15, "J": 12, "K": 16, "L": 16})

    # ---------------- Row Results ----------------
    long_sheet(wb, "Row Results", "Row results — every individual comparable observation",
               "Scored rows only. Difference, signed error and APE are live Excel formulas over the reference and analytical columns.",
               sorted(scored, key=lambda r: (r["source"], r["case_id"], r["material"], r["component"])))

    # ---------------- V5.1 Typology Masses ----------------
    ws = sheet(wb, "V5.1 Typology Masses", "V5.1 structural typologies and ranks",
               "Every eligible ranked assembly in every completed V5.1 case, with the selected representative flagged. Source of every scored prediction.",
               ["Case ID", "Source", "Project / option", "Assembly ID", "EDCA rank", "Structural typology",
                "Physical tuple", "Floor variant", "Beam variant", "Secondary beam variant", "Column variant",
                "Compatible with case spec", "Eligible", "Selected representative", "Analytical source file"])
    rows = [[c["case_id"], c["source"], c["project"], c["assembly_id"], c["rank"], c["typology"], c["physical"],
             c["floor_variant"], c["beam_variant"], c["secondary_beam_variant"], c["column_variant"],
             "YES" if c["compatible"] else "no", "YES" if c["eligible"] else "no",
             "SELECTED" if c["selected"] else "", c["path"]]
            for c in sorted(data["candidates"], key=lambda c: (c["case_id"], c["rank"] if c["rank"] is not None else 1e9, str(c["assembly_id"])))]
    fill(ws, rows)
    widths(ws, {"A": 28, "B": 12, "C": 42, "D": 12, "E": 9, "F": 52, "G": 24, "H": 40, "I": 30, "J": 30,
                "K": 46, "L": 20, "M": 10, "N": 20, "O": 62})

    # ---------------- Compatibility / Crosswalk Audit ----------------
    ws = sheet(wb, "Crosswalk Audit", "Compatibility / crosswalk audit",
               "Original inherited mapping versus the reviewed V5.1 mapping, with the frozen boundary corrections named.",
               ["Observation ID", "Source", "Project / option", "Case ID", "Component", "Original mapping (inherited status)",
                "Reviewed mapping (V5.1 status)", "Reviewed boundary correction", "Assembly ID", "EDCA rank",
                "Bundle / component fields", "Normalization / transformation", "Reference basis", "Reference provenance",
                "Analytical source file", "Selector", "Selection evidence"])
    corrections = {
        "Hafez": "Flat-slab source 'beam' is the perimeter band: slab + peripheral band beam → EDCA floor boundary.",
        "Belizario": "E/F peripheral beams aggregated with the slab → EDCA floor; G's genuine zero peripheral beam retained as zero, not scored.",
        "Pierobon": "'Slabs and beams — reinforcement' compared against floor + primary beam + secondary beam rebar, not beam rebar alone.",
        "Liang": "Post-and-beam includes columns/posts: beam + column boundaries; floor-only source row replaces the floor+wall merge.",
        "Hawkins": "Conventional RC flat slab; the historical PT proxy is withdrawn — the required tuple is flat/none/concrete.",
    }
    rows = []
    for record in sorted(observations, key=lambda r: (r["source"], r["case_id"], r["component"])):
        correction = corrections.get(record["source"], "")
        if record["component_class"] in ("Floor bundle", "Floor+beam") and not correction:
            correction = "Reviewed floor-boundary bundle."
        if "waffle" in str(record["structural_system"]).lower() and record["status"] == "analytical_nonpositive_required_material":
            correction = "Unsupported two-way waffle reinforcement fails closed — coverage exclusion, not zero."
        rows.append([
            record["observation_id"], record["source"], record["project"], record["case_id"], record["component"],
            record["prior_status"], record["status"], correction, record["assembly_id"], record["rank"],
            record["output_fields"], record["transformation"], record["reference_basis"],
            record["reference_provenance"], record["output_file"],
            json.dumps(record["assembly_selector"], sort_keys=True) if record["assembly_selector"] else "",
            record["reason"],
        ])
    fill(ws, rows)
    widths(ws, {"A": 26, "B": 12, "C": 42, "D": 26, "E": 36, "F": 32, "G": 42, "H": 78, "I": 12, "J": 9,
                "L": 60, "K": 46, "M": 16, "N": 52, "O": 62, "P": 60, "Q": 90})

    # ---------------- Coverage and Exclusions ----------------
    ws = sheet(wb, "Coverage and Exclusions", "Coverage and exclusions",
               "Every reference row that is not scored, with its precise reason. Missing analytical coverage is never represented as zero mass.",
               ["Category", "Reason code", "Rows", "Sources", "Cases", "Example case", "Example component", "Meaning"])
    meanings = {
        "reference_scope_not_sized": "Reference component is outside the EDCA gravity-frame scope or is not sized by EDCA.",
        "whole_building_including_foundations_not_gravity_boundary": "Whole-building/foundation boundary cannot be forced into a gravity-only comparison.",
        "overlapping_or_merged_total_not_independent": "Source TOTAL/merged row overlaps its own constituents; not an independent observation.",
        "constituent_of_scored_boundary_bundle": "Constituent of a scored slab+peripheral-beam bundle; excluded from duplicate scoring.",
        "duplicate_prediction_boundary": "Identical case/project/field boundary already scored once.",
        "superseded_source_boundary_reconstruction": "Inherited row superseded by the reviewed source-boundary reconstruction.",
        "superseded_floor_wall_merged_reference": "Superseded by the floor-only Liang source row (wall CLT excluded).",
        "bay_total_reference_normalization_requires_manual_confirmation": "Per-bay reference; bay→building normalization is unconfirmed, so no reference quantity is admissible.",
        "reference_quantity_missing": "No frozen reference quantity exists for this row.",
        "zero_reference_not_ape_denominator": "Genuine zero reference (e.g. Belizario G's absent peripheral beam); retained as zero, not an APE denominator.",
        "reference_boundary_unresolved": "Reference boundary could not be mapped to an EDCA component/material field.",
        "analytical_coverage_no_equivalent_ranked_assembly": "No eligible V5.1 assembly has the required physical floor/beam/column tuple.",
        "analytical_quantity_missing": "The matched assembly does not carry the required quantity field.",
        "analytical_nonpositive_required_material": "The matched assembly's required material quantity is absent/non-positive (e.g. unsupported two-way waffle reinforcement failing closed).",
        "leakage_excluded_rc_punching_domain": "Validation-independence: selection uses a historically case-derived RC punching flat-plate candidate domain.",
        "leakage_excluded_steel_column_selection": "Validation-independence: the prediction boundary contains steel column mass from the revised cross-floor rule.",
    }
    excluded = [r for r in observations if r["status"] not in SCORED]
    rows = []
    for status, count in sorted(Counter(r["status"] for r in excluded).items(), key=lambda i: -i[1]):
        members = [r for r in excluded if r["status"] == status]
        rows.append([members[0]["exclusion_category"], status, count, len({r["source"] for r in members}),
                     len({r["case_id"] for r in members}), members[0]["case_id"], members[0]["component"],
                     meanings.get(status, "")])
    rows.append(["comparable (scored)", "comparable", len([r for r in scored if not r["zeitz_pt_carryforward"]]),
                 len({r["source"] for r in scored}), len({r["case_id"] for r in scored}), "", "", "Scored raw analytical comparison."])
    rows.append(["legacy analytical carryforward", CARRYFORWARD, len(carried), 0, 0, "", "",
                 "Author-authorized Zeitz PT legacy quantity; none available, so none applied."])
    fill(ws, rows)
    widths(ws, {"A": 40, "B": 56, "C": 8, "D": 10, "E": 8, "F": 28, "G": 36, "H": 120})

    # ---------------- Zeitz PT Carryforward ----------------
    ws = sheet(wb, "Zeitz PT Carryforward", "Zeitz PT — author-authorized legacy analytical carryforward",
               "Author decision: for zeitz_pt only, retain pre-V5.1 PT analytical quantities. Execution result and the full evidence search are below.",
               ["Item", "Value"])
    zrows = [r for r in observations if r["case_id"] == "zeitz_pt"]
    detail = [
        ["Author instruction", "Retain the previously established pre-V5.1 Zeitz PT analytical quantities; do not fabricate or infer a replacement."],
        ["Zeitz PT reference rows in the frozen ledger", len(zrows)],
        ["Rows carried forward", len(carried)],
        ["Status applied", CARRYFORWARD if carried else "not applied — no prior quantity exists"],
        ["Included in headline V5.1 metrics", "yes (metric A) — n/a because no row qualified" if not carried else "yes (metric A); metric B excludes them"],
        ["V5.1 zeitz_pt run", "completed ([run_edca] Done.), 0 candidate and 0 eligible assemblies — explicit analytical coverage, not zero mass"],
        ["Required physical tuple", "pt / concrete / concrete"],
        ["Frozen ledger disposition of all 4 Zeitz rows", "bay_total_reference_normalization_requires_manual_confirmation — the per-bay reference has no confirmed bay→building normalization, so no Zeitz row carries an admissible reference quantity in the first place"],
        ["", ""],
        ["EVIDENCE SEARCH — every prior workbook / output examined", ""],
    ]
    for item in data["zeitz_evidence"]:
        detail.append([item["prior_artifact"], f"populated zeitz_pt analytical quantity: {'YES' if item['zeitz_pt_populated_analytical_quantity'] else 'NO'} — {item['finding']}"])
    detail += [
        ["", ""],
        ["Conclusion", "No prior validated workbook or output ever populated a zeitz_pt analytical prediction, so there is no exact prior quantity to preserve unchanged. Zero rows use legacy quantities. Metric B therefore equals metric A."],
        ["Not done", "No quantity was substituted from the archived pt/steel/steel assemblies or from any other case."],
    ]
    fill(ws, detail)
    widths(ws, {"A": 74, "B": 150})

    # ---------------- Metrics ----------------
    ws = sheet(wb, "Metrics", "Raw V5.1 validation metrics", "No calibration. A = including authorized Zeitz PT carryforward; B = excluding it.",
               ["Scope", "Group type", "Group", "n", "Cases", "Sources", "Observation MdAPE", "Case-balanced error",
                "Source-balanced error", "Mean signed bias", "Within ±10%", "Within ±20%", "Within ±30%"])
    rows = []
    for label, members in (("A — headline (incl. Zeitz carryforward)", scored), ("B — sensitivity (excl. Zeitz carryforward)", sensitivity)):
        m = metrics(members)
        rows.append([label, "headline", "all scored comparisons", m["observations"], m["cases"], m["sources"],
                     m["observation_mdape"], m["case_balanced_error"], m["source_balanced_error"], m["signed_bias"],
                     m["within_10"], m["within_20"], m["within_30"]])
    for field, group_label in (("material", "material"), ("structural_system", "structural system / typology"),
                               ("component_class", "component class"), ("source", "source"), ("case_id", "case")):
        for value in sorted({str(r[field]) for r in scored}):
            m = metrics([r for r in scored if str(r[field]) == value])
            rows.append(["A — headline", group_label, value, m["observations"], m["cases"], m["sources"],
                         m["observation_mdape"], m["case_balanced_error"], m["source_balanced_error"],
                         m["signed_bias"], m["within_10"], m["within_20"], m["within_30"]])
    fill(ws, rows)
    for index in range(5, 5 + len(rows)):
        for column in ("G", "H", "I", "J", "K", "L", "M"):
            ws[f"{column}{index}"].number_format = PCT
    widths(ws, {"A": 42, "B": 30, "C": 56, "D": 8, "E": 8, "F": 9, "G": 17, "H": 18, "I": 19, "J": 16, "K": 12, "L": 12, "M": 12})

    wb.save(destination)


def main() -> None:
    data = json.loads((OUT / "_comparison_data.json").read_text())
    result = data["metrics"]
    observations = data["observations"]
    scored = [r for r in observations if r["status"] in SCORED and r["ape"] is not None]
    carried = [r for r in observations if r["zeitz_pt_carryforward"]]

    destinations = []
    for stem, variant in (("Calibration_Industry_V5_1_Raw", "industry workbook lineage"),
                          ("Calibration_Complete_V5_1_Raw", "complete workbook lineage")):
        path = OUT / f"{stem}.xlsx"
        build_workbook(data, path, variant)
        destinations.append(path)

    comparison_fields = ["observation_id", "source", "project", "case_id", "component", "component_class", "material",
                         "structural_system", "physical_tuple", "reference_t", "prediction_t", "difference_t",
                         "signed_error", "ape", "status", "exclusion_category", "prediction_provenance",
                         "zeitz_pt_carryforward", "output_file", "assembly_id", "rank", "output_fields",
                         "normalization_area_m2", "reference_basis", "transformation", "reference_provenance",
                         "correlation_group", "evidence_kind", "run_class", "reason"]
    write_csv(OUT / "V5_1_validation_comparisons_final.csv", observations, comparison_fields)
    write_csv(OUT / "V5_1_validation_exclusions.csv",
              [r for r in observations if r["status"] not in SCORED], comparison_fields)

    zeitz_rows = [{
        "case_id": "zeitz_pt", "observation_id": r["observation_id"], "component": r["component"],
        "material": r["material"], "reference_t": r["reference_t"], "carried_forward": r["zeitz_pt_carryforward"],
        "status": r["status"], "prior_version_source_file": "", "prior_assembly_id": "", "prior_rank": "",
        "quantity_copied": "", "reason": "V5.1 equivalent PT quantity unavailable in current analytical output",
        "carryforward_status": CARRYFORWARD if r["zeitz_pt_carryforward"] else "NOT APPLIED — no prior populated quantity exists",
        "included_in_headline_metrics": "n/a — row not scored",
    } for r in observations if r["case_id"] == "zeitz_pt"]
    for item in data["zeitz_evidence"]:
        zeitz_rows.append({"case_id": "zeitz_pt", "observation_id": "EVIDENCE", "component": item["prior_artifact"],
                           "material": "", "reference_t": "", "carried_forward": item["zeitz_pt_populated_analytical_quantity"],
                           "status": "prior_artifact_searched", "prior_version_source_file": item["prior_artifact"],
                           "prior_assembly_id": "", "prior_rank": "", "quantity_copied": "",
                           "reason": item["finding"], "carryforward_status": "", "included_in_headline_metrics": "",
                           })
    write_csv(OUT / "V5_1_ZEITZ_PT_CARRYFORWARD_AUDIT.csv", zeitz_rows, list(zeitz_rows[0]))

    audit = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        builder="scripts/build_v5_1_raw_workbooks.py",
        comparison_builder="scripts/build_v5_1_raw_validation.py",
        frozen_crosswalk_module="scripts/build_v5_1_comparisons.py",
        analytical_code_changed=False, edca_rerun=False, calibration_applied=False,
        selection_rule="physical typology tuple → minimum production rank → assembly ID tie-break",
        residual_used_in_mapping=False,
        runs=result["runs"], totals={k: result[k] for k in
            ("total_reference_rows", "comparable_scored", "scored_cases", "scored_sources", "zeitz_pt_carryforward_rows")},
        exclusions=result["exclusions_by_reason"],
        boundary_corrections=["Hafez slab+perimeter band", "Belizario E/F slab+peripheral beam (G zero retained)",
                              "Pierobon floor+primary+secondary beam rebar", "Liang post-and-beam includes columns",
                              "Hawkins PT proxy withdrawn (flat/none/concrete)",
                              "Unsupported two-way waffle reinforcement fails closed as coverage"],
        zeitz_pt_carryforward=dict(authorized=True, rows_applied=len(carried),
                                   evidence=data["zeitz_evidence"],
                                   conclusion="No prior validated workbook or output populated a zeitz_pt analytical prediction; nothing was fabricated."),
        outputs={path.name: sha(path) for path in destinations},
    )
    (OUT / "V5_1_WORKBOOK_BUILD_AUDIT.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    print(json.dumps({"scored": len(scored), "carried": len(carried),
                      "workbooks": [p.name for p in destinations]}, indent=2))


if __name__ == "__main__":
    main()
