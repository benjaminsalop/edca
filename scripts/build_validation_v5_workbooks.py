#!/usr/bin/env python3
"""Repopulate the V4.1 reconciled validation workbooks with V5 predictions.

Reference quantities, comparison boundaries, grades/statuses, and provenance
are inherited unchanged. Only raw analytical predictions and their derived
errors are refreshed from the V5 reruns (or the frozen V4.1 output for cases
outside the affected EC2 flat-plate-capable scope).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from artifact_tool_v2 import Blob, SpreadsheetFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "validation_v5"
V4_DIR = ROOT / "outputs" / "validation_v4_1"
RERUN_ROOT = OUT / "raw_runs"
LONG_COLUMNS = 25
COMPARABLE = "comparable"


def number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def selected_by_typology(path: Path) -> dict[str, tuple[dict[str, str], int, str]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(path):
        typology = str(row.get("structural_class") or "").strip()
        rank = number(row.get("rank"))
        if typology and rank is not None:
            groups[typology].append(row)
    selected: dict[str, tuple[dict[str, str], int, str]] = {}
    for typology, rows in groups.items():
        rows.sort(key=lambda row: (number(row.get("rank")) or math.inf, str(row.get("assembly_id") or "")))
        ranks = ", ".join(str(int(number(row.get("rank")) or 0)) for row in rows)
        selected[typology] = (rows[0], len(rows), ranks)
    return selected


def prediction_path(case: str, v4_path: str) -> Path:
    rerun = RERUN_ROOT / case / "summary_assemblies_ranked_mass.csv"
    return rerun if rerun.exists() else ROOT / v4_path


def prediction_tonnes(row: dict[str, str], field_expression: str) -> float:
    fields = [field.strip() for field in str(field_expression or "").split("+") if field.strip()]
    if not fields:
        raise ValueError("No analytical output field expression")
    total = 0.0
    for field in fields:
        value = number(row.get(field))
        if value is None:
            raise ValueError(f"Missing/non-numeric analytical field {field}")
        total += value
    return total / 1000.0


def row_key(row: list[Any]) -> tuple[Any, ...]:
    return (row[0], row[1], row[2], row[4], row[5], row[6], row[24])


def update_long_rows(values: list[list[Any]]) -> tuple[list[list[Any]], dict[str, Any]]:
    cache: dict[Path, dict[str, tuple[dict[str, str], int, str]]] = {}
    updated: list[list[Any]] = []
    missing: list[dict[str, str]] = []
    changed = 0
    for original in values:
        row = list(original) + [None] * max(0, LONG_COLUMNS - len(original))
        row = row[:LONG_COLUMNS]
        # The V4.1 reconciliation still contained historical "V3" wording in
        # narrative cells.  Relabel the analytical revision without changing
        # any frozen boundary, reference, grade, or inclusion decision.
        row = [value.replace("V3", "V5") if isinstance(value, str) else value for value in row]
        case, typology, old_path, fields = row[2], row[3], row[20], row[23]
        if case and typology and old_path and fields:
            path = prediction_path(str(case), str(old_path))
            if path not in cache:
                cache[path] = selected_by_typology(path)
            selected = cache[path].get(str(typology))
            if selected is None:
                missing.append({"case": str(case), "typology": str(typology), "path": str(path.relative_to(ROOT))})
            else:
                analytical, n_typology, ranks = selected
                new_prediction = prediction_tonnes(analytical, str(fields))
                old_prediction = number(row[8])
                if old_prediction is None or not math.isclose(old_prediction, new_prediction, rel_tol=1e-12, abs_tol=1e-9):
                    changed += 1
                row[8] = new_prediction
                ref = number(row[7])
                if ref is not None and ref > 0.0:
                    row[9] = new_prediction - ref
                    row[10] = row[9] / ref
                    row[11] = abs(row[10])
                    ref_intensity = number(row[12])
                    row[13] = new_prediction / ref * ref_intensity if ref_intensity is not None else None
                row[20] = str(path.relative_to(ROOT))
                row[21] = analytical.get("assembly_id")
                row[22] = number(analytical.get("rank"))
                # n/rank siblings are retained on the raw typology sheet; the
                # long sheet preserves its original 25-column reconciliation layout.
        updated.append(row)
    return updated, {"prediction_rows_changed": changed, "missing_typologies": missing}


def metric_rows(rows: list[list[Any]]) -> list[list[Any]]:
    comparable = [row for row in rows if row[19] == COMPARABLE and number(row[10]) is not None]
    strata = [
        ("source", 0),
        ("project / option", 1),
        ("material", 6),
        ("component class", 5),
        ("structural typology", 3),
    ]
    result: list[list[Any]] = []
    for label, index in strata:
        groups: dict[str, list[list[Any]]] = defaultdict(list)
        for row in comparable:
            groups[str(row[index])].append(row)
        for group, members in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
            signed = [float(row[10]) for row in members]
            ape = [float(row[11]) for row in members]
            sources = sorted({str(row[0]) for row in members})
            source_note = f"{sources[0]} (single-source)" if len(sources) == 1 else ", ".join(sources)
            result.append([
                label, group, len(members), statistics.fmean(signed), statistics.fmean(ape), statistics.median(ape),
                sum(value <= 0.10 for value in ape) / len(ape),
                sum(value <= 0.20 for value in ape) / len(ape),
                sum(value <= 0.30 for value in ape) / len(ape),
                sum(value <= 0.50 for value in ape) / len(ape),
                source_note,
            ])
    return result


def weighted_median(values: list[tuple[float, float]]) -> float:
    ordered = sorted(values)
    half = sum(weight for _, weight in ordered) / 2.0
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= half:
            return value
    return ordered[-1][0]


def headline(rows: list[list[Any]]) -> dict[str, float | int]:
    comparable = [row for row in rows if row[19] == COMPARABLE and number(row[11]) is not None]
    case_counts = Counter(str(row[2]) for row in comparable)
    source_counts = Counter(str(row[0]) for row in comparable)
    by_case: dict[str, list[float]] = defaultdict(list)
    by_source: dict[str, list[float]] = defaultdict(list)
    for row in comparable:
        by_case[str(row[2])].append(float(row[11]))
        by_source[str(row[0])].append(float(row[11]))
    return {
        "comparisons": len(comparable),
        "cases": len(case_counts),
        "sources": len(source_counts),
        "observation_weighted_mdape": statistics.median(float(row[11]) for row in comparable),
        # V4.1's frozen balancing rule: calculate MdAPE within each case/source,
        # then average those equally weighted case/source MdAPEs.
        "case_balanced_mdape": statistics.fmean(statistics.median(values) for values in by_case.values()),
        "source_balanced_mdape": statistics.fmean(statistics.median(values) for values in by_source.values()),
        "signed_bias": statistics.fmean(float(row[10]) for row in comparable),
    }


def raw_typology_rows(old_values: list[list[Any]], rerun_cases: set[str]) -> list[list[Any]]:
    body = [list(row[:31]) for row in old_values[4:] if row and row[0] and str(row[0]) not in rerun_cases]
    mass_fields = [
        "floor_concrete_mass_kg", "floor_rebar_mass_kg", "floor_structural_steel_mass_kg",
        "floor_timber_mass_kg", "floor_pt_mass_kg", "floor_screed_mass_kg",
        "primary_beam_concrete_mass_kg", "primary_beam_rebar_mass_kg", "primary_beam_structural_steel_mass_kg",
        "primary_beam_timber_mass_kg", "secondary_beam_structural_steel_mass_kg", "secondary_beam_timber_mass_kg",
        "column_concrete_mass_kg", "column_rebar_mass_kg", "column_structural_steel_mass_kg", "column_timber_mass_kg",
        "total_concrete_mass_kg", "total_rebar_mass_kg", "total_structural_steel_mass_kg", "total_timber_mass_kg",
        "total_screed_mass_kg", "total_pt_mass_kg", "total_material_mass_kg",
    ]
    for case in sorted(rerun_cases):
        path = RERUN_ROOT / case / "summary_assemblies_ranked_mass.csv"
        for typology, (row, count, ranks) in selected_by_typology(path).items():
            body.append([
                case, typology, row.get("assembly_family"), row.get("floor_variant"),
                number(row.get("rank")), count, ranks,
                number(row.get("normalization_area_m2") or row.get("gfa_m2")),
                *[number(row.get(field)) or 0.0 for field in mass_fields],
            ])
    body.sort(key=lambda row: (str(row[0]), number(row[4]) or math.inf, str(row[1])))
    return body


def replace_current_labels(workbook: Any) -> None:
    for sheet_name in [
        "V4 README", "Project Summary", "Concrete", "Rebar", "Structural Steel", "PT Tendon",
        "Timber", "Metal Deck", "Screed Topping", "Other", "All Materials", "V4 Stratified",
        "Typology Crosswalk", "V3 Typology Masses", "Reconciliation Working Table", "Normalization Audit",
        "Boundary Reconciliation", "Reinforcement Diagnostics", "Unresolved Holdouts", "Before vs After",
        "Case Inventory", "Case Reconciliation",
    ]:
        ws = workbook.worksheets.get_item(sheet_name)
        used = ws.get_used_range()
        values = used.values
        changed = False
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                if isinstance(value, str):
                    replacement = value.replace("V4.1", "V5").replace("V4 ", "V5 ").replace("V3", "V5")
                    if replacement != value:
                        values[r][c] = replacement
                        changed = True
        if changed:
            used.values = values


def repair_normalization_evidence(workbook: Any) -> None:
    """Preserve source-workbook divisor evidence as text, not Excel formulas.

    In V4.1 several audit descriptions began with ``=``.  Excel consequently
    parsed the descriptions as formulas, producing inherited #NAME? cells.
    These replacements are literal transcriptions of that formula evidence.
    """
    workbook.worksheets.get_item("Normalization Audit").get_range("E5:E21").values = [
        ["n/a - column D is empty"],
        ["599.915*2400/12/1000; 164.65+201.827; 156+502"],
        ["C / 6"],
        ["SUM(D6,D7,D8,D14)"],
        ["C3 / 2"],
        ["C5 / 5; C11 / 10"],
        ["C / 5"],
        ["C5 / 3"],
        ["C9 / 8"],
        ["C / 12"],
        ["C5 / 12"],
        ["C / 5"],
        ["C / 3"],
        ["C / 5"],
        ["targets are project totals in the control NOTES"],
        ["Table S2 masses are project totals"],
        ["319 / 3; 172 / 4 — the divisor is the storey count, so C is a bay total over all storeys"],
    ]


def write_matrix(ws: Any, start_row: int, start_col: str, rows: list[list[Any]], cols: int) -> None:
    if not rows:
        return
    end_row = start_row + len(rows) - 1
    end_col = chr(ord(start_col) + cols - 1) if cols <= 26 else "AE"
    ws.get_range(f"{start_col}{start_row}:{end_col}{end_row}").values = [
        list(row[:cols]) + [None] * max(0, cols - len(row)) for row in rows
    ]


def apply_long_sheet(ws: Any, rows: list[list[Any]]) -> None:
    last = 4 + len(rows)
    ws.get_range("A5:Y2000").clear()
    write_matrix(ws, 5, "A", rows, 25)
    formulas_j, formulas_k, formulas_l, formulas_n = [], [], [], []
    for excel_row, row in enumerate(rows, start=5):
        is_scored = row[19] == COMPARABLE and number(row[7]) not in (None, 0.0)
        formulas_j.append([f"=I{excel_row}-H{excel_row}" if is_scored else None])
        formulas_k.append([f"=J{excel_row}/H{excel_row}" if is_scored else None])
        formulas_l.append([f"=ABS(K{excel_row})" if is_scored else None])
        formulas_n.append([f"=IFERROR(I{excel_row}/H{excel_row}*M{excel_row},\"\")" if is_scored else None])
    ws.get_range(f"J5:J{last}").formulas = formulas_j
    ws.get_range(f"K5:K{last}").formulas = formulas_k
    ws.get_range(f"L5:L{last}").formulas = formulas_l
    ws.get_range(f"N5:N{last}").formulas = formulas_n


def rebuild_project_summary(ws: Any, long_rows: list[list[Any]]) -> None:
    old = ws.get_range("A5:R150").values
    by_project: dict[tuple[str, str], list[list[Any]]] = defaultdict(list)
    for row in long_rows:
        if row[0] and row[1]:
            by_project[(str(row[0]), str(row[1]))].append(row)
    new_rows: list[list[Any]] = []
    for old_row in old:
        if not old_row or not old_row[0] or not old_row[1]:
            continue
        key = (str(old_row[0]), str(old_row[1]))
        members = by_project.get(key, [])
        scored = [row for row in members if row[19] == COMPARABLE and number(row[7]) is not None]
        mapped = next((row for row in scored if row[20]), next((row for row in members if row[20]), None))
        row = list(old_row[:18]) + [None] * max(0, 18 - len(old_row))
        row[4] = row[4]
        if mapped:
            row[5], row[6], row[7] = mapped[20], mapped[21], mapped[22]
        if scored:
            row[11] = sum(float(item[7]) for item in scored)
            row[12] = sum(float(item[8]) for item in scored)
            row[13] = (row[12] - row[11]) / row[11] if row[11] else None
            row[14] = abs(row[13]) if row[13] is not None else None
        row[15] = len(scored)
        row[16] = len(members) - len(scored)
        new_rows.append(row[:18])
    ws.get_range("A5:R150").clear()
    write_matrix(ws, 5, "A", new_rows, 18)


def rebuild_stratified(ws: Any, strata: list[list[Any]]) -> None:
    ws.get_range("A5:K500").clear()
    write_matrix(ws, 5, "A", strata, 11)


def rebuild_before_after(ws: Any, v4: dict[str, Any], v5: dict[str, Any], rows: list[list[Any]]) -> None:
    ws.get_range("A1:E200").clear()
    table = [
        ["V4.1 vs V5 — raw uncalibrated analytical validation", None, None, None, None],
        ["Same frozen reconciliation and comparable population; no calibration.", None, None, None, None],
        [],
        ["Metric", "V4.1", "V5", "Change", "Note"],
        ["Comparable comparisons", v4["comparisons"], v5["comparisons"], v5["comparisons"] - v4["comparisons"], "same population target"],
        ["Observation-weighted MdAPE", v4["observation_weighted_mdape"], v5["observation_weighted_mdape"], v5["observation_weighted_mdape"] - v4["observation_weighted_mdape"], "median APE over rows"],
        ["Case-balanced MdAPE", v4["case_balanced_mdape"], v5["case_balanced_mdape"], v5["case_balanced_mdape"] - v4["case_balanced_mdape"], "mean of within-case medians; each case equal"],
        ["Source-balanced MdAPE", v4["source_balanced_mdape"], v5["source_balanced_mdape"], v5["source_balanced_mdape"] - v4["source_balanced_mdape"], "mean of within-source medians; each source equal"],
        ["Signed bias", v4["signed_bias"], v5["signed_bias"], v5["signed_bias"] - v4["signed_bias"], "mean signed error"],
        [],
        ["Material", "n", "V4.1 MdAPE", "V5 MdAPE", "V5 bias"],
    ]
    for material in sorted({str(row[6]) for row in rows if row[19] == COMPARABLE}):
        members = [row for row in rows if row[19] == COMPARABLE and str(row[6]) == material]
        table.append([material, len(members), None, statistics.median(float(row[11]) for row in members), statistics.fmean(float(row[10]) for row in members)])
    write_matrix(ws, 1, "A", table, 5)


def update_workbook(base: Path, destination: Path, updated_rows: list[list[Any]], v4_rows: list[list[Any]], audit: dict[str, Any]) -> None:
    workbook = SpreadsheetFile.import_xlsx(Blob.load(str(base)))
    replace_current_labels(workbook)
    repair_normalization_evidence(workbook)

    all_ws = workbook.worksheets.get_item("All Materials")
    apply_long_sheet(all_ws, updated_rows)
    keyed = {row_key(row): row for row in updated_rows if row[0] and row[2]}
    for name in ["Concrete", "Rebar", "Structural Steel", "PT Tendon", "Timber", "Metal Deck", "Screed Topping", "Other"]:
        ws = workbook.worksheets.get_item(name)
        old = ws.get_range("A5:Y1000").values
        rows: list[list[Any]] = []
        for row in old:
            padded = list(row[:25]) + [None] * max(0, 25 - len(row))
            if padded[0] and padded[2]:
                rows.append(keyed.get(row_key(padded), padded))
            elif padded[0]:
                rows.append(padded)
        apply_long_sheet(ws, rows)

    rebuild_project_summary(workbook.worksheets.get_item("Project Summary"), updated_rows)
    rebuild_stratified(workbook.worksheets.get_item("V4 Stratified"), metric_rows(updated_rows))

    rerun_cases = {path.parent.name for path in RERUN_ROOT.glob("*/summary_assemblies_ranked_mass.csv")}
    raw_ws = workbook.worksheets.get_item("V3 Typology Masses")
    old_raw = raw_ws.get_range("A1:AE2000").values
    raw_rows = raw_typology_rows(old_raw, rerun_cases)
    raw_ws.get_range("A5:AE2200").clear()
    write_matrix(raw_ws, 5, "A", raw_rows, 31)

    rebuild_before_after(
        workbook.worksheets.get_item("Before vs After"),
        headline(v4_rows), headline(updated_rows), updated_rows,
    )

    readme = workbook.worksheets.get_item("V4 README")
    v5 = headline(updated_rows)
    readme.get_range("A1:B20").values = [
        ["V5 RAW ANALYTICAL VALIDATION", None],
        ["V4.1 reconciliation rules preserved; V5 analytical predictions repopulated.", None],
        [None, None],
        ["Comparable comparisons", v5["comparisons"]],
        ["Observation-weighted MdAPE", v5["observation_weighted_mdape"]],
        ["Case-balanced MdAPE", v5["case_balanced_mdape"]],
        ["Source-balanced MdAPE", v5["source_balanced_mdape"]],
        ["Signed bias", v5["signed_bias"]],
        ["Cases", v5["cases"]],
        ["Sources", v5["sources"]],
        ["Calibration applied", "NO"],
        ["Rerun scope", "47/47 EC2-flat-plate-capable frozen cases"],
        ["Prediction rows changed", audit["prediction_rows_changed"]],
        ["Missing V5 typologies", len(audit["missing_typologies"])],
        ["Reference reconciliation", "UNCHANGED FROM V4.1"],
        ["Analytical revision", "V5"],
        [None, None], [None, None], [None, None], [None, None],
    ]

    workbook.worksheets.get_item("V4 README").name = "V5 README"
    workbook.worksheets.get_item("V4 Stratified").name = "V5 Stratified"
    workbook.worksheets.get_item("V3 Typology Masses").name = "V5 Typology Masses"
    SpreadsheetFile.export_xlsx(workbook).save(str(destination))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = V4_DIR / "Calibration_Industry_V4_1.xlsx"
    probe = SpreadsheetFile.import_xlsx(Blob.load(str(base)))
    values = probe.worksheets.get_item("All Materials").get_range("A5:Y1006").values
    v4_rows = [list(row[:25]) for row in values if row and row[0]]
    updated, audit = update_long_rows(v4_rows)
    if audit["missing_typologies"]:
        raise ValueError(f"V5 typology unavailable for {audit['missing_typologies']}")
    if headline(updated)["comparisons"] != 415:
        raise ValueError(f"Expected 415 comparable rows, found {headline(updated)['comparisons']}")

    destinations = []
    for stem in ("Calibration_Industry", "Calibration_Complete"):
        source = V4_DIR / f"{stem}_V4_1.xlsx"
        destination = OUT / f"{stem}_V5.xlsx"
        update_workbook(source, destination, updated, v4_rows, audit)
        destinations.append(destination)

    csv_path = OUT / "V5_validation_comparisons.csv"
    headers = [
        "source", "project_option", "case", "structural_typology", "component", "component_class",
        "material", "reference_qty_t", "v5_qty_t", "difference_t", "signed_error", "absolute_pct_error",
        "reference_kg_m2", "v5_kg_m2", "units", "reference_basis", "normalization_applied",
        "small_denominator_flag", "boundary_aggregation_note", "grade_status", "v5_source_file",
        "v5_assembly_id", "rank", "edca_output_fields", "reference_provenance",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(updated)

    result = {
        "v4_1": headline(v4_rows),
        "v5": headline(updated),
        "audit": audit,
        "outputs": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in destinations + [csv_path]},
    }
    (OUT / "workbook_build_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
