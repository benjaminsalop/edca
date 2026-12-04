"""Final Calibration_Industry_V5_1_Raw_Complete.xlsx.

Order of evidence for every reference row:
  1. the case's own V5.1 raw_runs output (tier A frozen typology, tier B
     component-boundary recovery) — a normal V5.1 analytical prediction;
  2. previous raw analytical output (V5, then V4.1);
  3. the historical industry_calibration table;
  4. genuinely unavailable.
A historical value is never used where a current V5.1 value exists.
"""
from __future__ import annotations

import csv, hashlib, importlib.util, json, re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
OUT = ROOT / "outputs/validation_v5_1_workbook"
COMPLETE = OUT / "Calibration_Industry_V5_1_Raw_Complete.xlsx"

_spec = importlib.util.spec_from_file_location("raw_builder", ROOT / "scripts/build_v5_1_raw_workbooks.py")
raw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(raw)

PRIOR = "PRIOR_RAW_ANALYTICAL_CARRYFORWARD"
HIST = "HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD"
NOT_CARRIED = "HISTORICAL_ROW_NOT_CARRIED_ZERO_QUANTITY"
RECOVERY_FILL = PatternFill("solid", fgColor="E2EFDA")   # V5.1 raw_runs recovery
HIST_FILL = PatternFill("solid", fgColor="FCE4D6")       # historical / prior carryforward
LONG_SHEETS = ["Concrete", "Reinforcement", "Structural Steel", "Timber", "PT", "Screed Topping",
               "Metal Deck", "Other", "All Materials", "Row Results"]

EXTRA = ["Included in V5.1 raw metrics?", "Selection tier", "Prediction status", "Prediction version",
         "Prediction source file", "Carried assembly ID", "Carried rank", "Carried reference (t)",
         "Carried prediction (t)", "Bundle calculation", "Case directory inspected", "Files inspected",
         "Assemblies inspected", "Match basis", "Reason V5.1 is blank", "Carryforward reason"]

CATEGORY = {
    "reference_scope_not_sized": "out of scope",
    "whole_building_including_foundations_not_gravity_boundary": "out of scope",
    "overlapping_or_merged_total_not_independent": "reference not independent",
    "constituent_of_scored_boundary_bundle": "reference not independent",
    "duplicate_prediction_boundary": "reference not independent",
    "superseded_source_boundary_reconstruction": "reference superseded by reviewed boundary",
    "superseded_floor_wall_merged_reference": "reference superseded by reviewed boundary",
    "bay_total_reference_normalization_requires_manual_confirmation": "reference quantity unavailable",
    "reference_quantity_missing": "reference quantity unavailable",
    "zero_reference_not_ape_denominator": "reference quantity unavailable",
    "reference_boundary_unresolved": "reference quantity unavailable",
    "analytical_coverage_no_equivalent_ranked_assembly": "analytical coverage gap",
    "analytical_quantity_missing": "analytical coverage gap",
    "analytical_nonpositive_required_material": "analytical coverage gap",
    "leakage_excluded_rc_punching_domain": "validation-independence exclusion",
    "leakage_excluded_steel_column_selection": "validation-independence exclusion",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def norm(text: Any, material: Any = None) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if material:
        value = re.sub(r"\s+[—-]\s+" + re.escape(str(material)) + r"$", "", value, flags=re.I)
    return value.casefold()


def prior_pool(path: Path) -> dict[tuple, tuple[int, list[Any]]]:
    book = load_workbook(path, data_only=True, read_only=True)
    index = {}
    for excel_row, row in enumerate(book["All Materials"].iter_rows(min_row=5, values_only=True), start=5):
        row = (list(row) + [None] * 25)[:25]
        if row[0] and row[2]:
            index[(str(row[0]), str(row[2]), str(row[4]), str(row[5]), str(row[6]), str(row[24]))] = (excel_row, row)
    book.close()
    return index


LEGACY_WORKBOOK = "inputs/reference_workbooks/Calibration_Industry.xlsx"
LEGACY_SHEET = "All Materials"
LEGACY_MIRROR = ("outputs/validation_v5/Calibration_Industry_V5.xlsx", "HIST — V2 Legacy Predictions")


def legacy_pool(path: Path, sheet: str, first: int = 1) -> list[list[Any]]:
    """Historical industry_calibration rows, each tagged with its own cell."""
    book = load_workbook(path, data_only=True, read_only=True)
    rows = [(list(r) + [None] * 16)[:16] + [index]
            for index, r in enumerate(book[sheet].iter_rows(min_row=first, values_only=True), start=first)]
    book.close()
    return [r for r in rows if r[0] and r[2] and str(r[2]) != "Author" and number(r[6]) is not None]


def main() -> None:
    corrected = json.loads((OUT / "_corrected_population.json").read_text())
    observations = corrected["observations"]
    result = corrected["metrics"]
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    source_rows = {r["observation_id"]: r["source_row"] for r in ledger["records"]}

    priors = [("V5 raw analytical", "outputs/validation_v5/Calibration_Industry_V5.xlsx"),
              ("V4.1 raw analytical", "outputs/validation_v4_1/Calibration_Industry_V4_1.xlsx")]
    prior_indexes = [(version, name, prior_pool(ROOT / name)) for version, name in priors]
    legacy = legacy_pool(ROOT / LEGACY_WORKBOOK, LEGACY_SHEET)
    # The V5 workbook's HIST sheet is a copy of this table; confirm it agrees
    # before using the original as the provenance of record.
    mirror = legacy_pool(ROOT / LEGACY_MIRROR[0], LEGACY_MIRROR[1], 5)
    key = lambda r: (str(r[0]).strip(), str(r[1]).strip(), str(r[2]), str(r[3]), str(r[4]))
    mirrored = {key(r): r for r in mirror}
    disagreements = [key(r) for r in legacy if key(r) not in mirrored or mirrored[key(r)][6] != r[6]]
    if disagreements:
        raise ValueError(f"Historical table disagrees with its V5 copy: {disagreements[:5]}")
    legacy_keys = lambda h: [(norm(h[2]), norm(h[0]), norm(h[1]), norm(h[3]), norm(h[4])),
                             (norm(h[2]), norm(h[0]), norm(h[1]), norm(h[3])),
                             (norm(h[2]), norm(h[0]), norm(h[1]))]
    legacy_tables = [defaultdict(list) for _ in range(3)]
    for row in legacy:
        for level, key in enumerate(legacy_keys(row)):
            legacy_tables[level][key].append(row)
    basis_names = ["source+project+component+material+class", "source+project+component+material",
                   "source+project+component (unique on both sides)"]

    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    blanks = [r for r in observations if r["prediction_t"] is None]
    for record in blanks:
        groups[(norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]))].append(record)

    audit = []
    for record in observations:
        record["exclusion_category"] = "" if record["scored"] else CATEGORY.get(record["status"], record["status"])
        record["reason"] = record["status"]
        record["zeitz_pt_carryforward"] = False
        record["carried"] = None
        if record["prediction_t"] is not None:
            continue

        entry = None
        for version, name, index in prior_indexes:
            found = index.get(tuple(str(source_rows[record["observation_id"]][i]) for i in (0, 2, 4, 5, 6, 24)))
            value = number(found[1][8]) if found else None
            if value is not None:
                entry = dict(status=PRIOR, version=version, file=name,
                             row_reference=f"{name}·All Materials!A{found[0]}",
                             assembly_id=found[1][21], rank=found[1][22], reference_t=number(found[1][7]),
                             value=value, fields=found[1][23], factor=None, adjusted=None,
                             basis="source+case+component+class+material+reference provenance")
                break
        if entry is None:
            keys = [(norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]),
                     norm(record["material"]), norm(record["component_class"])),
                    (norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]),
                     norm(record["material"])),
                    (norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]))]
            for level, key in enumerate(keys):
                hits = legacy_tables[level].get(key, [])
                if len(hits) != 1:
                    continue
                if level == 2 and len(groups[keys[2]]) != 1:
                    break
                row = hits[0]
                entry = dict(status=HIST, version="historical industry_calibration",
                             file=LEGACY_WORKBOOK,
                             row_reference=f"Calibration_Industry.xlsx·{LEGACY_SHEET}!A{row[16]}",
                             historical_project=row[0], historical_component=row[1], historical_system=row[4],
                             assembly_id=None, rank=None, reference_t=number(row[5]), value=number(row[6]),
                             fields=row[12], factor=number(row[7]), adjusted=number(row[8]), basis=basis_names[level])
                break
        if entry is None or entry["value"] is None:
            continue
        published = entry["value"]
        if published <= 0:
            entry["status"], entry["value"] = NOT_CARRIED, None
        record["carried"] = entry
        audit.append({
            "observation_id": record["observation_id"], "source": record["source"], "case_id": record["case_id"],
            "project": record["project"], "component": record["component"], "material": record["material"],
            "component_class": record["component_class"], "v5_1_reference_t": record["reference_t"],
            "v5_1_prediction_t": "", "reason_v5_1_blank": record["status"],
            "case_directory_inspected": record["case_directory"], "files_inspected": record["case_files_inspected"],
            "assemblies_inspected": record["case_assembly_count"],
            "prediction_status": entry["status"], "prediction_version": entry["version"],
            "prediction_source_file": entry["file"], "historical_row_reference": entry["row_reference"],
            "carried_assembly_id": entry["assembly_id"], "carried_rank": entry["rank"],
            "carried_reference_t": entry["reference_t"], "carried_prediction_t": entry["value"],
            "quantity_as_published": published, "carried_boundary_fields": entry["fields"],
            "historical_factor": entry["factor"], "historical_adjusted_t": entry["adjusted"],
            "historical_project": entry.get("historical_project", ""),
            "historical_component": entry.get("historical_component", ""),
            "historical_system": entry.get("historical_system", ""),
            "match_basis": entry["basis"], "included_in_v5_1_raw_metrics": "NO",
            "carryforward_reason": ("V5.1 analytical quantity unavailable in this case's raw_runs outputs; prior row retained for continuity"
                                    if entry["status"] != NOT_CARRIED else
                                    "Prior row exists but its quantity is zero; a zero is never inserted for missing analytical coverage"),
        })

    raw.write_csv(OUT / "V5_1_HISTORICAL_CARRYFORWARD_AUDIT.csv", audit, list(audit[0]))

    # ---- workbook ---------------------------------------------------------
    data = dict(observations=observations, candidates=corrected["candidates"],
                zeitz_evidence=corrected["zeitz_evidence"],
                metrics=dict(
                    runs={"frozen_cases": 134, "completed": 134, "with_ranked_assemblies": 129,
                          "coverage_only": 5, "execution_failures": 0},
                    total_reference_rows=result["total_reference_rows"],
                    comparable_scored=result["corrected_scored"], scored_cases=result["scored_cases"],
                    scored_sources=result["scored_sources"], zeitz_pt_carryforward_rows=0,
                    generated_utc=result["generated_utc"],
                    primary_metrics_including_zeitz_carryforward=result["corrected_metrics"],
                    sensitivity_metrics_excluding_zeitz_carryforward=result["corrected_metrics"],
                    pre_run_freeze_sha256=sha(V51 / "PRE_RUN_FREEZE.json"),
                    reference_ledger_sha256=sha(V51 / "FROZEN_REFERENCE_LEDGER.json"),
                    reconstructed_run_manifest_sha256=sha(OUT / "RECONSTRUCTED_RUN_MANIFEST.json")))
    raw.SCORED = {"comparable"}
    raw.build_workbook(data, COMPLETE, "complete — corrected from raw_runs")

    wb = load_workbook(COMPLETE)
    by_id = {r["observation_id"]: r for r in observations}
    start = len(raw.ROW_HEADERS) + 1
    for name in LONG_SHEETS:
        ws = wb[name]
        for offset, header in enumerate(EXTRA):
            cell = ws.cell(row=4, column=start + offset, value=header)
            cell.fill, cell.font = raw.HEAD, raw.HEADFONT
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for row in range(5, ws.max_row + 1):
            observation_id = ws.cell(row=row, column=26).value
            if not observation_id:
                continue
            record = by_id[str(observation_id)]
            carried = record["carried"]
            values = [record["included_in_metrics"], record["selection_tier"],
                      (carried["status"] if carried else
                       ("V5.1 RAW ANALYTICAL PREDICTION" if record["prediction_t"] is not None else
                        "NO V5.1 ANALYTICAL QUANTITY; NO PRIOR ROW")),
                      carried["version"] if carried else ("V5.1" if record["prediction_t"] is not None else ""),
                      carried["file"] if carried else record["output_file"],
                      carried["assembly_id"] if carried else "", carried["rank"] if carried else "",
                      carried["reference_t"] if carried else "", carried["value"] if carried else "",
                      record["bundle_calculation"], record["case_directory"], record["case_files_inspected"],
                      record["case_assembly_count"], carried["basis"] if carried else "",
                      "" if record["scored"] else record["status"],
                      carried["carryforward_reason"] if carried and "carryforward_reason" in carried else
                      (next((a["carryforward_reason"] for a in audit if a["observation_id"] == str(observation_id)), "") if carried else "")]
            for offset, value in enumerate(values):
                ws.cell(row=row, column=start + offset, value=value)
            for offset in (7, 8):
                ws.cell(row=row, column=start + offset).number_format = raw.NUM
            if record["selection_tier"] == "B":
                for column in range(1, start + len(EXTRA)):
                    ws.cell(row=row, column=column).fill = RECOVERY_FILL
            elif carried:
                for column in range(start + 1, start + len(EXTRA)):
                    ws.cell(row=row, column=column).fill = HIST_FILL
        for offset, width in enumerate([16, 12, 46, 26, 62, 14, 10, 18, 20, 56, 46, 12, 12, 46, 44, 90]):
            ws.column_dimensions[get_column_letter(start + offset)].width = width
        ws.auto_filter.ref = f"A4:{get_column_letter(start + len(EXTRA) - 1)}4"

    # ---- raw_runs inspection ledger ---------------------------------------
    ws = raw.sheet(wb, "raw_runs Inspection", "raw_runs inspection ledger",
                   "Every reference row, with the case directory that was opened and searched before it was classified. "
                   "Nothing is called missing on the authority of the ledger, the crosswalk, the workbook or the run manifest.",
                   ["Observation ID", "Source", "Case ID", "Case directory", "Files inspected",
                    "Assemblies inspected", "Fields searched", "V5.1 analytical quantity found?", "Selection tier",
                    "Corrected status"])
    raw.fill(ws, [[i["observation_id"], by_id[i["observation_id"]]["source"], i["case_id"], i["case_directory"],
                   i["files_inspected"], i["assemblies_inspected"], i["fields_searched"],
                   "YES" if i["analytical_quantity_found"] else "NO", i["selection_tier"],
                   by_id[i["observation_id"]]["status"]]
                  for i in sorted(corrected["inspection"], key=lambda i: (i["case_id"], i["observation_id"]))])
    raw.widths(ws, {"A": 26, "B": 14, "C": 30, "D": 50, "E": 14, "F": 16, "G": 60, "H": 26, "I": 12, "J": 46})

    # ---- V5 → V5.1 reconciliation -----------------------------------------
    reconciliation = list(csv.DictReader((OUT / "V5_1_V5_COMPARISON_RECONCILIATION.csv").open(encoding="utf-8-sig")))
    ws = raw.sheet(wb, "V5 to V5.1 Reconciliation", "Reconciliation of the previous 415 comparisons",
                   "Every previous V5 comparison, matched to its corrected V5.1 outcome. No comparison is dropped silently.",
                   [h.replace("_", " ").title() for h in reconciliation[0]])
    raw.fill(ws, [[r[k] for k in reconciliation[0]] for r in reconciliation])
    raw.widths(ws, {"A": 46, "B": 26, "C": 40, "D": 16, "E": 16, "F": 16, "G": 26, "H": 20, "I": 60,
                    "J": 14, "K": 10, "L": 46, "M": 16, "N": 42, "O": 42, "P": 120})

    # ---- carryforward sheet -----------------------------------------------
    order = list(audit[0])
    ws = raw.sheet(wb, "Historical Carryforwards", "Prior-version and historical carryforwards",
                   "Used only where the case's own raw_runs outputs carry no V5.1 analytical quantity. None enters the V5.1 metrics.",
                   [h.replace("_", " ").title() for h in order])
    raw.fill(ws, [[a[k] for k in order] for a in sorted(audit, key=lambda a: (str(a["source"]), str(a["case_id"])))])
    raw.widths(ws, {"A": 26, "B": 14, "C": 28, "D": 42, "E": 38, "F": 16, "G": 18, "H": 16, "I": 14, "J": 44,
                    "K": 50, "L": 12, "M": 14, "N": 46, "O": 28, "P": 56, "Q": 56, "R": 14, "S": 10, "T": 18,
                    "U": 18, "V": 18, "W": 40, "X": 12, "Y": 18, "Z": 52, "AA": 22, "AB": 90})

    # ---- dedicated Zeitz / Hafez historical audit -------------------------
    all_groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in observations:
        all_groups[(norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]))].append(record)
    landed = {a["historical_row_reference"]: a for a in audit if a["prediction_status"] == HIST}
    focus = []
    for row in legacy:
        if str(row[2]) not in ("Zeitz", "Hafez"):
            continue
        reference = f"Calibration_Industry.xlsx·{LEGACY_SHEET}!A{row[16]}"
        matched = all_groups.get((norm(row[2]), norm(row[0]), norm(row[1])), [])
        entry = landed.get(reference)
        if entry:
            disposition = "CARRIED — populated in this workbook as HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD"
        elif any(m["prediction_t"] is not None for m in matched):
            disposition = "NOT CARRIED — the matched V5.1 row has a current V5.1 analytical prediction, which is never displaced"
        elif any(m["observation_id"] in {a["observation_id"] for a in audit} for m in matched):
            disposition = "NOT CARRIED — the matched V5.1 row already carries a higher-priority prior raw analytical quantity"
        elif not matched:
            disposition = "NOT CARRIED — no single V5.1 reference row corresponds to this historical row"
        else:
            disposition = "NOT CARRIED — historical row could not be matched to exactly one V5.1 reference row"
        focus.append({
            "historical_workbook": LEGACY_WORKBOOK, "historical_sheet": LEGACY_SHEET,
            "historical_cell": f"A{row[16]}", "provenance": reference,
            "source": row[2], "historical_project": row[0], "system_or_component_class": row[4],
            "historical_component": str(row[1]).replace("\n", " "), "material": row[3],
            "reference_quantity_t": number(row[5]), "historical_analytical_edca_t": number(row[6]),
            "historical_factor": number(row[7]), "historical_adjusted_t": number(row[8]),
            "calibration_group": row[12], "factor_status": row[13],
            "v5_1_case": entry["case_id"] if entry else (matched[0]["case_id"] if matched else ""),
            "v5_1_observation_id": entry["observation_id"] if entry else "",
            "v5_1_reference_t": entry["v5_1_reference_t"] if entry else (matched[0]["reference_t"] if matched else ""),
            "v5_1_status": entry["reason_v5_1_blank"] if entry else (matched[0]["status"] if matched else ""),
            "prediction_status": HIST if entry else "",
            "normalization_boundary_note": (
                "Historical row carries its own published reference boundary and normalization; "
                "it is preserved unchanged and is never compared against the V5.1 reference."),
            "included_in_v5_1_raw_metrics": "NO",
            "disposition": disposition,
        })
    raw.write_csv(OUT / "V5_1_ZEITZ_HAFEZ_HISTORICAL_AUDIT.csv", focus, list(focus[0]))
    ws = raw.sheet(wb, "Zeitz & Hafez Historical", "Zeitz and Hafez historical industry_calibration rows",
                   "Every Zeitz and Hafez row in the historical Calibration_Industry workbook, with its exact cell and its "
                   "disposition in V5.1. Continuity and reporting only — none of these enters the 415-observation raw metrics.",
                   [h.replace("_", " ").title() for h in focus[0]])
    raw.fill(ws, [[f[k] for k in focus[0]] for f in sorted(focus, key=lambda f: (str(f["source"]), str(f["historical_project"]), str(f["historical_component"])))])
    for index in range(5, 5 + len(focus)):
        for column in ("J", "K", "M", "Q"):
            ws[f"{column}{index}"].number_format = raw.NUM
        for column in range(1, len(focus[0]) + 1):
            ws.cell(row=index, column=column).fill = HIST_FILL
    raw.widths(ws, {"A": 46, "B": 16, "C": 12, "D": 62, "E": 10, "F": 58, "G": 18, "H": 34, "I": 12, "J": 18,
                    "K": 24, "L": 14, "M": 22, "N": 30, "O": 18, "P": 26, "Q": 26, "R": 18, "S": 44, "T": 22,
                    "U": 80, "V": 22, "W": 90})

    readme = wb["V5.1 README"]
    row = readme.max_row + 2
    carried_rows = [a for a in audit if a["prediction_status"] in (PRIOR, HIST)]
    lines = [
        ("CORRECTED FROM raw_runs — EXHAUSTIVE OUTPUT RECOVERY", None),
        ("Every reference row's own case directory opened and searched", result["rows_with_case_directory_inspected"]),
        ("Blank rows re-audited against their actual case outputs", result["blank_rows_reviewed"]),
        ("Case directories opened", result["case_directories_opened"]),
        ("Previous (frozen) scored population", result["frozen_scored"]),
        ("Corrected scored population", result["corrected_scored"]),
        ("Frozen predictions changed", result["frozen_predictions_changed"]),
        ("Newly scored from raw_runs (tier B)", result["newly_scored"]),
        ("Predictions populated but still excluded", result["predictions_populated_but_excluded"]),
        ("Prior/historical carryforwards used", len(carried_rows)),
        ("Selection tier A", "eligible assembly with the exact frozen floor/beam/column tuple; minimum production rank, assembly ID tie-break"),
        ("Selection tier B", "component-boundary recovery: the case's floor system for a floor quantity, the material named by the requested field for a beam or column quantity; whole-assembly totals still need the whole tuple"),
        ("Never used in selection", "reference quantity, residual, APE, embodied carbon, calibration factor, case name"),
        ("Calibration applied", "NO"),
        (None, None),
        ("HISTORICAL CARRYFORWARDS (continuity only, never in the metrics)", None),
        ("Provenance of record", "inputs/reference_workbooks/Calibration_Industry.xlsx · All Materials, by cell"),
        ("Zeitz historical rows recovered", sum(1 for f in focus if f["source"] == "Zeitz" and f["prediction_status"] == HIST)),
        ("Hafez historical rows recovered", sum(1 for f in focus if f["source"] == "Hafez" and f["prediction_status"] == HIST)),
        ("Zeitz/Hafez historical rows audited in full", len(focus)),
        ("Rule", "a historical value never displaces a current V5.1 analytical prediction, and zero-valued historical rows are never written"),
    ]
    for offset, (label, value) in enumerate(lines):
        readme.cell(row=row + offset, column=1, value=label).font = Font(bold=value is None)
        readme.cell(row=row + offset, column=2, value=value)
    wb.save(COMPLETE)

    raw.write_csv(OUT / "V5_1_validation_comparisons_corrected.csv", observations,
                  ["observation_id", "source", "project", "case_id", "component", "component_class", "material",
                   "structural_system", "physical_tuple", "reference_t", "prediction_t", "difference_t",
                   "signed_error", "ape", "status", "exclusion_category", "selection_tier", "prediction_provenance",
                   "included_in_metrics", "output_file", "assembly_id", "rank", "output_fields",
                   "bundle_calculation", "normalization_area_m2", "reference_basis", "transformation",
                   "reference_provenance", "case_directory", "case_files_inspected", "case_assembly_count",
                   "frozen_status", "frozen_prediction_t", "change_vs_frozen", "run_class"])
    raw.write_csv(OUT / "V5_1_validation_exclusions.csv", [r for r in observations if not r["scored"]],
                  ["observation_id", "source", "project", "case_id", "component", "material", "status",
                   "exclusion_category", "prediction_t", "case_directory", "case_files_inspected",
                   "case_assembly_count", "output_fields", "prediction_provenance"])
    (OUT / "V5_1_validation_metrics_corrected.json").write_text(json.dumps(result, indent=2, default=str) + "\n")

    print(json.dumps({"corrected_scored": result["corrected_scored"], "carried": len(carried_rows),
                      "zero_not_carried": len(audit) - len(carried_rows),
                      "workbook": COMPLETE.name, "sha256": sha(COMPLETE)}, indent=2))


if __name__ == "__main__":
    main()
