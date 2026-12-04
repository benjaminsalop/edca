"""Historical-row completion pass over the frozen raw V5.1 workbook.

Carries prior industry_calibration / prior-version analytical rows into the
workbook wherever a V5.1 row is blank and a true corresponding historical row
exists.  Matching is by deterministic identifiers only — never by residual
magnitude or numerical similarity.  Carried values are written into their own
columns so a historical quantity can never be mistaken for, or counted as, a
V5.1 raw analytical prediction.

The frozen baseline Calibration_Industry_V5_1_Raw.xlsx is not touched.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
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
BASELINE = OUT / "Calibration_Industry_V5_1_Raw.xlsx"
COMPLETE = OUT / "Calibration_Industry_V5_1_Raw_Complete.xlsx"

_spec = importlib.util.spec_from_file_location("raw_builder", ROOT / "scripts/build_v5_1_raw_workbooks.py")
raw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(raw)

CARRY = "HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD"
NOT_CARRIED = "HISTORICAL_ROW_NOT_CARRIED_ZERO_QUANTITY"
ZERO_REASON = ("Prior workbook row exists but its quantity is zero. A zero is never inserted for missing "
               "analytical coverage, so the cell is left blank and the historical row is recorded here only.")
REASON = "V5.1 analytical quantity unavailable; prior industry_calibration row retained for workbook continuity"
HIST_FILL = PatternFill("solid", fgColor="FCE4D6")   # historical carryforward
LONG_SHEETS = ["Concrete", "Reinforcement", "Structural Steel", "Timber", "PT", "Screed Topping",
               "Metal Deck", "Other", "All Materials", "Row Results"]

EXTRA = [
    "Included in V5.1 raw metrics?", "Prediction status", "Prediction version", "Prediction source file",
    "Historical assembly ID", "Historical rank", "Historical reference (t)", "Historical carryforward (t)",
    "Historical difference (t)", "Historical signed error", "Historical absolute % error",
    "Historical boundary / fields", "Historical normalization", "Historical reference basis",
    "Match basis", "Reason V5.1 is blank", "Carryforward reason",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def norm(text: Any, material: Any = None) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if material:
        value = re.sub(r"\s+[—-]\s+" + re.escape(str(material)) + r"$", "", value, flags=re.I)
    return value.casefold()


def long_rows(path: Path, sheet: str = "All Materials") -> list[tuple[int, list[Any]]]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    rows = [(index, (list(r) + [None] * 25)[:25])
            for index, r in enumerate(workbook[sheet].iter_rows(min_row=5, values_only=True), start=5)]
    workbook.close()
    return [(index, r) for index, r in rows if r[0] and r[2]]


def hist_rows(path: Path) -> list[list[Any]]:
    """Legacy industry_calibration rows, each tagged with its own sheet row."""
    workbook = load_workbook(path, data_only=True, read_only=True)
    rows = [(list(r) + [None] * 16)[:16] + [index]
            for index, r in enumerate(workbook["HIST — V2 Legacy Predictions"].iter_rows(min_row=5, values_only=True), start=5)]
    workbook.close()
    return [r for r in rows if r[0] and r[2]]  # a real comparison row carries an author


def index_by_keys(items: list[Any], keys) -> list[dict[tuple, list[Any]]]:
    """One dict per key level, most specific first."""
    tables: list[dict[tuple, list[Any]]] = [defaultdict(list) for _ in range(len(keys(items[0])))]
    for item in items:
        for level, key in enumerate(keys(item)):
            tables[level][key].append(item)
    return tables


def resolve(tables, keys, basis_names: list[str]) -> tuple[Any, str] | tuple[None, None]:
    """First key level that is unique on the historical side wins."""
    for level, key in enumerate(keys):
        hits = tables[level].get(key, [])
        if len(hits) == 1:
            return hits[0], basis_names[level]
    return None, None


def main() -> None:
    data = json.loads((OUT / "_comparison_data.json").read_text())
    observations = data["observations"]
    ledger = {r["observation_id"]: r for r in json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())["records"]}
    frozen_metrics = json.loads((OUT / "V5_1_validation_metrics_final.json").read_text())

    blanks = [o for o in observations if o["prediction_t"] is None]

    # ---- historical pools, newest first ------------------------------------
    pools: list[dict[str, Any]] = []
    for version, name in (("V5", "outputs/validation_v5/Calibration_Industry_V5.xlsx"),
                          ("V4.1", "outputs/validation_v4_1/Calibration_Industry_V4_1.xlsx")):
        rows = long_rows(ROOT / name)
        pools.append({"version": version, "file": name, "kind": "long",
                      "index": {(str(r[0]), str(r[2]), str(r[4]), str(r[5]), str(r[6]), str(r[24])): (index, r)
                                for index, r in rows}})
    legacy = hist_rows(ROOT / "outputs/validation_v5/Calibration_Industry_V5.xlsx")
    legacy_keys = lambda h: [
        (norm(h[2]), norm(h[0]), norm(h[1]), norm(h[3]), norm(h[4])),
        (norm(h[2]), norm(h[0]), norm(h[1]), norm(h[3])),
        (norm(h[2]), norm(h[0]), norm(h[1])),
    ]
    legacy_tables = index_by_keys(legacy, legacy_keys)
    legacy_basis = ["source+project+component+material+class",
                    "source+project+component+material",
                    "source+project+component (unique on both sides)"]

    carried: dict[str, dict[str, Any]] = {}
    audit: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []

    ledger_groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in blanks:
        ledger_groups[(norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]))].append(record)

    for record in blanks:
        source_row = ledger[record["observation_id"]]["source_row"]
        entry: dict[str, Any] | None = None

        for pool in pools:
            key = (str(source_row[0]), str(source_row[2]), str(source_row[4]), str(source_row[5]),
                   str(source_row[6]), str(source_row[24]))
            found = pool["index"].get(key)
            excel_row, hit = found if found else (None, None)
            value = number(hit[8]) if hit else None
            if value is not None:
                entry = {
                    "prediction_version": pool["version"], "prediction_source_file": pool["file"],
                    "historical_assembly_id": hit[21], "historical_rank": hit[22],
                    "historical_reference_t": number(hit[7]), "historical_prediction_t": value,
                    "historical_fields": hit[23], "historical_normalization": hit[16],
                    "historical_reference_basis": hit[15],
                    "match_basis": "source+case+component+class+material+reference provenance",
                    "historical_row_reference": f"{pool['file']}·All Materials!A{excel_row}",
                    "historical_calibration_factor": None, "historical_adjusted_t": None,
                }
                break

        if entry is None:
            keys = [(norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]),
                     norm(record["material"]), norm(record["component_class"])),
                    (norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]),
                     norm(record["material"])),
                    (norm(record["source"]), norm(record["project"]), norm(record["component"], record["material"]))]
            hit, basis = resolve(legacy_tables, keys, legacy_basis)
            if hit is not None and basis == legacy_basis[2] and len(ledger_groups[keys[2]]) != 1:
                ambiguous.append({"observation_id": record["observation_id"], "source": record["source"],
                                  "project": record["project"], "component": record["component"],
                                  "reason": "several blank V5.1 rows share this historical row; not matched"})
                hit = None
            value = number(hit[6]) if hit else None
            if value is not None:
                entry = {
                    "prediction_version": "V2 legacy industry_calibration",
                    "prediction_source_file": "outputs/validation_v5/Calibration_Industry_V5.xlsx",
                    "historical_assembly_id": None, "historical_rank": None,
                    "historical_reference_t": number(hit[5]), "historical_prediction_t": value,
                    "historical_fields": hit[12], "historical_normalization": hit[4],
                    "historical_reference_basis": "as published in the legacy industry_calibration table",
                    "match_basis": basis,
                    "historical_row_reference": f"Calibration_Industry_V5.xlsx·HIST — V2 Legacy Predictions!A{hit[16]}",
                    "historical_calibration_factor": number(hit[7]), "historical_adjusted_t": number(hit[8]),
                }

        if entry is None:
            continue
        entry["historical_published_t"] = entry["historical_prediction_t"]
        positive = (entry["historical_prediction_t"] or 0) > 0
        entry.update(prediction_status=CARRY if positive else NOT_CARRIED,
                     carryforward_reason=REASON if positive else ZERO_REASON,
                     included_in_v5_1_raw_metrics="NO")
        if positive:
            carried[record["observation_id"]] = entry
        else:
            entry["historical_prediction_t"] = None
        audit.append({
            "observation_id": record["observation_id"], "source": record["source"], "case_id": record["case_id"],
            "project": record["project"], "component": record["component"], "component_class": record["component_class"],
            "material": record["material"], "structural_typology_v5_1": record["structural_system"],
            "v5_1_reference_t": record["reference_t"], "v5_1_prediction_t": "",
            "reason_v5_1_blank": record["status"], "reason_v5_1_blank_detail": record["reason"],
            "prediction_status": entry["prediction_status"], "prediction_version": entry["prediction_version"],
            "prediction_source_file": entry["prediction_source_file"],
            "historical_row_reference": entry["historical_row_reference"],
            "historical_assembly_id": entry["historical_assembly_id"], "historical_rank": entry["historical_rank"],
            "historical_reference_t": entry["historical_reference_t"],
            "historical_prediction_t": entry["historical_prediction_t"],
            "historical_quantity_as_published": entry["historical_published_t"],
            "historical_calibration_factor": entry["historical_calibration_factor"],
            "historical_adjusted_t": entry["historical_adjusted_t"],
            "historical_boundary_fields": entry["historical_fields"],
            "historical_normalization": entry["historical_normalization"],
            "historical_reference_basis": entry["historical_reference_basis"],
            "reference_matches_v5_1": (
                "" if entry["historical_reference_t"] is None or record["reference_t"] is None else
                "YES" if abs(entry["historical_reference_t"] - record["reference_t"]) <= 1e-9 * max(1.0, abs(record["reference_t"])) else
                "NO — historical row uses its own reference boundary/normalization, preserved as published"),
            "match_basis": entry["match_basis"], "carryforward_reason": entry["carryforward_reason"],
            "included_in_v5_1_raw_metrics": "NO",
        })

    raw.write_csv(OUT / "V5_1_HISTORICAL_CARRYFORWARD_AUDIT.csv", audit, list(audit[0]))

    # ---- build the complete workbook from the frozen builder ---------------
    raw.build_workbook(data, COMPLETE, "complete — historical carryforward pass")
    wb = load_workbook(COMPLETE)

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
            entry = carried.get(str(observation_id))
            scored = ws.cell(row=row, column=15).value in raw.SCORED
            ws.cell(row=row, column=start, value="YES" if scored else "NO")
            if not entry:
                if not scored:
                    ws.cell(row=row, column=start + 1, value="NO V5.1 ANALYTICAL PREDICTION; NO HISTORICAL ROW")
                else:
                    ws.cell(row=row, column=start + 1, value="V5.1 RAW ANALYTICAL PREDICTION")
                ws.cell(row=row, column=start + 15, value="" if scored else ws.cell(row=row, column=15).value)
                continue
            values = [entry["prediction_status"], entry["prediction_version"], entry["prediction_source_file"],
                      entry["historical_assembly_id"], entry["historical_rank"], entry["historical_reference_t"],
                      entry["historical_prediction_t"], None, None, None, entry["historical_fields"],
                      entry["historical_normalization"], entry["historical_reference_basis"], entry["match_basis"],
                      ws.cell(row=row, column=15).value, entry["carryforward_reason"]]
            for offset, value in enumerate(values, start=1):
                ws.cell(row=row, column=start + offset, value=value)
            ref = get_column_letter(start + 6)
            pred = get_column_letter(start + 7)
            if entry["historical_reference_t"]:
                ws.cell(row=row, column=start + 8, value=f"={pred}{row}-{ref}{row}")
                ws.cell(row=row, column=start + 9, value=f"=({pred}{row}-{ref}{row})/{ref}{row}")
                ws.cell(row=row, column=start + 10, value=f"=ABS({get_column_letter(start + 9)}{row})")
                for offset in (9, 10):
                    ws.cell(row=row, column=start + offset).number_format = raw.PCT
            for offset in (6, 7, 8):
                ws.cell(row=row, column=start + offset).number_format = raw.NUM
            for column in range(start + 1, start + len(EXTRA)):
                ws.cell(row=row, column=column).fill = HIST_FILL
        for offset, width in enumerate([16, 46, 26, 62, 16, 12, 18, 20, 18, 16, 18, 40, 34, 40, 52, 44, 90]):
            ws.column_dimensions[get_column_letter(start + offset)].width = width
        ws.auto_filter.ref = f"A4:{get_column_letter(start + len(EXTRA) - 1)}4"

    # ---- dedicated Historical Carryforwards sheet -------------------------
    ws = raw.sheet(wb, "Historical Carryforwards", "Historical carryforwards into V5.1",
                   "Prior industry_calibration / prior-version rows preserved where V5.1 has no analytical quantity. "
                   "Matched by deterministic identifiers only — never by residual magnitude or numerical similarity. "
                   "None of these rows enters the raw V5.1 analytical metrics.",
                   ["Source", "Case ID", "Project / option", "Component", "Component class", "Material",
                    "V5.1 structural typology", "V5.1 reference (t)", "V5.1 prediction (t)", "Reason V5.1 is blank",
                    "Prediction status", "Prediction version", "Prediction source file", "Previous row / sheet",
                    "Historical assembly ID", "Historical rank", "Historical reference (t)", "Carried prediction (t)",
                    "Historical factor", "Historical adjusted (t)", "Boundary / fields", "Normalization",
                    "Reference basis", "Reference matches V5.1?", "Match basis", "Carryforward reason",
                    "Included in V5.1 raw metrics?", "Quantity as published (t)"])
    order = ["source", "case_id", "project", "component", "component_class", "material", "structural_typology_v5_1",
             "v5_1_reference_t", "v5_1_prediction_t", "reason_v5_1_blank", "prediction_status", "prediction_version",
             "prediction_source_file", "historical_row_reference", "historical_assembly_id", "historical_rank",
             "historical_reference_t", "historical_prediction_t", "historical_calibration_factor",
             "historical_adjusted_t", "historical_boundary_fields", "historical_normalization",
             "historical_reference_basis", "reference_matches_v5_1", "match_basis", "carryforward_reason",
             "included_in_v5_1_raw_metrics", "historical_quantity_as_published"]
    body = sorted(audit, key=lambda a: (str(a["source"]), str(a["case_id"]), str(a["material"]), str(a["component"])))
    raw.fill(ws, [[a[k] for k in order] for a in body])
    for index in range(5, 5 + len(body)):
        for column in ("H", "Q", "R", "T"):
            ws[f"{column}{index}"].number_format = raw.NUM
    raw.widths(ws, {"A": 14, "B": 28, "C": 44, "D": 40, "E": 18, "F": 16, "G": 44, "H": 16, "I": 15, "J": 44,
                    "K": 46, "L": 28, "M": 56, "N": 56, "O": 16, "P": 12, "Q": 18, "R": 18, "S": 12, "T": 18,
                    "U": 46, "V": 40, "W": 46, "X": 56, "Y": 52, "Z": 90, "AA": 26, "AB": 24})

    # ---- README additions -------------------------------------------------
    readme = wb["V5.1 README"]
    row = readme.max_row + 2
    lines = [
        ("HISTORICAL-ROW COMPLETION PASS", None),
        ("Purpose", "Workbook completeness and readability only. The raw V5.1 analytical baseline is unchanged."),
        ("Frozen baseline", "Calibration_Industry_V5_1_Raw.xlsx — untouched"),
        ("Blank V5.1 rows reviewed", len(blanks)),
        ("Historical rows carried forward", len(carried)),
        ("Historical rows found but zero-valued (left blank, never zero-filled)", len(audit) - len(carried)),
        ("Carried into V5.1 raw metrics", 0),
        ("Scored V5.1 analytical observations", frozen_metrics["comparable_scored"]),
        ("Raw V5.1 headline metrics", "UNCHANGED — historical carryforwards are excluded from every metric"),
        ("Prediction status of carried rows", CARRY),
        ("Matching", "deterministic identifiers only (source, project/case, component, material, class, reference provenance); never residual magnitude or numerical similarity"),
        ("Presentation", "carried quantities live in their own peach-shaded columns and never populate the V5.1 analytical column"),
        ("Zeitz PT", f"{sum(1 for a in audit if a['case_id'] == 'zeitz_pt' and a['prediction_status'] == CARRY)} row(s) recovered from the legacy industry_calibration table"),
    ]
    for offset, (label, value) in enumerate(lines):
        readme.cell(row=row + offset, column=1, value=label).font = Font(bold=value is None)
        readme.cell(row=row + offset, column=2, value=value)
    wb.save(COMPLETE)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_untouched": BASELINE.name,
        "baseline_sha256": sha(BASELINE),
        "blank_rows_reviewed": len(blanks),
        "carried_forward": len(carried),
        "historical_rows_found": len(audit),
        "zero_quantity_not_carried": len(audit) - len(carried),
        "by_source": dict(Counter(a["source"] for a in audit if a["prediction_status"] == CARRY)),
        "by_version": dict(Counter(a["prediction_version"] for a in audit if a["prediction_status"] == CARRY)),
        "by_match_basis": dict(Counter(a["match_basis"] for a in audit if a["prediction_status"] == CARRY)),
        "zeitz_rows": [a for a in audit if a["source"] == "Zeitz"],
        "still_blank": len(blanks) - len(carried),
        "still_blank_by_reason": dict(Counter(o["status"] for o in blanks if o["observation_id"] not in carried)),
        "ambiguous_not_matched": ambiguous,
        "outputs": {COMPLETE.name: sha(COMPLETE)},
    }
    (OUT / "_historical_carryforward_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("zeitz_rows", "ambiguous_not_matched")}, indent=2, default=str))


if __name__ == "__main__":
    main()
