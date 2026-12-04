"""Explicit reconciliation of the previous V5 comparison population against
the corrected V5.1 population — every comparison accounted for by name."""
from __future__ import annotations

import csv, json
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_v5_1_workbook"
V5 = ROOT / "outputs/validation_v5/Calibration_Industry_V5.xlsx"

FIELDS = ["previous_comparison", "previous_case", "previous_component", "previous_material",
          "previous_reference_t", "previous_prediction_t", "v5_1_case", "v5_1_output_found",
          "v5_1_output_file", "v5_1_assembly_id", "v5_1_rank", "v5_1_component_fields",
          "v5_1_prediction_t", "current_workbook_status", "corrected_status", "reason"]


def main() -> None:
    data = json.loads((OUT / "_corrected_population.json").read_text())
    ledger = json.loads((ROOT / "outputs/validation_v5_1/FROZEN_REFERENCE_LEDGER.json").read_text())
    source_rows = {r["observation_id"]: r["source_row"] for r in ledger["records"]}
    by_key = {}
    for record in data["observations"]:
        row = source_rows[record["observation_id"]]
        by_key[(str(row[0]), str(row[2]), str(row[4]), str(row[5]), str(row[6]), str(row[24]))] = record

    workbook = load_workbook(V5, data_only=True, read_only=True)
    previous = [(list(r) + [None] * 25)[:25] for r in workbook["All Materials"].iter_rows(min_row=5, values_only=True)]
    workbook.close()
    previous = [r for r in previous if r[0] and r[2] and r[19] == "comparable" and isinstance(r[11], (int, float))]

    rows, unmatched = [], 0
    for row in previous:
        key = (str(row[0]), str(row[2]), str(row[4]), str(row[5]), str(row[6]), str(row[24]))
        record = by_key.get(key)
        if record is None:
            unmatched += 1
            rows.append({"previous_comparison": f"{row[0]} — {row[1]}", "previous_case": row[2],
                         "previous_component": row[4], "previous_material": row[6],
                         "previous_reference_t": row[7], "previous_prediction_t": row[8],
                         "v5_1_case": "", "v5_1_output_found": "NO — no V5.1 ledger row",
                         "v5_1_output_file": "", "v5_1_assembly_id": "", "v5_1_rank": "",
                         "v5_1_component_fields": "", "v5_1_prediction_t": "",
                         "current_workbook_status": "absent", "corrected_status": "absent",
                         "reason": "The V5.1 reference ledger reconstructed this source boundary; the inherited row has no counterpart."})
            continue
        rows.append({
            "previous_comparison": f"{row[0]} — {row[1]}", "previous_case": row[2], "previous_component": row[4],
            "previous_material": row[6], "previous_reference_t": row[7], "previous_prediction_t": row[8],
            "v5_1_case": record["case_id"],
            "v5_1_output_found": "YES" if record["prediction_t"] is not None else "NO",
            "v5_1_output_file": record["output_file"], "v5_1_assembly_id": record["assembly_id"],
            "v5_1_rank": record["rank"], "v5_1_component_fields": record["output_fields"],
            "v5_1_prediction_t": record["prediction_t"],
            "current_workbook_status": record["frozen_status"], "corrected_status": record["status"],
            "reason": (
                "Scored in both populations." if record["frozen_status"] == "comparable" and record["scored"] else
                "RECOVERED from raw_runs — the frozen typology match found nothing; a component-boundary equivalent exists in this case's own outputs."
                if record["scored"] else
                f"Not scored in V5.1: {record['status']}. "
                + ("Prediction populated for readability but excluded." if record["prediction_t"] is not None
                   else "No V5.1 analytical quantity exists in this case's outputs.")),
        })

    with (OUT / "V5_1_V5_COMPARISON_RECONCILIATION.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "previous_v5_comparisons": len(previous),
        "matched_to_a_v5_1_ledger_row": len(previous) - unmatched,
        "no_v5_1_counterpart": unmatched,
        "scored_in_both": sum(1 for r in rows if r["reason"].startswith("Scored in both")),
        "recovered_in_v5_1": sum(1 for r in rows if r["reason"].startswith("RECOVERED")),
        "still_not_scored": sum(1 for r in rows if r["reason"].startswith("Not scored")),
        "still_not_scored_by_reason": dict(Counter(
            r["corrected_status"] for r in rows if r["reason"].startswith("Not scored"))),
    }
    (OUT / "_v5_reconciliation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
