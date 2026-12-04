#!/usr/bin/env python3
"""Independent metric, formula-error, and all-sheet render QA for V5."""
from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from artifact_tool_v2 import Blob, SpreadsheetFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "validation_v5"
WORKBOOKS = [OUT / "Calibration_Industry_V5.xlsx", OUT / "Calibration_Complete_V5.xlsx"]


def independent_metrics() -> dict[str, float | int]:
    with (OUT / "V5_validation_comparisons.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["grade_status"] == "comparable"]
    apes = [float(row["absolute_pct_error"]) for row in rows]
    signed = [float(row["signed_error"]) for row in rows]
    by_case: dict[str, list[float]] = defaultdict(list)
    by_source: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(float(row["absolute_pct_error"]))
        by_source[row["source"]].append(float(row["absolute_pct_error"]))
    return {
        "comparisons": len(rows),
        "cases": len(by_case),
        "sources": len(by_source),
        "observation_weighted_mdape": statistics.median(apes),
        "case_balanced_mdape": statistics.fmean(statistics.median(v) for v in by_case.values()),
        "source_balanced_mdape": statistics.fmean(statistics.median(v) for v in by_source.values()),
        "signed_bias": statistics.fmean(signed),
    }


def sheet_metadata(workbook: object) -> list[dict[str, object]]:
    return [json.loads(line) for line in workbook.inspect({"kind": "sheet", "include": "id,name"}).ndjson.splitlines()]


def clipped_range(address: str) -> str:
    match = re.fullmatch(r"([A-Z]+)(\d+):([A-Z]+)(\d+)", address)
    if not match:
        return address
    first_col, first_row, last_col, last_row = match.groups()
    return f"{first_col}{first_row}:{last_col}{min(int(last_row), 40)}"


def main() -> None:
    metrics = independent_metrics()
    result: dict[str, object] = {"independent_metrics": metrics, "workbooks": {}}
    for path in WORKBOOKS:
        workbook = SpreadsheetFile.import_xlsx(Blob.load(str(path)))
        readme = workbook.worksheets.get_item("V5 README").get_range("A4:B10").values
        workbook_metrics = {str(row[0]): row[1] for row in readme if row and row[0]}
        errors = workbook.inspect({
            "kind": "match",
            "search_term": "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
            "options": {"use_regex": True, "max_results": 1000},
            "summary": "V5 workbook formula error scan",
        }).ndjson
        sheets = sheet_metadata(workbook)
        render_dir = OUT / "rendered" / path.stem
        render_dir.mkdir(parents=True, exist_ok=True)
        rendered: list[str] = []
        for meta in sheets:
            name = str(meta["name"])
            address = str(meta["address"])
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
            destination = render_dir / f"{int(meta['index']) + 1:02d}_{safe}.png"
            workbook.render({"sheet_name": name, "range": clipped_range(address), "scale": 0.75}).save(str(destination))
            rendered.append(str(destination.relative_to(ROOT)))
        result["workbooks"][path.name] = {
            "sheet_count": len(sheets),
            "workbook_readme_metrics": workbook_metrics,
            "formula_error_scan": [json.loads(line) for line in errors.splitlines()] if errors.strip() else [],
            "rendered_sheets": rendered,
        }
    (OUT / "workbook_qa.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
