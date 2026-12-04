"""Exhaustive re-audit of every blank V5.1 row against its actual case outputs.

Every blank row's own case directory in outputs/validation_v5_1/raw_runs is
opened and inventoried.  Nothing is classified as missing on the authority of
the frozen ledger, the previous crosswalk, the workbook or the run manifest.
No case is rerun, no code is changed, no residual is consulted.
"""
from __future__ import annotations

import csv, importlib.util, json, math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
RUNS = V51 / "raw_runs"
OUT = ROOT / "outputs/validation_v5_1_workbook"

_spec = importlib.util.spec_from_file_location("frozen_v5_1", ROOT / "scripts/build_v5_1_comparisons.py")
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)
num, read_csv, physical, eligible, rank, floor_kind = (
    frozen.num, frozen.read_csv, frozen.physical, frozen.eligible, frozen.rank, frozen.floor_kind)

PARTS = ("floor", "primary_beam", "secondary_beam", "column", "lateral")


def part_of(field: str) -> str:
    for part in ("primary_beam", "secondary_beam", "floor", "column", "lateral"):
        if field.startswith(part + "_"):
            return part
    return "total"


def beam_material(row: dict[str, str], part: str) -> str:
    if part == "primary_beam" and not row.get("beam_variant"):
        return "none"
    if part == "secondary_beam" and not row.get("secondary_beam_variant"):
        return "none"
    amounts = {m: num(row.get(f"{part}_{m}_mass_kg")) or 0 for m in ("concrete", "steel", "timber")}
    return max(amounts, key=amounts.get) if max(amounts.values()) > 0 else "unknown"


def compatible(row: dict[str, str], spec: list[str], parts: set[str]) -> bool:
    """Physical compatibility restricted to the component boundary being compared.

    A whole-assembly total still needs the whole frozen tuple.  A floor
    comparison needs the case's floor system.  A beam or column comparison is
    bounded by the material the requested field itself names, which is what
    makes that field positive at all.
    """
    if "total" in parts:
        return physical(row) == tuple(spec)
    if "floor" in parts:
        kind = floor_kind(str(row.get("floor_family", "")) + " " + str(row.get("floor_variant", "")))
        if kind == "unknown":
            kind = floor_kind(str(row.get("structural_class", "")).split(",")[0])
        if kind != spec[0]:
            return False
    return True


def main() -> None:
    data = json.loads((OUT / "_comparison_data.json").read_text())
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    specs = {(p["source"], p["project"]): p for p in ledger["project_specs"]}
    blanks = [o for o in data["observations"] if o["prediction_t"] is None]

    # ---- open and inventory every case directory named by a blank row -------
    inventory: dict[str, dict[str, Any]] = {}
    for case in sorted({o["case_id"] for o in blanks}):
        directory = RUNS / case
        files = sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())
        ranked_mass = directory / "summary_assemblies_ranked_mass.csv"
        rows = read_csv(ranked_mass) if ranked_mass.exists() else []
        line_items = directory / "validation_line_items.csv"
        inventory[case] = {
            "directory": str(directory.relative_to(ROOT)),
            "files": files,
            "file_count": len(files),
            "assemblies": rows,
            "assembly_count": len(rows),
            "line_items": read_csv(line_items) if line_items.exists() else [],
            "component_takeoffs": {p: (directory / f"components/{p}/takeoff_{p}_per_variant.csv").exists()
                                   for p in ("floor", "beam", "column", "lateral")},
            "physical_present": sorted({"/".join(physical(r)) for r in rows}),
            "positive_fields": sorted({f for r in rows for f in r
                                       if f.endswith("_mass_kg") and (num(r.get(f)) or 0) > 0}),
        }

    # ---- re-classify every blank row against the real outputs --------------
    findings = []
    for record in blanks:
        case = record["case_id"]
        info = inventory[case]
        spec = list(specs[(record["source"], record["project"])]["spec"])
        if record["source"] == "Hawkins" and "Concrete" in record["project"]:
            spec = ["flat", "none", "concrete"]
        fields = record["fields"]
        parts = {part_of(f) for f in fields} if fields else set()

        candidates = [r for r in info["assemblies"] if eligible(r)]
        exact = [r for r in candidates if physical(r) == tuple(spec)]
        boundary = [r for r in candidates if fields and compatible(r, spec, parts)]

        def evaluate(pool: list[dict[str, str]]) -> tuple[dict[str, str] | None, float | None]:
            pool = sorted(pool, key=lambda r: (rank(r), str(r["assembly_id"])))
            for row in pool:
                values = [num(row.get(f)) for f in fields]
                if all(v is not None for v in values) and sum(values) > 0:
                    return row, sum(values) / 1000.0
            return None, None

        exact_row, exact_value = evaluate(exact) if fields else (None, None)
        boundary_row, boundary_value = evaluate(boundary) if fields else (None, None)

        findings.append({
            "observation_id": record["observation_id"], "source": record["source"], "case_id": case,
            "project": record["project"], "component": record["component"], "material": record["material"],
            "component_class": record["component_class"], "reference_t": record["reference_t"],
            "current_status": record["status"], "fields": "+".join(fields), "parts": "+".join(sorted(parts)),
            "spec": "/".join(spec), "case_directory": info["directory"], "case_file_count": info["file_count"],
            "case_assembly_count": info["assembly_count"], "case_line_items": len(info["line_items"]),
            "physical_present": "; ".join(info["physical_present"]),
            "exact_tuple_assembly": exact_row["assembly_id"] if exact_row else None,
            "exact_tuple_value_t": exact_value,
            "boundary_assembly": boundary_row["assembly_id"] if boundary_row else None,
            "boundary_rank": rank(boundary_row) if boundary_row else None,
            "boundary_structural_class": boundary_row.get("structural_class") if boundary_row else None,
            "boundary_value_t": boundary_value,
            "fields_present_in_case": all(f in info["positive_fields"] for f in fields) if fields else False,
        })

    summary = {
        "blank_rows": len(blanks),
        "case_directories_opened": len(inventory),
        "rows_whose_case_directory_was_inspected": sum(1 for f in findings if f["case_file_count"] > 0),
        "recoverable_exact_tuple": sum(1 for f in findings if f["exact_tuple_value_t"] is not None),
        "recoverable_component_boundary": sum(1 for f in findings if f["boundary_value_t"] is not None),
        "recoverable_by_current_status": dict(Counter(
            f["current_status"] for f in findings if f["boundary_value_t"] is not None)),
        "not_recoverable_by_status": dict(Counter(
            f["current_status"] for f in findings if f["boundary_value_t"] is None)),
        "no_fields_mapped": sum(1 for f in findings if not f["fields"]),
        "cases_with_zero_assemblies": sorted(c for c, i in inventory.items() if i["assembly_count"] == 0),
    }
    (OUT / "_raw_runs_recovery_findings.json").write_text(
        json.dumps({"summary": summary, "findings": findings,
                    "inventory": {c: {k: v for k, v in i.items() if k not in ("assemblies", "line_items")}
                                  for c, i in inventory.items()}}, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
