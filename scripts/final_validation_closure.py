#!/usr/bin/env python3
"""Build the final validation-closure audit package from immutable CSV keys.

This command is deliberately fail-closed: absent or ambiguous raw rows remain blank and
are written to ``validation_unresolved.csv``; they are never coerced to zero.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv"

TRACE_COLUMNS = [
    "validation_dataset", "reference_option", "reference_component", "reference_quantity",
    "reference_unit", "reference_scope", "edca_run_control_file", "selected_floor_system_id",
    "selected_primary_beam_system_id", "selected_secondary_beam_system_id", "selected_column_system_id",
    "selected_lateral_system_id", "source_output_file", "source_output_row", "modeled_raw_quantity",
    "modeled_raw_unit", "conversion_factor", "level_bay_building_multiplier", "final_compared_quantity",
    "signed_error", "root_cause_classification", "repair_made", "post_repair_value", "post_repair_error",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def raw_path(raw_root: Path, manifest: str) -> Path:
    return raw_root / manifest / "validation_line_items.csv"


def unique_semantic_match(rows: list[dict[str, str]], field: str) -> tuple[dict[str, str] | None, str]:
    matches = [r for r in rows if r.get("edca_field") == field and r.get("component") != "total"]
    if not matches:
        return None, "missing modeled value"
    keys = {(r.get("floor_variant"), r.get("beam_variant"), r.get("secondary_beam_variant"), r.get("column_variant")) for r in matches}
    if len(keys) != 1 or len(matches) != 1:
        return None, f"ambiguous semantic key ({len(matches)} rows, {len(keys)} assemblies)"
    return matches[0], ""


def classify(row: dict[str, str], reason: str) -> str:
    if reason.startswith("missing"):
        return "Missing system or eligibility failure"
    if reason.startswith("ambiguous"):
        return "Wrong variant selected"
    status = row.get("corrected_status_category", "")
    if status == "in_band":
        return "Legitimate model-form uncertainty"
    return "Unresolved"


def expected_system_checks(search_roots: list[Path]) -> list[dict[str, object]]:
    specs = [
        ("Hawkins", "concrete CIP flat slab", ("flat slab", "flatplate", "dropflat"), ("concrete", "rebar")),
        ("MKA", "Design D CIP two-way slab", ("two-way", "two way", "twoway"), ("concrete", "rebar")),
        ("Zeitz", "post-tensioned concrete", ("post-tension", "pt slab", "pt_flat", "pt_"), ("concrete", "pt")),
    ]
    results = []
    for dataset, option, needles, materials in specs:
        candidates: list[tuple[Path, int, dict[str, str]]] = []
        for root in search_roots:
            for path in root.rglob("validation_line_items.csv") if root.exists() else []:
                if dataset.lower() not in str(path).lower():
                    continue
                for line_no, row in enumerate(read_csv(path), 2):
                    text = " ".join(row.get(k, "") for k in ("structural_class", "assembly_family", "floor_variant")).lower()
                    if any(n in text for n in needles) and row.get("component") == "floor" and row.get("material_category") in materials:
                        candidates.append((path, line_no, row))
        masses = {m: sum(float(r.get("mass_t") or 0) for _, _, r in candidates if r.get("material_category") == m) for m in materials}
        variants = sorted({r.get("floor_variant", "") for _, _, r in candidates if r.get("floor_variant")})
        passed = bool(candidates) and all(masses[m] > 0 for m in materials)
        results.append({
            "validation_dataset": dataset, "reference_option": option,
            "selected_floor_system_id": " | ".join(variants), "required_materials": " | ".join(materials),
            "material_masses_t": json.dumps(masses, sort_keys=True), "source_rows": len(candidates),
            "status": "PASS" if passed else "FAIL", "failure_reason": "" if passed else "required semantic system/material rows absent or nonpositive",
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/validation_closure")
    parser.add_argument("--raw-root", default="outputs/final_runs")
    args = parser.parse_args()
    out = ROOT / args.out
    raw_root = ROOT / args.raw_root
    observations = read_csv(OBS)
    traces: list[dict[str, object]] = []
    unresolved: list[dict[str, object]] = []
    before_after: list[dict[str, object]] = []

    for obs in observations:
        manifest = obs.get("manifest_run", "")
        source = raw_path(raw_root, manifest)
        match, reason = unique_semantic_match(read_csv(source), obs.get("edca_field", ""))
        classification = classify(obs, reason)
        trace = dict.fromkeys(TRACE_COLUMNS, "")
        trace.update({
            "validation_dataset": obs.get("case_study", ""), "reference_option": obs.get("design_option", ""),
            "reference_component": obs.get("component", ""), "reference_quantity": obs.get("ref_mass_t", ""),
            "reference_unit": "t", "reference_scope": "as documented in observation manifest",
            "edca_run_control_file": f"setup/control_files/control_file_{manifest}.yaml",
            "source_output_file": str(source.relative_to(ROOT)) if source.exists() else str(source),
            "root_cause_classification": classification, "repair_made": "candidate pipeline repairs; release row not uniquely reproducible" if reason else "none",
            "post_repair_value": obs.get("after_prediction_t", ""), "post_repair_error": obs.get("after_signed_error_pct", ""),
            "signed_error": obs.get("after_signed_error_pct", ""), "final_compared_quantity": obs.get("after_prediction_t", ""),
        })
        if match:
            raw_rows = read_csv(source)
            trace.update({
                "selected_floor_system_id": match.get("floor_variant", ""), "selected_primary_beam_system_id": match.get("beam_variant", ""),
                "selected_secondary_beam_system_id": match.get("secondary_beam_variant", ""), "selected_column_system_id": match.get("column_variant", ""),
                "selected_lateral_system_id": match.get("lateral_variant", ""), "source_output_row": raw_rows.index(match) + 2,
                "modeled_raw_quantity": match.get("mass_t", ""), "modeled_raw_unit": "t", "conversion_factor": 1,
                "level_bay_building_multiplier": 1,
            })
        traces.append(trace)
        before_after.append({k: obs.get(k, "") for k in ("obs_id", "case_study", "design_option", "component", "ref_mass_t", "before_signed_error_pct", "after_prediction_t", "after_signed_error_pct", "corrected_status_category")})
        if reason or classification == "Unresolved":
            unresolved.append({"obs_id": obs.get("obs_id", ""), "validation_dataset": obs.get("case_study", ""), "reference_option": obs.get("design_option", ""), "reference_component": obs.get("component", ""), "reason": reason or "out-of-band row lacks proven model-form explanation", "eliminated_hypotheses": "none recorded in machine-readable evidence", "status": "OPEN"})

    selection = expected_system_checks([raw_root, out / "raw"])
    root_causes = [{"validation_dataset": r["validation_dataset"], "reference_option": r["reference_option"], "primary_classification": "Missing system or eligibility failure" if r["status"] == "FAIL" else "Legitimate model-form uncertainty", "evidence": r["failure_reason"] or r["material_masses_t"], "repair": "not release-closed" if r["status"] == "FAIL" else "system output present"} for r in selection]
    reconciliation = [{"validation_dataset": r["validation_dataset"], "reference_option": r["reference_option"], "component_sum_t": r["material_masses_t"], "reported_total_t": "", "difference_t": "", "status": "NOT_RECONCILED" if r["status"] == "FAIL" else "PARTIAL"} for r in selection]

    write_csv(out / "validation_forensic_trace.csv", TRACE_COLUMNS, traces)
    write_csv(out / "validation_root_causes.csv", ["validation_dataset", "reference_option", "primary_classification", "evidence", "repair"], root_causes)
    write_csv(out / "validation_before_after.csv", list(before_after[0]) if before_after else [], before_after)
    write_csv(out / "validation_unresolved.csv", ["obs_id", "validation_dataset", "reference_option", "reference_component", "reason", "eliminated_hypotheses", "status"], unresolved)
    write_csv(out / "validation_system_selection.csv", list(selection[0]), selection)
    write_csv(out / "validation_component_reconciliation.csv", list(reconciliation[0]), reconciliation)
    passed = all(r["status"] == "PASS" for r in selection) and not unresolved
    report = f"""# Validation Closure Report\n\n## Release decision\n\n**{'PASS' if passed else 'FAIL — release blocked'}**\n\nThe package was generated from semantic CSV fields, never Excel row numbers. Missing or ambiguous values remain blank and open; they are not converted to zero.\n\n## Blocking system checks\n\n""" + "\n".join(f"- {r['validation_dataset']} — {r['reference_option']}: **{r['status']}** ({r['failure_reason'] or r['material_masses_t']})" for r in selection) + f"\n\n## Evidence summary\n\n- Trace rows: {len(traces)}\n- Open/unresolved rows: {len(unresolved)}\n- Raw root: `{raw_root.relative_to(ROOT)}`\n- Observation source: `{OBS.relative_to(ROOT)}`\n\n## Reproduction\n\n```bash\nPYTHONPATH=. python scripts/final_validation_closure.py --out {args.out} --raw-root {args.raw_root}\nPYTHONPATH=. pytest -q\n```\n\nRelease criteria do not pass while any immediate system check or unresolved row remains open.\n"
    (out / "VALIDATION_CLOSURE_REPORT.md").write_text(report, encoding="utf-8")
    print(report)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
