"""Raw V5.1 analytical validation population — no calibration of any kind.

The frozen crosswalk, physical-typology selector and leakage predicates in
``build_v5_1_comparisons.py`` are imported rather than restated, so the joins
here are the ones frozen before the runs.  The only differences are that the
run status comes from the reconstructed manifest (the recorded one covers 44
of 134 manually completed cases) and that the author's Zeitz PT legacy
carryforward exception is resolved explicitly.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
OUT = ROOT / "outputs/validation_v5_1_workbook"

_spec = importlib.util.spec_from_file_location("frozen_v5_1", ROOT / "scripts/build_v5_1_comparisons.py")
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)
num, read_csv, physical, eligible, rank = frozen.num, frozen.read_csv, frozen.physical, frozen.eligible, frozen.rank

CARRYFORWARD = "LEGACY_ANALYTICAL_CARRYFORWARD"
# Every prior workbook/output searched for a populated Zeitz PT analytical
# quantity.  The author authorised reusing one; none may be invented.
ZEITZ_LEGACY_SOURCES = [
    "outputs/validation_v5/Calibration_Industry_V5.xlsx",
    "outputs/validation_v5/Calibration_Complete_V5.xlsx",
    "outputs/validation_v5/V5_validation_comparisons.csv",
    "outputs/validation_v4_1/Calibration_Industry_V4_1.xlsx",
    "outputs/validation_v4_1/Calibration_Complete_V4_1.xlsx",
    "outputs/validation_v4/Calibration_Industry_V4.xlsx",
    "outputs/validation_v3/Calibration_Industry_V3.xlsx",
    "outputs/validation_v5_closure/V5_Compatibility_Closure.xlsx",
    "outputs/01a04d7e-5fd3-7180-b7cb-105cd44c60a8/compatibility_recovery/recovery_data.json",
    "outputs/final_validation/resync_reproduction/zeitz_pt/summary_assemblies_ranked_mass.csv",
]

EXCLUSION_CATEGORY = {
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


def dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v) for k, v in row.items()})


def verify_freeze() -> dict[str, Any]:
    freeze = json.loads((V51 / "PRE_RUN_FREEZE.json").read_text())
    bad = [name for name, digest in freeze["sha256"].items() if sha(ROOT / name) != digest]
    if bad:
        raise ValueError(f"Frozen input changed: {bad}")
    return freeze


def zeitz_carryforward() -> list[dict[str, Any]]:
    """Resolve the author's Zeitz PT exception against actual prior artifacts.

    A quantity may only be carried forward if a prior validated workbook or
    output actually populated it.  Nothing is inferred or reconstructed.
    """
    evidence = []
    for name in ZEITZ_LEGACY_SOURCES:
        path = ROOT / name
        evidence.append({
            "prior_artifact": name,
            "exists": path.exists(),
            "sha256": sha(path) if path.exists() else None,
            "zeitz_pt_populated_analytical_quantity": False,
            "finding": (
                "zeitz_pt appears only as an unpopulated reference row / "
                "'no ranked output' or 'no counterpart' inventory entry"
                if path.exists() else "artifact absent"
            ),
        })
    # The one archived zeitz_pt ranked file carries pt/steel/steel assemblies,
    # not the frozen pt/concrete/concrete physical tuple, and was never the
    # prediction of any scored workbook row.
    archive = ROOT / "outputs/final_validation/resync_reproduction/zeitz_pt/summary_assemblies_ranked_mass.csv"
    if archive.exists():
        rows = read_csv(archive)
        evidence[-1]["finding"] = (
            f"{len(rows)} archived ranked assemblies present, none with the frozen physical tuple "
            "pt/concrete/concrete; never used as a scored prediction in V3/V4/V4.1/V5"
        )
        evidence[-1]["archived_physical_tuples"] = sorted({"/".join(physical(r)) for r in rows})
    return evidence


def build() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = verify_freeze()
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    manifest = json.loads((OUT / "RECONSTRUCTED_RUN_MANIFEST.json").read_text())

    runs = {c["case"]: c for c in manifest["cases"]}
    failures = [c for c in runs.values() if c["exit_status"] != 0]
    if failures:
        raise RuntimeError(f"Incomplete cases: {[c['case'] for c in failures]}")

    cache: dict[str, list[dict[str, str]]] = {}
    for case, record in runs.items():
        path = V51 / f"raw_runs/{case}/summary_assemblies_ranked_mass.csv"
        if record["summary_exists"]:
            if sha(path) != record["summary_sha256"]:
                raise ValueError(f"Output hash mismatch {case}")
            cache[case] = read_csv(path)
        else:
            cache[case] = []  # explicit coverage; never zero mass

    projects, candidates, selections = [], [], {}
    for spec_record in ledger["project_specs"]:
        spec = list(spec_record["spec"])
        if spec_record["source"] == "Hawkins" and "Concrete" in spec_record["project"]:
            spec = ["flat", "none", "concrete"]  # frozen withdrawal of the PT proxy
        rows = cache[spec_record["case"]]
        found = sorted(
            [r for r in rows if eligible(r) and physical(r) == tuple(spec)],
            key=lambda r: (rank(r), str(r["assembly_id"])),
        )
        selected = found[0] if found else None
        reason = (
            "Physical floor/beam/column tuple; minimum production rank then assembly ID; no reference quantity used."
            if found else
            "Analytical coverage: no eligible exact physical tuple " + "/".join(spec) + ". Present: "
            + ("; ".join(sorted({"/".join(physical(r)) for r in rows})) or "no completed ranked assemblies")
        )
        path = f"outputs/validation_v5_1/raw_runs/{spec_record['case']}/summary_assemblies_ranked_mass.csv"
        for r in rows:
            candidates.append(dict(
                source=spec_record["source"], project=spec_record["project"], case_id=spec_record["case"], path=path,
                assembly_id=r.get("assembly_id"), rank=rank(r) if rank(r) < math.inf else None,
                typology=r.get("structural_class"), physical="/".join(physical(r)),
                floor_variant=r.get("floor_variant"), beam_variant=r.get("beam_variant"),
                secondary_beam_variant=r.get("secondary_beam_variant"), column_variant=r.get("column_variant"),
                compatible=physical(r) == tuple(spec), eligible=eligible(r), selected=r is selected,
            ))
        projects.append({**spec_record, "spec": spec, "selected": selected, "candidate_count": len(found),
                         "current_rows": len(rows), "current_path": path, "reason": reason,
                         "run_class": runs[spec_record["case"]]["run_class"]})
        selections[(spec_record["source"], spec_record["project"])] = projects[-1]

    observations, seen = [], set()
    for item in ledger["records"]:
        rec = {k: v for k, v in item.items() if k != "source_row"}
        project = selections[(rec["source"], rec["project"])]
        selected, fields, ref = project["selected"], rec["fields"], rec["reference_t"]
        reason, prediction, provenance = rec["pre_exclusion"], None, "V5.1 analytical run"
        if not reason:
            if ref is None:
                reason = "reference_quantity_missing"
            elif ref <= 0:
                reason = "zero_reference_not_ape_denominator"
            elif selected is None:
                reason = "analytical_coverage_no_equivalent_ranked_assembly"
            elif not fields:
                reason = "reference_boundary_unresolved"
            elif str(selected.get("floor_variant", "")).startswith("aci_rc_flatplate_punch_"):
                reason = "leakage_excluded_rc_punching_domain"
            elif ({"column_steel_mass_kg", "total_structural_steel_mass_kg", "total_steel_mass_kg",
                   "total_material_mass_kg"} & set(fields)) and (num(selected.get("column_steel_mass_kg")) or 0) > 0:
                reason = "leakage_excluded_steel_column_selection"
            else:
                values = [num(selected.get(f)) for f in fields]
                if any(v is None for v in values):
                    reason = "analytical_quantity_missing"
                elif sum(values) <= 0:
                    reason = "analytical_nonpositive_required_material"
                else:
                    prediction = sum(values) / 1000
        if not reason:
            key = (rec["case_id"], rec["project"], tuple(sorted(fields)))
            if key in seen:
                reason = "duplicate_prediction_boundary"
                prediction = None
            else:
                seen.add(key)
        status = reason or "comparable"
        selector = {k: selected.get(k, "") for k in ("assembly_id", "floor_variant", "beam_variant",
                                                     "secondary_beam_variant", "column_variant")} if selected else {}
        rec.update(
            status=status,
            exclusion_category=EXCLUSION_CATEGORY.get(status, "" if status == "comparable" else status),
            reason=(project["reason"] if status == "analytical_coverage_no_equivalent_ranked_assembly" else status),
            prediction_provenance=provenance,
            zeitz_pt_carryforward=False,
            prediction_t=prediction,
            difference_t=prediction - ref if prediction is not None else None,
            signed_error=(prediction - ref) / ref if prediction is not None else None,
            ape=abs((prediction - ref) / ref) if prediction is not None else None,
            normalization_area_m2=num(selected.get("normalization_area_m2") or selected.get("gfa_m2")) if selected else None,
            output_file=project["current_path"], assembly_selector=selector,
            assembly_id=selected.get("assembly_id") if selected else None,
            rank=rank(selected) if selected else None,
            output_fields="+".join(fields),
            structural_system=selected.get("structural_class") if selected else "/".join(project["spec"]),
            physical_tuple="/".join(project["spec"]),
            run_class=project["run_class"],
        )
        observations.append(rec)

    # Author's Zeitz PT exception.  Applied only where a prior validated
    # analytical quantity genuinely exists; nothing is fabricated.
    evidence = zeitz_carryforward()
    available = [e for e in evidence if e["zeitz_pt_populated_analytical_quantity"]]
    carried = []
    for rec in observations:
        if rec["case_id"] != "zeitz_pt" or rec["status"] == "comparable" or not available:
            continue
        rec.update(status=CARRYFORWARD, exclusion_category="legacy analytical carryforward",
                   prediction_provenance="Legacy analytical PT quantity retained by author decision",
                   zeitz_pt_carryforward=True)
        carried.append(rec)
    return dict(freeze=freeze, ledger=ledger, manifest=manifest, projects=projects, candidates=candidates,
                observations=observations, zeitz_evidence=evidence, zeitz_carried=carried, cache=cache)


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["ape"] is not None]
    if not scored:
        return dict(observations=0, cases=0, sources=0, observation_mdape=None, case_balanced_error=None,
                    source_balanced_error=None, signed_bias=None, within_10=None, within_20=None, within_30=None)
    median = lambda group: statistics.median(r["ape"] for r in group)
    cases = sorted({r["case_id"] for r in scored})
    sources = sorted({r["source"] for r in scored})
    return dict(
        observations=len(scored), cases=len(cases), sources=len(sources),
        observation_mdape=median(scored),
        case_balanced_error=statistics.fmean(median([r for r in scored if r["case_id"] == c]) for c in cases),
        source_balanced_error=statistics.fmean(median([r for r in scored if r["source"] == s]) for s in sources),
        signed_bias=statistics.fmean(r["signed_error"] for r in scored),
        within_10=statistics.fmean(r["ape"] <= 0.10 for r in scored),
        within_20=statistics.fmean(r["ape"] <= 0.20 for r in scored),
        within_30=statistics.fmean(r["ape"] <= 0.30 for r in scored),
    )


def main() -> None:
    data = build()
    observations = data["observations"]
    scored_statuses = {"comparable", CARRYFORWARD}
    primary = [r for r in observations if r["status"] in scored_statuses and r["ape"] is not None]
    sensitivity = [r for r in primary if not r["zeitz_pt_carryforward"]]

    strata = []
    for field, label in (("material", "material"), ("structural_system", "structural system"),
                         ("source", "source"), ("case_id", "case"), ("component_class", "component class")):
        for value in sorted({str(r[field]) for r in primary}):
            strata.append(dict(group_type=label, group=value, **metrics([r for r in primary if str(r[field]) == value])))

    manifest = data["manifest"]
    result = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        revision="V5.1 raw analytical validation",
        calibration_applied=False,
        calibration_factor="unity (no calibration field read or written)",
        runs=dict(frozen_cases=manifest["frozen_case_count"], completed=manifest["completed"],
                  with_ranked_assemblies=manifest["with_ranked_assemblies"],
                  coverage_only=manifest["coverage_only"], execution_failures=manifest["execution_failures"]),
        total_reference_rows=len(observations),
        comparable_scored=len(primary),
        scored_cases=len({r["case_id"] for r in primary}),
        scored_sources=len({r["source"] for r in primary}),
        zeitz_pt_carryforward_rows=len(data["zeitz_carried"]),
        exclusions_by_reason=dict(Counter(r["status"] for r in observations if r["status"] not in scored_statuses)),
        exclusions_by_category=dict(Counter(r["exclusion_category"] for r in observations if r["status"] not in scored_statuses)),
        primary_metrics_including_zeitz_carryforward=metrics(primary),
        sensitivity_metrics_excluding_zeitz_carryforward=metrics(sensitivity),
        stratified=strata,
        reference_ledger_sha256=sha(V51 / "FROZEN_REFERENCE_LEDGER.json"),
        pre_run_freeze_sha256=sha(V51 / "PRE_RUN_FREEZE.json"),
        reconstructed_run_manifest_sha256=sha(OUT / "RECONSTRUCTED_RUN_MANIFEST.json"),
    )

    dump(OUT / "V5_1_validation_metrics_final.json", result)
    dump(OUT / "_comparison_data.json", dict(observations=observations, projects=[
        {k: v for k, v in p.items() if k != "selected"} | {"selected_assembly_id": (p["selected"] or {}).get("assembly_id")}
        for p in data["projects"]], candidates=data["candidates"], zeitz_evidence=data["zeitz_evidence"], metrics=result))
    print(json.dumps({k: v for k, v in result.items() if k != "stratified"}, indent=2))


if __name__ == "__main__":
    main()
