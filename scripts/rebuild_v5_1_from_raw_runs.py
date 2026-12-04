"""Corrected V5.1 population, rebuilt from the actual raw_runs outputs.

Every blank row's own case directory is opened and searched before the row is
classified.  Two deterministic selection tiers are applied, in order:

  A  the frozen rule — an eligible assembly carrying the exact frozen physical
     floor/beam/column tuple, minimum production rank, assembly ID tie-break.
     This reproduces the frozen 364 predictions unchanged.
  B  component-boundary recovery — where tier A finds nothing, an eligible
     assembly of the same case whose *compared component* is physically
     equivalent: the case's floor system for a floor quantity, and the material
     named by the requested field for a beam or column quantity.  Whole-assembly
     totals still require the whole tuple.  Minimum production rank, assembly ID
     tie-break.

Neither tier consults a reference quantity, a residual, an APE or carbon.
No case is rerun and no analytical code is touched.
"""
from __future__ import annotations

import csv, importlib.util, json, math, statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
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

TIER_A = "V5.1 raw analytical — frozen typology match"
TIER_B = "V5.1 raw analytical — component-boundary recovery from raw_runs"

# Blanks caused by the reference side, or by the validation-independence rule,
# stay unscored however much analytical output exists; scoring them would
# double-count a reference or reverse an independence decision.
REFERENCE_SIDE = {
    "reference_scope_not_sized", "overlapping_or_merged_total_not_independent",
    "constituent_of_scored_boundary_bundle", "duplicate_prediction_boundary",
    "superseded_source_boundary_reconstruction", "superseded_floor_wall_merged_reference",
    "bay_total_reference_normalization_requires_manual_confirmation",
    "whole_building_including_foundations_not_gravity_boundary", "reference_quantity_missing",
    "zero_reference_not_ape_denominator", "reference_boundary_unresolved",
    "leakage_excluded_rc_punching_domain", "leakage_excluded_steel_column_selection",
}
ANALYTICAL_SIDE = {"analytical_coverage_no_equivalent_ranked_assembly", "analytical_quantity_missing",
                   "analytical_nonpositive_required_material"}


def part_of(field: str) -> str:
    for part in ("primary_beam", "secondary_beam", "floor", "column", "lateral"):
        if field.startswith(part + "_"):
            return part
    return "total"


def boundary_ok(row: dict[str, str], spec: list[str], parts: set[str]) -> bool:
    if "total" in parts:
        return physical(row) == tuple(spec)
    if "floor" in parts:
        kind = floor_kind(str(row.get("floor_family", "")) + " " + str(row.get("floor_variant", "")))
        if kind == "unknown":
            kind = floor_kind(str(row.get("structural_class", "")).split(",")[0])
        if kind != spec[0]:
            return False
    return True


def pick(pool: list[dict[str, str]], fields: list[str]) -> tuple[dict[str, str] | None, float | None]:
    for row in sorted(pool, key=lambda r: (rank(r), str(r["assembly_id"]))):
        values = [num(row.get(f)) for f in fields]
        if all(v is not None for v in values) and sum(values) > 0:
            return row, sum(values) / 1000.0
    return None, None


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


def main() -> None:
    baseline = json.loads((OUT / "_comparison_data.json").read_text())
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    manifest = json.loads((OUT / "RECONSTRUCTED_RUN_MANIFEST.json").read_text())
    frozen_by_id = {o["observation_id"]: o for o in baseline["observations"]}
    specs = {(p["source"], p["project"]): p for p in ledger["project_specs"]}

    # ---- open every case directory named by the ledger ---------------------
    cases: dict[str, dict[str, Any]] = {}
    for case in sorted({r["case_id"] for r in ledger["records"]}):
        directory = RUNS / case
        ranked = directory / "summary_assemblies_ranked_mass.csv"
        files = sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())
        rows = read_csv(ranked) if ranked.exists() else []
        cases[case] = {"directory": str(directory.relative_to(ROOT)), "files": files, "file_count": len(files),
                       "assemblies": rows, "eligible": [r for r in rows if eligible(r)],
                       "path": f"outputs/validation_v5_1/raw_runs/{case}/summary_assemblies_ranked_mass.csv",
                       "run_class": next(c["run_class"] for c in manifest["cases"] if c["case"] == case)}

    observations, inspection = [], []
    for item in ledger["records"]:
        record = {k: v for k, v in item.items() if k != "source_row"}
        case = cases[record["case_id"]]
        spec = list(specs[(record["source"], record["project"])]["spec"])
        if record["source"] == "Hawkins" and "Concrete" in record["project"]:
            spec = ["flat", "none", "concrete"]
        fields = record["fields"]
        parts = {part_of(f) for f in fields} if fields else set()
        reference = record["reference_t"]

        exact_row, exact_value = pick([r for r in case["eligible"] if physical(r) == tuple(spec)], fields) if fields else (None, None)
        if exact_row is not None:
            selected, prediction, tier = exact_row, exact_value, TIER_A
        else:
            selected, prediction, tier = (*pick([r for r in case["eligible"] if boundary_ok(r, spec, parts)], fields), TIER_B) if fields else (None, None, None)

        blocker = record["pre_exclusion"]
        if not blocker:
            if reference is None:
                blocker = "reference_quantity_missing"
            elif reference <= 0:
                blocker = "zero_reference_not_ape_denominator"
            elif not fields:
                blocker = "reference_boundary_unresolved"
            elif prediction is None:
                blocker = ("analytical_coverage_no_equivalent_ranked_assembly" if not case["eligible"]
                           or not [r for r in case["eligible"] if boundary_ok(r, spec, parts)]
                           else "analytical_nonpositive_required_material")
            elif str(selected.get("floor_variant", "")).startswith("aci_rc_flatplate_punch_"):
                blocker = "leakage_excluded_rc_punching_domain"
            elif ({"column_steel_mass_kg", "total_structural_steel_mass_kg", "total_steel_mass_kg",
                   "total_material_mass_kg"} & set(fields)) and (num(selected.get("column_steel_mass_kg")) or 0) > 0:
                blocker = "leakage_excluded_steel_column_selection"

        record.update(
            case_directory=case["directory"], case_files_inspected=case["file_count"],
            case_assembly_count=len(case["assemblies"]), run_class=case["run_class"],
            physical_tuple="/".join(spec), output_fields="+".join(fields),
            bundle_calculation=(" + ".join(fields) + "  (sum of EDCA fields, kg → t ÷ 1000)") if len(fields) > 1 else "",
            output_file=case["path"] if selected else "",
            assembly_id=selected.get("assembly_id") if selected else None,
            rank=rank(selected) if selected else None,
            structural_system=selected.get("structural_class") if selected else "/".join(spec),
            normalization_area_m2=num(selected.get("normalization_area_m2") or selected.get("gfa_m2")) if selected else None,
            assembly_selector={k: selected.get(k, "") for k in ("assembly_id", "floor_variant", "beam_variant",
                                                                "secondary_beam_variant", "column_variant")} if selected else {},
            prediction_t=prediction, selection_tier=("A" if tier == TIER_A else "B") if prediction is not None else "",
            prediction_provenance=tier if prediction is not None else "no V5.1 analytical quantity in this case's outputs",
            frozen_prediction_t=frozen_by_id[record["observation_id"]]["prediction_t"],
            frozen_status=frozen_by_id[record["observation_id"]]["status"],
            blocker=blocker,
        )
        observations.append(record)
        inspection.append({"observation_id": record["observation_id"], "case_id": record["case_id"],
                           "case_directory": case["directory"], "files_inspected": case["file_count"],
                           "assemblies_inspected": len(case["assemblies"]),
                           "fields_searched": record["output_fields"] or "(no EDCA field maps to this reference)",
                           "analytical_quantity_found": prediction is not None, "selection_tier": record["selection_tier"]})

    # ---- scoring: only an analytical-side blocker may be cleared by recovery
    # The frozen scored rows keep first claim on their prediction boundary, so
    # a recovery can never displace an already-frozen comparison.
    seen: set[tuple] = set()
    order = ([r for r in observations if r["frozen_status"] == "comparable"]
             + [r for r in observations if r["frozen_status"] != "comparable"])
    for record in order:
        blocker, prediction = record["blocker"], record["prediction_t"]
        status = "comparable"
        if blocker in REFERENCE_SIDE:
            status = blocker
        elif prediction is None:
            status = blocker or "analytical_coverage_no_equivalent_ranked_assembly"
        else:
            key = (record["case_id"], record["project"], tuple(sorted(record["fields"])))
            if key in seen:
                status = "duplicate_prediction_boundary"
            else:
                seen.add(key)
        record["status"] = status
        scored = status == "comparable"
        reference = record["reference_t"]
        record.update(
            scored=scored, included_in_metrics="YES" if scored else "NO",
            difference_t=prediction - reference if scored else None,
            signed_error=(prediction - reference) / reference if scored else None,
            ape=abs((prediction - reference) / reference) if scored else None,
            change_vs_frozen=(
                "unchanged" if record["frozen_status"] == status and record["frozen_prediction_t"] == prediction else
                "RECOVERED — newly scored from raw_runs" if scored and record["frozen_status"] != "comparable" else
                "prediction populated for readability; still excluded" if prediction is not None and not scored
                and record["frozen_prediction_t"] is None else "changed"),
        )

    corrected = [r for r in observations if r["scored"]]
    frozen_scored = [r for r in observations if r["frozen_status"] == "comparable"]
    drift = [r for r in frozen_scored if not r["scored"] or r["prediction_t"] != r["frozen_prediction_t"]]

    result = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        revision="V5.1 raw analytical — corrected from raw_runs",
        calibration_applied=False,
        blank_rows_reviewed=len([r for r in observations if r["frozen_prediction_t"] is None]),
        case_directories_opened=len(cases),
        rows_with_case_directory_inspected=sum(1 for i in inspection if i["files_inspected"] > 0),
        total_reference_rows=len(observations),
        frozen_scored=len(frozen_scored), corrected_scored=len(corrected),
        frozen_predictions_changed=len(drift),
        newly_scored=sum(1 for r in corrected if r["frozen_status"] != "comparable"),
        recovered_tier_a=sum(1 for r in corrected if r["selection_tier"] == "A"),
        recovered_tier_b=sum(1 for r in corrected if r["selection_tier"] == "B"),
        predictions_populated_but_excluded=sum(1 for r in observations
                                               if r["prediction_t"] is not None and not r["scored"]),
        scored_cases=len({r["case_id"] for r in corrected}), scored_sources=len({r["source"] for r in corrected}),
        exclusions_by_reason=dict(Counter(r["status"] for r in observations if not r["scored"])),
        frozen_metrics=metrics(frozen_scored), corrected_metrics=metrics(corrected),
        stratified=[dict(group_type=label, group=value, **metrics([r for r in corrected if str(r[field]) == value]))
                    for field, label in (("material", "material"), ("structural_system", "structural system"),
                                         ("component_class", "component class"), ("source", "source"), ("case_id", "case"))
                    for value in sorted({str(r[field]) for r in corrected})],
    )
    (OUT / "_corrected_population.json").write_text(json.dumps(
        dict(metrics=result, observations=observations, inspection=inspection,
             candidates=baseline["candidates"], zeitz_evidence=baseline["zeitz_evidence"]), indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "stratified"}, indent=2, default=str))


if __name__ == "__main__":
    main()
