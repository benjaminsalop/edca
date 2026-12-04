"""Close the 372-vs-415 population gap on the EXISTING V5.2 analytical outputs.

No case is rerun and no analytical code is touched.  This applies to V5.2 the
same deterministic post-processing V5.1 used to reach 415, while preserving
every V5.2 methodology/crosswalk correction R-H..R-K.

V5.1's published population was built by scripts/rebuild_v5_1_from_raw_runs.py
as 364 tier-A + 51 tier-B rows:

  tier A  eligible assembly carrying the exact frozen physical floor/beam/column
          tuple; minimum production rank, assembly-ID tie-break.
  tier B  where tier A finds nothing, an eligible assembly OF THE SAME CASE whose
          compared component is physically equivalent -- the case's floor kind for
          a floor quantity, and (implicitly) the material named by the requested
          field for a beam or column quantity.  Whole-assembly totals still need
          the whole tuple.  Same rank ordering.

Neither tier consults a reference quantity, residual, APE or carbon, and a
recovery can never displace an already-scored comparison.

Two further V5.1 behaviours are reproduced exactly because they change counts:
  * ``pick`` walks the pool in rank order and returns the FIRST assembly whose
    requested fields are all present and sum > 0, rather than taking the
    minimum-rank assembly and then rejecting it for a non-positive quantity;
  * rows already comparable under the frozen result keep first claim on their
    prediction boundary when the duplicate-boundary key is assigned.

Reference-side and validation-independence blanks are NEVER recovered: scoring
them would double-count a reference or reverse an independence decision.
Missing analytical coverage is never converted to zero.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
V51W = ROOT / "outputs/validation_v5_1_workbook"
OUT = ROOT / "outputs/validation_v5_2"
RAW = OUT / "raw_runs"

sys.path.insert(0, str(ROOT))
from scripts import build_v5_1_comparisons as frozen          # noqa: E402
from scripts import build_v5_2_comparisons as v52             # noqa: E402

num, read_csv, physical, eligible, rank, floor_kind = (
    frozen.num, frozen.read_csv, frozen.physical, frozen.eligible, frozen.rank,
    frozen.floor_kind)

TIER_A = "V5.2 raw analytical — frozen typology match"
TIER_B = "V5.2 raw analytical — component-boundary recovery from raw_runs"

# Identical to V5.1's REFERENCE_SIDE: these blanks stay unscored however much
# analytical output exists.
REFERENCE_SIDE = {
    "reference_scope_not_sized", "overlapping_or_merged_total_not_independent",
    "constituent_of_scored_boundary_bundle", "duplicate_prediction_boundary",
    "superseded_source_boundary_reconstruction", "superseded_floor_wall_merged_reference",
    "bay_total_reference_normalization_requires_manual_confirmation",
    "whole_building_including_foundations_not_gravity_boundary", "reference_quantity_missing",
    "zero_reference_not_ape_denominator", "reference_boundary_unresolved",
    "leakage_excluded_rc_punching_domain", "leakage_excluded_steel_column_selection",
}


def part_of(field: str) -> str:
    for part in ("primary_beam", "secondary_beam", "floor", "column", "lateral"):
        if field.startswith(part + "_"):
            return part
    return "total"


def boundary_ok(row: dict[str, str], spec: list[str], parts: set[str]) -> bool:
    """V5.1's tier-B predicate, with R-H's beamless two-way class preserved."""
    if "total" in parts:
        return v52.spec_matches(tuple(spec), row)
    if "floor" in parts:
        kind = floor_kind(str(row.get("floor_family", "")) + " " + str(row.get("floor_variant", "")))
        if kind == "unknown":
            kind = floor_kind(str(row.get("structural_class", "")).split(",")[0])
        if not v52.spec_floor_matches(spec[0], kind):     # R-H: flat/drop unified
            return False
    return True


def pick(pool: list[dict[str, str]], fields: list[str]):
    for row in sorted(pool, key=lambda r: (rank(r), str(r["assembly_id"]))):
        values = [num(row.get(f)) for f in fields]
        if all(v is not None for v in values) and sum(values) > 0:
            return row, sum(values) / 1000.0
    return None, None


def build():
    ledger = json.loads((ROOT / "outputs/validation_v5_1/FROZEN_REFERENCE_LEDGER.json").read_text())
    records, correction_log = v52.apply_corrections(ledger["records"])
    specs = {(p["source"], p["project"]): p for p in ledger["project_specs"]}

    cases: dict[str, dict[str, Any]] = {}
    for case in sorted({r["case_id"] for r in records}):
        ranked = RAW / case / "summary_assemblies_ranked_mass.csv"
        manifest = RAW / f"{case}.manifest.json"
        rows = read_csv(ranked) if ranked.exists() else []
        cases[case] = {
            "ran": manifest.exists() and json.loads(manifest.read_text()).get("exit_status") == 0,
            "summary_exists": ranked.exists(),
            "assemblies": rows, "eligible": [r for r in rows if eligible(r)],
            "path": f"outputs/validation_v5_2/raw_runs/{case}/summary_assemblies_ranked_mass.csv",
        }

    frozen_v52 = {r["observation_id"]: r for r in
                  csv.DictReader((OUT / "V5_2_validation_comparisons.csv").open(encoding="utf-8-sig"))}

    observations = []
    for item in records:
        rec = {k: v for k, v in item.items() if k != "source_row"}
        case = cases[rec["case_id"]]
        spec = list(specs[(rec["source"], rec["project"])]["spec"])
        if rec["source"] == "Hawkins" and "Concrete" in rec["project"]:
            spec = ["flat", "none", "concrete"]
        fields = rec["fields"]
        parts = {part_of(f) for f in fields} if fields else set()
        reference = rec["reference_t"]

        exact_row, exact_value = (pick([r for r in case["eligible"]
                                        if v52.spec_matches(tuple(spec), r)], fields)
                                  if fields else (None, None))
        if exact_row is not None:
            selected, prediction, tier = exact_row, exact_value, TIER_A
        elif fields:
            selected, prediction = pick([r for r in case["eligible"]
                                         if boundary_ok(r, spec, parts)], fields)
            tier = TIER_B if prediction is not None else None
        else:
            selected, prediction, tier = None, None, None

        blocker = rec["pre_exclusion"]
        if not blocker:
            if reference is None:
                blocker = "reference_quantity_missing"
            elif reference <= 0:
                blocker = "zero_reference_not_ape_denominator"
            elif not fields:
                blocker = "reference_boundary_unresolved"
            elif prediction is None:
                if not case["ran"]:
                    blocker = "case_not_yet_rerun_under_v5_2"
                elif not case["summary_exists"] or not case["eligible"]:
                    blocker = "analytical_coverage_no_ranked_assemblies"
                elif not [r for r in case["eligible"] if boundary_ok(r, spec, parts)]:
                    blocker = "analytical_coverage_no_equivalent_ranked_assembly"
                else:
                    blocker = "analytical_nonpositive_required_material"
            elif str(selected.get("floor_variant", "")).startswith("aci_rc_flatplate_punch_"):
                blocker = "leakage_excluded_rc_punching_domain"
            elif ({"column_steel_mass_kg", "total_structural_steel_mass_kg",
                   "total_steel_mass_kg", "total_material_mass_kg"} & set(fields)) \
                    and (num(selected.get("column_steel_mass_kg")) or 0) > 0:
                blocker = "leakage_excluded_steel_column_selection"

        rec.update(
            physical_tuple="/".join(spec), output_fields="+".join(fields or []),
            output_file=case["path"] if selected else "",
            assembly_id=selected.get("assembly_id") if selected else None,
            rank=rank(selected) if selected else None,
            structural_system=(selected.get("structural_class") if selected else "/".join(spec)),
            normalization_area_m2=(num(selected.get("normalization_area_m2")
                                       or selected.get("gfa_m2")) if selected else None),
            floor_variant=selected.get("floor_variant") if selected else None,
            beam_variant=selected.get("beam_variant") if selected else None,
            column_variant=selected.get("column_variant") if selected else None,
            prediction_t=prediction,
            selection_tier=("A" if tier == TIER_A else "B") if prediction is not None else "",
            prediction_provenance=(tier if prediction is not None
                                   else "no V5.2 analytical quantity in this case's outputs"),
            prior_v5_2_status=frozen_v52.get(rec["observation_id"], {}).get("status", ""),
            crosswalk_repair=frozen_v52.get(rec["observation_id"], {}).get("crosswalk_repair", ""),
            blocker=blocker,
        )
        observations.append(rec)

    # Rows already comparable in the tier-A-only V5.2 result keep first claim on
    # their prediction boundary, so a recovery can never displace them.
    seen: set[tuple] = set()
    order = ([r for r in observations if r["prior_v5_2_status"] == "comparable"]
             + [r for r in observations if r["prior_v5_2_status"] != "comparable"])
    for rec in order:
        blocker, prediction = rec["blocker"], rec["prediction_t"]
        if blocker in REFERENCE_SIDE:
            status = blocker
        elif prediction is None:
            status = blocker or "analytical_coverage_no_equivalent_ranked_assembly"
        else:
            key = (rec["case_id"], rec["project"], tuple(sorted(rec["fields"] or [])))
            if key in seen:
                status, rec["prediction_t"] = "duplicate_prediction_boundary", None
            else:
                seen.add(key)
                status = "comparable"
        ref, pred = rec["reference_t"], rec["prediction_t"]
        rec.update(
            status=status,
            included_in_metrics="YES" if status == "comparable" else "NO",
            difference_t=(pred - ref) if status == "comparable" else None,
            signed_error=((pred - ref) / ref) if status == "comparable" else None,
            ape=(abs((pred - ref) / ref)) if status == "comparable" else None,
        )
        rec.pop("fields", None)
        rec.pop("parents", None)
    return observations, correction_log


def metrics_block(rows):
    if not rows:
        return dict(observations=0)
    med = lambda rr: statistics.median(r["ape"] for r in rr)  # noqa: E731
    cases = sorted({r["case_id"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    return dict(
        observations=len(rows), cases=len(cases), sources=len(sources),
        observation_mdape=med(rows),
        case_balanced_mdape=statistics.fmean(med([r for r in rows if r["case_id"] == c]) for c in cases),
        source_balanced_mdape=statistics.fmean(med([r for r in rows if r["source"] == s]) for s in sources),
        signed_bias=statistics.fmean(r["signed_error"] for r in rows),
        within_10=statistics.fmean(r["ape"] <= 0.10 for r in rows),
        within_20=statistics.fmean(r["ape"] <= 0.20 for r in rows),
        within_30=statistics.fmean(r["ape"] <= 0.30 for r in rows),
    )


DISPOSITION_RULE = {
    "A": "tier A — eligible assembly carrying the exact frozen physical tuple, "
         "minimum production rank, assembly-ID tie-break",
    "B": "tier B — component-boundary recovery: an eligible assembly of the same case "
         "whose compared component is physically equivalent (case floor kind for a floor "
         "quantity; the material named by the requested field for a beam/column quantity; "
         "whole tuple still required for totals)",
}


def write_disposition(observations):
    """Explicit disposition for every V5.1 scored row and every V5.2 addition."""
    v51 = {r["observation_id"]: r for r in csv.DictReader(
        (V51W / "V5_1_validation_comparisons_corrected.csv").open(encoding="utf-8-sig"))}
    now = {r["observation_id"]: r for r in observations}
    prior = {r["observation_id"]: r for r in csv.DictReader(
        (OUT / "V5_2_validation_comparisons.csv").open(encoding="utf-8-sig"))}
    s51 = {k for k, r in v51.items() if r["included_in_metrics"] == "YES"}
    snow = {k for k, r in now.items() if r["included_in_metrics"] == "YES"}

    rows = []
    for oid in sorted(s51 | snow):
        a, b = v51.get(oid), now.get(oid)
        in51, innow = oid in s51, oid in snow
        if in51 and innow:
            bucket = ("1. current V5.2 analytical prediction" if b["selection_tier"] == "A"
                      else "2. deterministic component-boundary reconstruction")
            disp = "RETAINED"
            reason = ("scored in both; " + DISPOSITION_RULE[b["selection_tier"]])
        elif in51 and not innow:
            bucket = "4. legitimately excluded"
            disp = "NOT RESTORED"
            reason = (f"V5.2 status '{b['status']}'. "
                      + ("deliberate V5.2 crosswalk correction (R-H..R-K); a row is never "
                         "restored merely because it existed in V5.1"
                         if b.get("crosswalk_repair") or b["status"] in REFERENCE_SIDE
                         else "no V5.2 analytical quantity exists for this boundary; "
                              "missing coverage is never converted to zero"))
        else:
            bucket = ("1. current V5.2 analytical prediction" if b["selection_tier"] == "A"
                      else "2. deterministic component-boundary reconstruction")
            disp = "NEW IN V5.2"
            reason = ("not scored in V5.1; scored in V5.2 after the methodology/crosswalk "
                      "repairs" + (f" ({b['crosswalk_repair']})" if b.get("crosswalk_repair") else ""))
        rows.append(dict(
            observation_id=oid,
            v5_1_row=f"{(a or b)['source']} | {(a or b)['case_id']} | {(a or b)['component']}",
            v5_1_status=(a["status"] if a else "(absent from V5.1 scored population)"),
            v5_1_provenance=(a.get("prediction_provenance", "") if a else ""),
            v5_1_tier=(a.get("selection_tier", "") if a else ""),
            v5_1_prediction_t=(a.get("prediction_t", "") if a else ""),
            v5_2_status_before_reconciliation=prior.get(oid, {}).get("status", ""),
            v5_2_status_current=b["status"],
            recoverable_from_v5_2_analytical_output=("yes" if innow else "no"),
            recovery_rule=(DISPOSITION_RULE.get(b["selection_tier"], "") if innow else "n/a"),
            final_v5_2_status=b["status"],
            final_v5_2_tier=b["selection_tier"],
            final_v5_2_prediction_t=b["prediction_t"],
            evidence_bucket=bucket, disposition=disp, reason=reason,
        ))
    with (OUT / "V5_2_POPULATION_RECONCILIATION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> int:
    observations, correction_log = build()
    scored = [r for r in observations if r["status"] == "comparable"]
    disposition = write_disposition(observations)

    cols = ["observation_id", "source", "project", "case_id", "component", "component_class",
            "material", "structural_system", "physical_tuple", "reference_t", "prediction_t",
            "difference_t", "signed_error", "ape", "status", "included_in_metrics",
            "selection_tier", "prediction_provenance", "prior_v5_2_status", "crosswalk_repair",
            "output_file", "assembly_id", "rank", "output_fields", "floor_variant",
            "beam_variant", "column_variant", "normalization_area_m2", "reference_basis",
            "reference_provenance"]
    with (OUT / "V5_2_validation_comparisons_reconciled.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(observations)

    meta = dict(
        total_observations=len(observations), scored=len(scored),
        tier_a=sum(1 for r in scored if r["selection_tier"] == "A"),
        tier_b=sum(1 for r in scored if r["selection_tier"] == "B"),
        metrics=metrics_block(scored),
        by_source={s: metrics_block([r for r in scored if r["source"] == s])
                   for s in sorted({r["source"] for r in scored})},
    )
    (OUT / "V5_2_validation_metrics_reconciled.json").write_text(json.dumps(meta, indent=2) + "\n")
    import collections
    meta["disposition"] = dict(collections.Counter(r["disposition"] for r in disposition))
    meta["evidence_buckets"] = dict(collections.Counter(
        r["evidence_bucket"] for r in disposition if r["disposition"] != "NOT RESTORED"))
    (OUT / "V5_2_validation_metrics_reconciled.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("total_observations", "scored", "tier_a", "tier_b",
                                           "disposition", "evidence_buckets")}, indent=2))
    print(json.dumps(meta["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
