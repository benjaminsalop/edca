"""V5.2 raw validation rebuild.

Takes the V5.1 frozen reference ledger UNCHANGED as its starting point, applies
an explicit, itemised crosswalk-correction layer (pre-registration R-H / R-I /
R-J / R-K), and re-joins to the V5.2 raw runs with the SAME deterministic
selector V5.1 used: the eligible assembly whose physical floor/beam/column
tuple matches the case's declared spec, at minimum production rank.

No reference residual is consulted anywhere in this file.  Every correction is
keyed on the reference's own declared component class, material and source
provenance, and each is recorded in V5_2_CROSSWALK_CORRECTIONS.csv with its
justification.

V5.1 artefacts are read-only; nothing under outputs/validation_v5_1* is written.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
OUT = ROOT / "outputs/validation_v5_2"
RAW = OUT / "raw_runs"

sys.path.insert(0, str(ROOT))
from scripts import build_v5_1_comparisons as frozen  # noqa: E402  (read-only reuse)

num, read_csv, physical, eligible, rank = (
    frozen.num, frozen.read_csv, frozen.physical, frozen.eligible, frozen.rank
)

EXCLUSION_CATEGORY = {
    "reference_scope_not_sized": "reference scope",
    "reference_boundary_unresolved": "reference boundary",
    "overlapping_or_merged_total_not_independent": "non-independent total",
    "analytical_coverage_no_equivalent_ranked_assembly": "analytical coverage gap",
    "analytical_nonpositive_required_material": "analytical coverage gap",
    "analytical_quantity_missing": "analytical coverage gap",
    "duplicate_prediction_boundary": "duplicate boundary",
    "leakage_excluded_steel_column_selection": "leakage control",
    "leakage_excluded_rc_punching_domain": "leakage control",
    "zero_reference_not_ape_denominator": "reference quantity",
    "reference_quantity_missing": "reference quantity",
    "case_not_yet_rerun_under_v5_2": "pending rerun",
}

# ── R-H: beamless two-way slab-on-column selection class ────────────────────
# EN 1992-1-1 Annex I and ACI 318-19 Ch. 8 govern flat plates and flat slabs
# with drop panels under the same two-way slab provisions: both are beamless
# slabs spanning directly onto columns.  V5.1's floor_kind() split them into
# 'flat' and 'drop', so a case declared 'flat' could not select a drop-panel
# assembly and lost all coverage.  This equivalence is applied to EVERY case
# whose spec floor kind is in the class, not to any named case.
BEAMLESS_TWO_WAY = frozenset({"flat", "drop"})


def spec_floor_matches(spec_kind: str, row_kind: str) -> bool:
    if spec_kind in BEAMLESS_TWO_WAY and row_kind in BEAMLESS_TWO_WAY:
        return True
    return spec_kind == row_kind


def spec_matches(spec: tuple[str, str, str], row: dict) -> bool:
    fk, bm, cm = physical(row)
    return spec_floor_matches(spec[0], fk) and spec[1] == bm and spec[2] == cm


# ── Explicit crosswalk corrections ──────────────────────────────────────────
# (case_id, component)  ->  dict of field overrides + justification
CORRECTIONS: dict[tuple[str, str], dict] = {}


def _corr(case, _component_key, *, repair, justification, **over):
    CORRECTIONS[(case, _component_key)] = dict(repair=repair, justification=justification, **over)


# R-I  Hawkins concrete-grade reference split.
# The 2026-07-28 frozen pre-adjustment baseline scored C32/40 alone and graded
# C20/25 D (not comparable): EDCA models neither substructure nor the
# lower-grade concrete package.  Arithmetic confirms the split exactly --
# concrete option 9100.0 + 5450.0 = 14550.0; steel option 2911.0 + 5243.0 =
# 8154.0 (per-level figures x 6 storeys from FROZEN_BASELINE_OBSERVATIONS.csv).
_corr("hawkins_concrete", "C20/25 concrete + C32/40 concrete",
      repair="R-I", reference_t=9100.0,
      component="C32/40 concrete (C20/25 excluded, see R-I)",
      justification="Un-bundle by concrete grade per the 2026-07-28 baseline grading: "
                    "C32/40 = 1516.667 t/level x 6 = 9100.0 t is the modelled superstructure "
                    "concrete; C20/25 = 908.333 x 6 = 5450.0 t is outside EDCA's boundary. "
                    "9100.0 + 5450.0 = 14550.0 reproduces the bundled figure exactly.")
_corr("hawkins_steel", "C20/25 concrete + C32/40 concrete",
      repair="R-I", reference_t=2911.0,
      component="C32/40 concrete (C20/25 excluded, see R-I)",
      justification="Same split: C32/40 = 485.167 t/level x 6 = 2911.0 t; C20/25 = "
                    "873.833 x 6 = 5243.0 t excluded. 2911.0 + 5243.0 = 8154.0 exactly. "
                    "A steel-framed building does not contain 874 t/level of superstructure "
                    "concrete, and EDCA models no substructure.")

# R-J  Kumar RC whole-building material references.
# kumar_rc's rows carry component_class 'Whole building' with empty field lists,
# so no prediction could ever be formed.  Its two sibling cases in the same
# paper (kumar_steel, kumar_mt) already map exactly this reference structure to
# the whole-building material totals; kumar_rc is given the same treatment.
_corr("kumar_rc", "Concrete Benchmark  USA 4000 psi",
      repair="R-J", fields=["total_concrete_mass_kg", "total_screed_mass_kg"],
      reference_t=775.1328 + 9241.728,
      component="Concrete Benchmark  USA 4000 psi + Concrete Benchmark  USA 5000 psi",
      justification="Whole-building concrete total, bundled across strength classes exactly "
                    "as kumar_steel already bundles its 4000+5000 psi rows. Restores the "
                    "coverage kumar_rc held in the 2026-07-28 baseline.")
_corr("kumar_rc", "Concrete Benchmark  USA 5000 psi",
      repair="R-J", pre_exclusion="duplicate_prediction_boundary",
      justification="Folded into the bundled 4000+5000 psi concrete row above.")
_corr("kumar_rc", "Rebar, Rod, Light Sections",
      repair="R-J", fields=["total_rebar_mass_kg"],
      justification="Whole-building reinforcement total; identical mapping to "
                    "kumar_steel and kumar_mt 'Rebar, Rod, Light Sections'.")
for _masonry in ('8" Normal Weight Concrete Block', "Grout-Coarse", "Mortar"):
    _corr("kumar_rc", _masonry, repair="R-J",
          pre_exclusion="reference_scope_not_sized",
          justification="Masonry infill/bedding; not a gravity structural component EDCA sizes.")

# R-K  MKA Design B mis-joins.
_corr("mka_B", "Concrete (slab on metal deck)",
      repair="R-K", material="Concrete", fields=["floor_concrete_mass_kg"],
      justification="The reference is the composite floor's CONCRETE; V5.1 carried "
                    "material='Structural Steel' and fields=['floor_steel_mass_kg'], so a "
                    "concrete reference was compared against the deck sheet-steel prediction "
                    "(the identical value reported on the Metal Deck row).")
_corr("mka_B", "Concrete Slabs (mild reinforced)",
      repair="R-K", pre_exclusion="reference_scope_not_sized",
      justification="Design B's composite floor concrete is the row above. This separate "
                    "mild-reinforced slab package was graded D (not comparable) for Design B "
                    "in the 2026-07-28 baseline and EDCA's single composite floor does not "
                    "represent it; scoring both against floor_concrete_mass_kg would "
                    "double-book one prediction.")
_corr("mka_B", "Steel Beams and Columns",
      repair="R-K",
      fields=["primary_beam_steel_mass_kg", "secondary_beam_steel_mass_kg",
              "column_steel_mass_kg"],
      justification="A beams-AND-columns reference mapped in V5.1 to column steel only. "
                    "Matches the mapping already used for Hawkins 'Hot-rolled section' and "
                    "Kumar 'Wide Flange Sections'.")


def apply_corrections(records: list[dict]) -> tuple[list[dict], list[dict]]:
    log: list[dict] = []
    out: list[dict] = []
    for rec in records:
        rec = dict(rec)
        key = (rec["case_id"], rec["component"])
        c = CORRECTIONS.get(key)
        if c:
            before = {k: rec.get(k) for k in ("component", "material", "fields",
                                              "reference_t", "pre_exclusion")}
            for field, value in c.items():
                if field in ("repair", "justification"):
                    continue
                rec[field] = value
            log.append(dict(
                repair=c["repair"], case_id=key[0], component_before=key[1],
                component_after=rec["component"], material_before=before["material"],
                material_after=rec["material"],
                fields_before="+".join(before["fields"] or []),
                fields_after="+".join(rec["fields"] or []),
                reference_t_before=before["reference_t"], reference_t_after=rec["reference_t"],
                pre_exclusion_before=before["pre_exclusion"],
                pre_exclusion_after=rec["pre_exclusion"],
                justification=c["justification"],
            ))
        out.append(rec)
    return out, log


def build() -> int:
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    records, correction_log = apply_corrections(ledger["records"])

    # V5.2 run cache: only cases that have actually been rerun.
    cache: dict[str, list[dict]] = {}
    rerun: dict[str, dict] = {}
    for man in sorted(RAW.glob("*.manifest.json")):
        rec = json.loads(man.read_text())
        if rec.get("exit_status") != 0:
            continue
        path = RAW / rec["case"] / "summary_assemblies_ranked_mass.csv"
        if not path.exists():
            continue
        cache[rec["case"]] = read_csv(path)
        rerun[rec["case"]] = rec

    selections: dict[tuple[str, str], dict] = {}
    projects = []
    for spec_record in ledger["project_specs"]:
        spec = tuple(spec_record["spec"])
        if spec_record["source"] == "Hawkins" and "Concrete" in spec_record["project"]:
            spec = ("flat", "none", "concrete")   # V5.1 frozen withdrawal of the PT proxy
        case = spec_record["case"]
        rows = cache.get(case)
        if rows is None:
            project = {**spec_record, "spec": list(spec), "selected": None,
                       "pending": True, "reason": "case not yet rerun under V5.2",
                       "current_path": None}
        else:
            found = sorted([r for r in rows if eligible(r) and spec_matches(spec, r)],
                           key=lambda r: (rank(r), str(r["assembly_id"])))
            selected = found[0] if found else None
            project = {**spec_record, "spec": list(spec), "selected": selected, "pending": False,
                       "reason": ("Physical floor/beam/column tuple (flat/drop unified per R-H); "
                                  "minimum production rank then assembly ID; no reference "
                                  "quantity used."
                                  if selected else
                                  "Analytical coverage: no eligible assembly matching "
                                  + "/".join(spec) + ". Present: "
                                  + ("; ".join(sorted({"/".join(physical(r)) for r in rows}))
                                     or "no completed ranked assemblies")),
                       "current_path": f"outputs/validation_v5_2/raw_runs/{case}/"
                                       "summary_assemblies_ranked_mass.csv"}
        projects.append(project)
        selections[(spec_record["source"], spec_record["project"])] = project

    observations, seen = [], set()
    for item in records:
        rec = {k: v for k, v in item.items() if k != "source_row"}
        project = selections[(rec["source"], rec["project"])]
        selected, fields, ref = project["selected"], rec["fields"], rec["reference_t"]
        reason, prediction = rec["pre_exclusion"], None
        if project["pending"] and not reason:
            reason = "case_not_yet_rerun_under_v5_2"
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
            elif ({"column_steel_mass_kg", "total_structural_steel_mass_kg",
                   "total_steel_mass_kg", "total_material_mass_kg"} & set(fields)) \
                    and (num(selected.get("column_steel_mass_kg")) or 0) > 0:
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
                reason, prediction = "duplicate_prediction_boundary", None
            else:
                seen.add(key)
        status = reason or "comparable"
        rec.update(
            status=status,
            exclusion_category=EXCLUSION_CATEGORY.get(status, "" if status == "comparable" else status),
            reason=(project["reason"] if status in
                    ("analytical_coverage_no_equivalent_ranked_assembly",
                     "case_not_yet_rerun_under_v5_2") else status),
            prediction_t=prediction,
            difference_t=prediction - ref if prediction is not None and ref else None,
            signed_error=(prediction - ref) / ref if prediction is not None and ref else None,
            ape=abs((prediction - ref) / ref) if prediction is not None and ref else None,
            structural_system=(selected.get("structural_class") if selected
                               else "/".join(project["spec"])),
            normalization_area_m2=(num(selected.get("normalization_area_m2")
                                       or selected.get("gfa_m2")) if selected else None),
            output_file=project["current_path"],
            assembly_id=selected.get("assembly_id") if selected else None,
            rank=rank(selected) if selected else None,
            output_fields="+".join(fields or []),
            floor_variant=selected.get("floor_variant") if selected else None,
            beam_variant=selected.get("beam_variant") if selected else None,
            column_variant=selected.get("column_variant") if selected else None,
            included_in_metrics="YES" if status == "comparable" else "NO",
            crosswalk_repair=next((c["repair"] for k, c in CORRECTIONS.items()
                                   if k == (rec["case_id"], item["component"])), ""),
        )
        rec.pop("fields", None)
        rec.pop("parents", None)
        observations.append(rec)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["observation_id", "source", "project", "case_id", "component", "component_class",
            "material", "structural_system", "reference_t", "prediction_t", "difference_t",
            "signed_error", "ape", "status", "exclusion_category", "reason",
            "included_in_metrics", "crosswalk_repair", "output_file", "assembly_id", "rank",
            "output_fields", "floor_variant", "beam_variant", "column_variant",
            "normalization_area_m2", "reference_basis", "reference_provenance"]
    with (OUT / "V5_2_validation_comparisons.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(observations)
    with (OUT / "V5_2_CROSSWALK_CORRECTIONS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(correction_log[0]))
        w.writeheader()
        w.writerows(correction_log)

    scored = [r for r in observations if r["status"] == "comparable"]
    meta = dict(
        preregistration_sha256=hashlib.sha256(
            (OUT / "V5_2_METHODOLOGY_REPAIR_PREREGISTRATION.md").read_bytes()).hexdigest(),
        cases_rerun=sorted(rerun), cases_pending=sorted(
            {p["case"] for p in projects if p["pending"]}),
        total_observations=len(observations), scored=len(scored),
        metrics=metrics_block(scored),
        by_source={s: metrics_block([r for r in scored if r["source"] == s])
                   for s in sorted({r["source"] for r in scored})},
    )
    (OUT / "V5_2_validation_metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("scored", "cases_rerun")}, default=str)[:400])
    print(json.dumps(meta["metrics"], indent=2))
    return 0


def metrics_block(rows: list[dict]) -> dict:
    if not rows:
        return dict(observations=0)
    med = lambda rr: statistics.median(r["ape"] for r in rr)  # noqa: E731
    cases = sorted({r["case_id"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    return dict(
        observations=len(rows), cases=len(cases), sources=len(sources),
        observation_mdape=med(rows),
        case_balanced_mdape=statistics.fmean(med([r for r in rows if r["case_id"] == c])
                                             for c in cases),
        source_balanced_mdape=statistics.fmean(med([r for r in rows if r["source"] == s])
                                               for s in sources),
        signed_bias=statistics.fmean(r["signed_error"] for r in rows),
        within_10=statistics.fmean(r["ape"] <= 0.10 for r in rows),
        within_20=statistics.fmean(r["ape"] <= 0.20 for r in rows),
        within_30=statistics.fmean(r["ape"] <= 0.30 for r in rows),
    )


if __name__ == "__main__":
    raise SystemExit(build())
