"""Raw V5.2 analytical validation population — no calibration of any kind.

The frozen V5.1 crosswalk helpers (``physical``, ``eligible``, ``rank``,
``floor_kind``) are imported from ``scripts/build_v5_1_comparisons.py`` rather
than restated, so the join philosophy is unchanged.  Three deliberate,
pre-registered differences are applied and each is recorded per row:

  R-H  A flat slab with drop panels is a flat slab.  ``floor_kind`` classifies
       ``ec_cip_dropflat_*`` as "drop" and a plain flat plate as "flat", and the
       V5.1 selector required an exact tuple match, so a "flat" reference could
       not be met by a drop-panel assembly.  ACI 318-19 Ch. 8 treats two-way
       slabs with and without drop panels as one system; the drop panel is a
       local thickening for punching shear.  {flat, drop} are made mutually
       acceptable *for matching only* -- the reported typology label is
       unchanged, and the equivalence applies to every case.

  R-I  Hawkins concrete references are scored per concrete grade, as the
       2026-07-28 frozen pre-adjustment baseline did.  The C20/25 package is
       graded not-comparable there with the explicit scope note "foundations,
       shear/basement walls, fireproofing, slab-on-grade, envelope" -- none of
       which EDCA models.  The split is arithmetically closed against the
       bundled total.

  R-J  Kumar RC's three structural "Whole building" reference rows carry empty
       field mappings while the same source's Steel and Mass-Timber cases map
       the identical row types to ``total_*`` fields.  The sibling convention is
       applied verbatim.

  R-K  ``MKA/CISC Design B - Concrete (slab on metal deck)`` is a concrete
       reference row carrying ``material='Structural Steel'`` and therefore
       joined to ``floor_steel_mass_kg`` -- the deck sheet.  A concrete
       reference may not be compared against a steel prediction field.

No reference residual was used to choose any of the three.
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
V52 = ROOT / "outputs/validation_v5_2"
OUT = V52

_spec = importlib.util.spec_from_file_location("frozen_v5_1", ROOT / "scripts/build_v5_1_comparisons.py")
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)
num, read_csv, physical, eligible, rank = frozen.num, frozen.read_csv, frozen.physical, frozen.eligible, frozen.rank

EXCLUSION_CATEGORY = {
    "reference_scope_not_sized": "reference outside EDCA scope",
    "reference_boundary_unresolved": "reference boundary unresolved",
    "overlapping_or_merged_total_not_independent": "non-independent total",
    "zero_reference_not_ape_denominator": "zero reference",
    "duplicate_prediction_boundary": "duplicate boundary",
    "analytical_coverage_no_equivalent_ranked_assembly": "analytical coverage gap",
    "analytical_quantity_missing": "analytical coverage gap",
    "analytical_nonpositive_required_material": "analytical coverage gap",
    "leakage_excluded_rc_punching_domain": "validation-independence exclusion",
    "leakage_excluded_steel_column_selection": "validation-independence exclusion",
    "case_not_rerun_in_v5_2": "outside the V5.2 rerun population",
}

# ---------------------------------------------------------------------------
# R-H: typology equivalence classes used for MATCHING ONLY.
TYPOLOGY_EQUIVALENCE = [{"flat", "drop"}]


def typology_compatible(candidate: tuple, spec: tuple) -> bool:
    if len(candidate) != len(spec):
        return False
    for c, s in zip(candidate, spec):
        if c == s:
            continue
        if any({c, s} <= group for group in TYPOLOGY_EQUIVALENCE):
            continue
        return False
    return True


# ---------------------------------------------------------------------------
# R-I: Hawkins per-grade reference split.
# Provenance: diagnostics/pre_adjustment_baseline_20260728/FROZEN_BASELINE_OBSERVATIONS.csv
# (Structural_BoM_Validation_Comparison_Format_Final.xlsx!Hawkins_DLCA_Comparison),
# per-level values x 6 above-grade levels.  Each split closes exactly on the
# bundled total already in the frozen ledger.
HAWKINS_GRADE_SPLIT = {
    "Hawkins Concrete option": {
        "C20/25 concrete": (5450.0, "D5", "D",
                            "foundations, shear/basement walls, fireproofing, slab-on-grade, envelope"),
        "C32/40 concrete": (9100.0, "D6", "A",
                            "foundations/walls/envelope excluded from EDCA"),
    },
    "Hawkins Steel option": {
        "C20/25 concrete": (5243.0, "D8", "D",
                            "foundations, shear/basement walls, fireproofing, slab-on-grade, envelope"),
        "C32/40 concrete": (2911.0, "D9", "A",
                            "foundations/walls/envelope excluded from EDCA"),
    },
}
HAWKINS_BUNDLED_COMPONENT = "C20/25 concrete + C32/40 concrete"

# R-J: Kumar RC whole-building structural concrete, bundled exactly as the
# Kumar Steel case in the same frozen ledger already does.
KUMAR_RC_CONCRETE_BUNDLE = ["Concrete Benchmark  USA 4000 psi", "Concrete Benchmark  USA 5000 psi"]
KUMAR_RC_CONCRETE_PRIMARY = KUMAR_RC_CONCRETE_BUNDLE[0]
KUMAR_RC_CONCRETE_TOTAL = 775.1328 + 9241.728


def apply_reference_repairs(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (repaired records, changelog)."""
    out, log = [], []
    for rec in records:
        src, proj, comp = rec["source"], rec["project"], rec["component"]

        # --- R-I ------------------------------------------------------------
        if src == "Hawkins" and comp == HAWKINS_BUNDLED_COMPONENT and proj in HAWKINS_GRADE_SPLIT:
            bundled = rec["reference_t"]
            split = HAWKINS_GRADE_SPLIT[proj]
            total = sum(v[0] for v in split.values())
            if bundled is None or abs(total - bundled) > 1e-6:
                raise ValueError(f"R-I split does not close for {proj}: {total} vs {bundled}")
            for grade, (value, cellref, grade_letter, note) in split.items():
                child = dict(rec)
                child["component"] = grade
                child["reference_t"] = value
                child["reference_provenance"] = (
                    "Structural_BoM_Validation_Comparison_Format_Final.xlsx"
                    f"·Hawkins_DLCA_Comparison!{cellref} x 6 levels"
                )
                child["v5_2_repair"] = "R-I reference un-bundled by concrete grade"
                child["v5_2_scope_note"] = note
                if grade_letter == "D":
                    child["pre_exclusion"] = "reference_scope_not_sized"
                    child["fields"] = []
                out.append(child)
                log.append({"repair": "R-I", "source": src, "project": proj,
                            "from_component": comp, "to_component": grade,
                            "from_reference_t": bundled, "to_reference_t": value,
                            "grade": grade_letter, "note": note})
            continue

        # --- R-J ------------------------------------------------------------
        # Kumar RC's three structural "Whole building" rows carry empty fields,
        # while the SAME SOURCE's Steel and Mass-Timber cases map the identical
        # row types to total_* fields (and the Steel case bundles the two
        # concrete grades into one row).  This is a ledger inconsistency, not a
        # judgement: the convention is copied verbatim from the sibling cases.
        if src == "Kumar" and "RC-" in proj:
            if comp == KUMAR_RC_CONCRETE_PRIMARY:
                rec = dict(rec)
                rec["component"] = " + ".join(KUMAR_RC_CONCRETE_BUNDLE)
                rec["reference_t"] = KUMAR_RC_CONCRETE_TOTAL
                rec["fields"] = ["total_concrete_mass_kg", "total_screed_mass_kg"]
                rec["v5_2_repair"] = (
                    "R-J whole-building concrete mapped and bundled using the "
                    "convention already used by Kumar SS and Kumar MT"
                )
                log.append({"repair": "R-J", "source": src, "project": proj,
                            "from_component": comp, "to_component": rec["component"],
                            "from_reference_t": None, "to_reference_t": KUMAR_RC_CONCRETE_TOTAL,
                            "grade": "", "note": "fields [] -> total_concrete_mass_kg+total_screed_mass_kg"})
                out.append(rec)
                continue
            if comp in KUMAR_RC_CONCRETE_BUNDLE:
                continue  # folded into the bundled row above
            if comp == "Rebar, Rod, Light Sections":
                rec = dict(rec)
                rec["fields"] = ["total_rebar_mass_kg"]
                rec["v5_2_repair"] = "R-J whole-building rebar mapped as in Kumar SS/MT"
                log.append({"repair": "R-J", "source": src, "project": proj,
                            "from_component": comp, "to_component": comp,
                            "from_reference_t": rec["reference_t"], "to_reference_t": rec["reference_t"],
                            "grade": "", "note": "fields [] -> total_rebar_mass_kg"})
                out.append(rec)
                continue

        # --- R-K ------------------------------------------------------------
        if src == "MKA" and comp == "Concrete (slab on metal deck)":
            rec = dict(rec)
            rec["material"] = "Concrete"
            rec["fields"] = ["floor_concrete_mass_kg"]
            rec["v5_2_repair"] = (
                "R-K concrete reference re-joined to floor concrete "
                "(was floor_steel_mass_kg, the deck sheet)"
            )
            log.append({"repair": "R-K", "source": src, "project": proj,
                        "from_component": comp, "to_component": comp,
                        "from_reference_t": rec["reference_t"], "to_reference_t": rec["reference_t"],
                        "grade": "", "note": "material corrected Structural Steel -> Concrete; "
                                             "fields floor_steel_mass_kg -> floor_concrete_mass_kg"})
            out.append(rec)
            continue

        out.append(rec)
    return out, log


# ---------------------------------------------------------------------------
def build() -> None:
    ledger = json.loads((V51 / "FROZEN_REFERENCE_LEDGER.json").read_text())
    rerun = {p.name for p in (V52 / "raw_runs").iterdir()
             if p.is_dir() and (p / "summary_assemblies_ranked_mass.csv").exists()}
    if not rerun:
        raise SystemExit("no V5.2 raw runs found")

    records, repair_log = apply_reference_repairs(ledger["records"])

    cache: dict[str, list[dict]] = {}
    for spec_record in ledger["project_specs"]:
        case = spec_record["case"]
        if case in cache:
            continue
        path = V52 / "raw_runs" / case / "summary_assemblies_ranked_mass.csv"
        cache[case] = read_csv(path) if path.exists() else []

    selections: dict[tuple, dict] = {}
    candidates: list[dict] = []
    for spec_record in ledger["project_specs"]:
        spec = list(spec_record["spec"])
        # The V5.1 frozen withdrawal of the Hawkins PT proxy is retained: the
        # concrete option is a conventional RC building, not a PT one.
        if spec_record["source"] == "Hawkins" and "Concrete" in spec_record["project"]:
            spec = ["flat", "none", "concrete"]
        case = spec_record["case"]
        rows = cache[case]
        found = sorted(
            [r for r in rows if eligible(r) and typology_compatible(physical(r), tuple(spec))],
            key=lambda r: (rank(r), str(r["assembly_id"])),
        )
        exact = [r for r in found if physical(r) == tuple(spec)]
        selected = (exact or found)[0] if found else None
        equivalence_used = bool(selected is not None and physical(selected) != tuple(spec))
        reason = (
            "Physical floor/beam/column tuple (R-H equivalence {flat,drop}); "
            "minimum production rank then assembly ID; no reference quantity used."
            if found else
            "Analytical coverage: no eligible physical tuple " + "/".join(spec) + ". Present: "
            + ("; ".join(sorted({"/".join(physical(r)) for r in rows})) or "no completed ranked assemblies")
        )
        selections[(spec_record["source"], spec_record["project"])] = {
            **spec_record, "spec": spec, "selected": selected, "reason": reason,
            "in_rerun": case in rerun, "equivalence_used": equivalence_used,
            "current_path": f"outputs/validation_v5_2/raw_runs/{case}/summary_assemblies_ranked_mass.csv",
        }
        for r in rows:
            candidates.append(dict(
                source=spec_record["source"], project=spec_record["project"], case_id=case,
                assembly_id=r.get("assembly_id"), rank=rank(r) if rank(r) < math.inf else None,
                typology=r.get("structural_class"), physical="/".join(physical(r)),
                floor_variant=r.get("floor_variant"), beam_variant=r.get("beam_variant"),
                secondary_beam_variant=r.get("secondary_beam_variant"),
                column_variant=r.get("column_variant"),
                compatible=typology_compatible(physical(r), tuple(spec)),
                exact=physical(r) == tuple(spec),
                eligible=eligible(r), selected=r is selected,
            ))

    observations, seen = [], set()
    for item in records:
        rec = {k: v for k, v in item.items() if k != "source_row"}
        project = selections[(rec["source"], rec["project"])]
        selected, fields, ref = project["selected"], rec["fields"], rec["reference_t"]
        reason, prediction = rec.get("pre_exclusion") or "", None
        if not project["in_rerun"]:
            reason = "case_not_rerun_in_v5_2"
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
                reason, prediction = "duplicate_prediction_boundary", None
            else:
                seen.add(key)
        status = reason or "comparable"
        rec.update(
            status=status,
            exclusion_category=EXCLUSION_CATEGORY.get(status, "" if status == "comparable" else status),
            prediction_t=prediction,
            difference_t=prediction - ref if prediction is not None and ref else None,
            signed_error=(prediction - ref) / ref if prediction is not None and ref else None,
            ape=abs((prediction - ref) / ref) if prediction is not None and ref else None,
            included_in_metrics="YES" if status == "comparable" else "NO",
            normalization_area_m2=num(selected.get("normalization_area_m2") or selected.get("gfa_m2")) if selected else None,
            output_file=project["current_path"],
            assembly_id=selected.get("assembly_id") if selected else None,
            rank=rank(selected) if selected else None,
            output_fields="+".join(fields),
            structural_system=selected.get("structural_class") if selected else "/".join(project["spec"]),
            physical_tuple="/".join(project["spec"]),
            floor_variant=selected.get("floor_variant") if selected else "",
            beam_variant=selected.get("beam_variant") if selected else "",
            column_variant=selected.get("column_variant") if selected else "",
            r_h_equivalence_used=project["equivalence_used"],
            in_v5_2_rerun=project["in_rerun"],
            selection_reason=project["reason"],
        )
        observations.append(rec)

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "V5_2_validation_comparisons.csv", observations)
    _write_csv(OUT / "V5_2_selected_assembly_candidates.csv", candidates)
    _write_csv(OUT / "V5_2_REFERENCE_REPAIR_CHANGELOG.csv", repair_log)
    (OUT / "V5_2_validation_metrics.json").write_text(
        json.dumps(compute_metrics(observations), indent=2) + "\n"
    )
    scored = [o for o in observations if o["included_in_metrics"] == "YES"]
    print(f"observations {len(observations)}  scored {len(scored)}  "
          f"rerun cases {len(rerun)}  MdAPE {statistics.median(o['ape'] for o in scored)*100:.1f}%")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def _band(values: list[float], pct: float) -> float:
    return sum(1 for v in values if v <= pct) / len(values) if values else float("nan")


def compute_metrics(observations: list[dict]) -> dict:
    scored = [o for o in observations if o["included_in_metrics"] == "YES"]
    apes = [o["ape"] for o in scored]
    signed = [o["signed_error"] for o in scored]

    def group(key: str) -> dict:
        buckets: dict[str, list[float]] = defaultdict(list)
        for o in scored:
            buckets[str(o.get(key) or "")].append(o["ape"])
        return {k: {"n": len(v), "mdape_pct": statistics.median(v) * 100} for k, v in sorted(buckets.items())}

    by_case = group("case_id")
    by_source = group("source")
    return {
        "n_observations": len(observations),
        "n_scored": len(scored),
        "observation_mdape_pct": statistics.median(apes) * 100 if apes else None,
        "case_balanced_mdape_pct": statistics.median([v["mdape_pct"] for v in by_case.values()]) if by_case else None,
        "source_balanced_mdape_pct": statistics.median([v["mdape_pct"] for v in by_source.values()]) if by_source else None,
        "signed_bias_median_pct": statistics.median(signed) * 100 if signed else None,
        "signed_bias_mean_pct": (sum(signed) / len(signed)) * 100 if signed else None,
        "within_10_pct": _band(apes, 0.10),
        "within_20_pct": _band(apes, 0.20),
        "within_30_pct": _band(apes, 0.30),
        "by_source": by_source,
        "by_case": by_case,
        "by_material": group("material"),
        "by_component_class": group("component_class"),
        "by_structural_system": group("structural_system"),
        "status_counts": dict(Counter(o["status"] for o in observations)),
    }


if __name__ == "__main__":
    build()
