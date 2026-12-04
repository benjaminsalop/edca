"""Derive a per-case material-family pre-filter for the V5.2 rerun.

COMPUTATIONAL OPTIMISATION ONLY.  Nothing here changes candidate geometry,
loads, code checks, admission, quantities, ranking, the crosswalk, reference
boundaries or calibration.  It only declines to *generate* assemblies that the
frozen comparison selector could never choose.

Allowed families are derived exclusively from
  (a) the frozen project spec  (floor kind / primary-beam material / column
      material) in outputs/validation_v5_1/FROZEN_REFERENCE_LEDGER.json, and
  (b) the materials named by the deterministic crosswalk `fields` of that
      case's own non-pre-excluded reference rows,
plus one safety carve-out (c) proved by code reading, below.

No residual, reference quantity or error figure is consulted.

--------------------------------------------------------------------------
Safety argument (why a material pre-filter cannot change a scored prediction)
--------------------------------------------------------------------------
`build_assembly_rankings` has exactly four places where one candidate pool can
influence another assembly's result:

1. `beam_materials` / `col_materials` -- lists of the material families present.
   Removing a material removes the assemblies built from it; every surviving
   (floor group x beam material x column material) iteration is computed from
   its own per-material subset (`beam_by_mat`, `col_by_mat`) and is bit-identical.

2. `_max_sw_uls_steel_floors` -- the heaviest self-weight among floor groups
   whose OWN material_family is in {precast, composite, timber}, used ONLY as
   `max(_col_uls_load, ...)` when `col_mat == "steel"`.  Cast-in-place concrete
   floors are explicitly excluded from it in the source.  Consequences:
     - dropping CONCRETE floors can never change it;
     - dropping precast/composite/timber floors can only lower it, which could
       select a smaller STEEL column.
   Carve-out (c): whenever a case's retained column materials include `steel`,
   the floor filter retains {precast, composite, timber} and may drop only
   `concrete`.

3. `_floor_catalogue_max_span` -- keyed per system_family and feeding only the
   boolean diagnostic `floor_at_catalogue_upper_bound`.  A material filter drops
   whole families, so every retained family's value is unchanged, and the column
   is not consumed by any Phase 5-9 script.

4. `best_lateral` -- taken from the lateral pool.  Laterals are NEVER filtered.

Ranking: `rank` is a dense 1..N ordering by carbon.  Removing assemblies
renumbers it but preserves the relative order of the survivors, and the
comparison selector takes the MINIMUM rank among rows matching the spec, so the
selected row is unchanged.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "outputs/validation_v5_1/FROZEN_REFERENCE_LEDGER.json"
OUT = ROOT / "outputs/validation_v5_2/V5_2_FAMILY_PREFILTER.csv"

# Floor kind (physical tuple, element 0) -> the floor material_family that
# carries it in the catalogue.  Purely a catalogue fact.
FLOOR_KIND_MATERIAL = {
    "flat": "concrete", "drop": "concrete", "twoway": "concrete",
    "solid": "concrete", "pt": "concrete",
    "composite": "composite",
    "hollowcore": "precast", "doubletee": "precast", "plank": "precast",
    "beamblock": "precast", "waffle": "concrete",
    "clt": "timber", "timber": "timber",
    "unknown": None,          # never filter on an unknown kind
}
# R-H unified the beamless two-way class, so a 'flat' spec may select 'drop'
# and vice versa; both are concrete, so the material filter is unaffected.

STEEL_MAX_SW_MATERIALS = ("precast", "composite", "timber")
ALL_FLOOR_MATERIALS = ("concrete", "composite", "precast", "timber")
ALL_FRAME_MATERIALS = ("concrete", "steel", "timber")


def field_materials(fields: list[str]) -> dict[str, set[str]]:
    """Materials the crosswalk needs from each component role."""
    out = {"floor": set(), "beam": set(), "column": set()}
    for f in fields or []:
        if f.startswith("total_"):
            # A total_* reference sums one material across the parts of the
            # SELECTED assembly.  It cannot require a material the assembly
            # does not already contain, so it adds no constraint of its own.
            continue
        if f.startswith("floor_"):
            role, mat = "floor", f[len("floor_"):].replace("_mass_kg", "")
        elif f.startswith(("primary_beam_", "secondary_beam_")):
            role = "beam"
            mat = f.split("_beam_", 1)[1].replace("_mass_kg", "")
        elif f.startswith("column_"):
            role, mat = "column", f[len("column_"):].replace("_mass_kg", "")
        else:
            continue
        if mat in ("concrete", "steel", "timber", "screed", "pt", "rebar"):
            # screed/pt/rebar are carried BY a structural material family, not
            # separate families; map them onto the family that produces them.
            mat = {"screed": "concrete", "pt": "concrete", "rebar": "concrete"}.get(mat, mat)
            out[role].add(mat)
    return out


def derive() -> list[dict]:
    ledger = json.loads(LEDGER.read_text())
    by_project = {}
    for rec in ledger["records"]:
        by_project.setdefault((rec["source"], rec["project"]), []).append(rec)

    rows = []
    for spec_record in ledger["project_specs"]:
        spec = list(spec_record["spec"])
        if spec_record["source"] == "Hawkins" and "Concrete" in spec_record["project"]:
            spec = ["flat", "none", "concrete"]      # frozen V5.1 override
        kind, beam_mat, col_mat = spec
        recs = by_project.get((spec_record["source"], spec_record["project"]), [])

        floors, beams, cols = set(), set(), set()
        basis = []

        # (a) the frozen spec
        fm = FLOOR_KIND_MATERIAL.get(kind)
        if fm is None:
            floors |= set(ALL_FLOOR_MATERIALS)
            basis.append(f"floor kind '{kind}' unmapped -> no floor filter")
        else:
            floors.add(fm)
            basis.append(f"spec floor kind '{kind}' -> {fm}")
        if beam_mat in ALL_FRAME_MATERIALS:
            beams.add(beam_mat)
            basis.append(f"spec primary-beam material '{beam_mat}'")
        elif beam_mat == "none":
            basis.append("spec has no primary beam")
        else:
            beams |= set(ALL_FRAME_MATERIALS)
            basis.append(f"spec beam material '{beam_mat}' unmapped -> no beam filter")
        if col_mat in ALL_FRAME_MATERIALS:
            cols.add(col_mat)
            basis.append(f"spec column material '{col_mat}'")
        else:
            cols |= set(ALL_FRAME_MATERIALS)
            basis.append(f"spec column material '{col_mat}' unmapped -> no column filter")

        # (b) every material the crosswalk asks for on a scored row
        for rec in recs:
            if rec.get("pre_exclusion"):
                continue
            need = field_materials(rec.get("fields") or [])
            if need["floor"]:
                mapped = {m for m in need["floor"] if m in ALL_FLOOR_MATERIALS}
                if mapped - floors:
                    basis.append(f"crosswalk floor material(s) {sorted(mapped - floors)} "
                                 f"from '{rec['component'][:40]}'")
                floors |= mapped
            if need["beam"] - beams:
                basis.append(f"crosswalk beam material(s) {sorted(need['beam'] - beams)} "
                             f"from '{rec['component'][:40]}'")
            beams |= need["beam"]
            if need["column"] - cols:
                basis.append(f"crosswalk column material(s) {sorted(need['column'] - cols)} "
                             f"from '{rec['component'][:40]}'")
            cols |= need["column"]

        # (c) steel-column carve-out for _max_sw_uls_steel_floors
        carve = False
        if "steel" in cols:
            missing = set(STEEL_MAX_SW_MATERIALS) - floors
            if missing:
                carve = True
                basis.append(f"CARVE-OUT: steel columns retained, so floors "
                             f"{sorted(missing)} retained to preserve "
                             f"_max_sw_uls_steel_floors")
            floors |= set(STEEL_MAX_SW_MATERIALS)

        # A filter that removes nothing is not applied at all.
        floor_filter = sorted(floors) if set(floors) != set(ALL_FLOOR_MATERIALS) else []
        beam_filter = sorted(beams) if beams and set(beams) != set(ALL_FRAME_MATERIALS) else []
        col_filter = sorted(cols) if cols and set(cols) != set(ALL_FRAME_MATERIALS) else []

        rows.append(dict(
            case_id=spec_record["case"], source=spec_record["source"],
            project=spec_record["project"],
            reference_system="/".join(spec),
            allowed_floor_families=";".join(floor_filter) or "(all - no filter)",
            allowed_beam_families=";".join(beam_filter) or "(all - no filter)",
            allowed_column_families=";".join(col_filter) or "(all - no filter)",
            allowed_lateral_families="(all - laterals are never filtered)",
            steel_max_sw_carveout_applied=carve,
            basis=" | ".join(basis),
        ))
    return rows


def cli_flags(row: dict) -> list[str]:
    """The existing, frozen production CLI flags that implement this filter."""
    flags: list[str] = []
    for key, flag in (("allowed_floor_families", "--floor-material-family"),
                      ("allowed_beam_families", "--primary-beam-material-family"),
                      ("allowed_beam_families", "--secondary-beam-material-family"),
                      ("allowed_column_families", "--column-material-family")):
        value = row[key]
        if value.startswith("(all"):
            continue
        for material in value.split(";"):
            flags += [flag, material]
    return flags


def union_by_case(rows: list[dict]) -> list[dict]:
    """A case run can serve SEVERAL project specs (Warneford runs 7-8 typologies
    in one case).  Keying the filter by case_id alone let a later spec overwrite
    an earlier one and produced a filter too narrow for the other typologies.
    Union every spec that shares a case_id, and never filter a multi-spec case
    on a dimension where its specs disagree.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[r["case_id"]].append(r)
    out = []
    for case, members in groups.items():
        if len(members) == 1:
            out.append(members[0])
            continue
        merged = dict(members[0])
        merged["reference_system"] = "; ".join(sorted({m["reference_system"] for m in members}))
        for key in ("allowed_floor_families", "allowed_beam_families",
                    "allowed_column_families"):
            if any(m[key].startswith("(all") for m in members):
                merged[key] = "(all - no filter)"
                continue
            merged[key] = ";".join(sorted({v for m in members for v in m[key].split(";")}))
        merged["steel_max_sw_carveout_applied"] = any(
            m["steel_max_sw_carveout_applied"] for m in members)
        merged["basis"] = (f"UNION of {len(members)} project specs sharing case '{case}' "
                           "(a single run serves several typologies) | "
                           + " || ".join(m["basis"] for m in members))
        out.append(merged)
    return sorted(out, key=lambda r: r["case_id"])


def main() -> int:
    rows = union_by_case(derive())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["cli_flags"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "cli_flags": " ".join(cli_flags(r))})
    filtered = sum(1 for r in rows if not r["allowed_floor_families"].startswith("(all")
                   or not r["allowed_beam_families"].startswith("(all")
                   or not r["allowed_column_families"].startswith("(all"))
    print(json.dumps({"cases": len(rows), "cases_with_a_filter": filtered,
                      "carveouts": sum(1 for r in rows if r["steel_max_sw_carveout_applied"])},
                     indent=2))
    for r in rows[:6]:
        print(f"  {r['case_id']:26s} {r['reference_system']:24s} "
              f"floor={r['allowed_floor_families']:38s} "
              f"beam={r['allowed_beam_families']:18s} col={r['allowed_column_families']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
