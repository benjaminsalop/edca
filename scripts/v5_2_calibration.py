"""V5.2 calibration: atom decomposition, unchanged-V5.1 transfer, and refit.

Phase 7 applies the frozen V5.1 Pass-2 parameters to V5.2 *without refitting*,
as a diagnostic transfer test.  Phase 8 refits with the same machinery, bounds,
complexity penalty and paper-balanced objective, importing
``scripts/pass2_calibrate.py`` rather than restating any of it.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V52 = ROOT / "outputs/validation_v5_2"
RAW = V52 / "V5_2_validation_comparisons.csv"
OUT = V52

_spec = importlib.util.spec_from_file_location("pass2", ROOT / "scripts/pass2_calibrate.py")
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)

PARTS = ["floor", "primary_beam", "secondary_beam", "column", "lateral"]
MATS = ["concrete", "rebar", "steel", "timber", "pt", "screed"]
TOTALMAP = {"total_concrete_mass_kg": "concrete", "total_rebar_mass_kg": "rebar",
            "total_structural_steel_mass_kg": "steel", "total_timber_mass_kg": "timber",
            "total_pt_mass_kg": "pt", "total_screed_mass_kg": "screed"}
KEEP = ["assembly_id", "structural_class", "floor_family", "floor_variant", "beam_variant",
        "secondary_beam_variant", "column_variant", "normalization_area_m2", "gfa_m2"] + \
       [f"{p}_{m}_mass_kg" for p in PARTS for m in MATS] + list(TOTALMAP) + ["total_material_mass_kg"]


def _v(assembly, name):
    v = assembly.get(name)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def build_atoms() -> list[dict]:
    rows = [r for r in csv.DictReader(RAW.open(encoding="utf-8-sig")) if r["status"] == "comparable"]
    tables = {}
    for path in sorted({r["output_file"] for r in rows}):
        frame = pd.read_csv(ROOT / path, low_memory=False)
        tables[path] = frame[[c for c in KEEP if c in frame.columns]].set_index("assembly_id")
    out, mismatches = [], []
    for row in rows:
        assembly = tables[row["output_file"]].loc[int(row["assembly_id"])]
        atoms: dict[str, float] = {}
        for field in row["output_fields"].split("+"):
            if field in TOTALMAP:
                mat = TOTALMAP[field]
                for p in PARTS:
                    atoms[f"{p}|{mat}"] = atoms.get(f"{p}|{mat}", 0.0) + _v(assembly, f"{p}_{mat}_mass_kg")
            elif field == "total_material_mass_kg":
                for p in PARTS:
                    for m in MATS:
                        atoms[f"{p}|{m}"] = atoms.get(f"{p}|{m}", 0.0) + _v(assembly, f"{p}_{m}_mass_kg")
            else:
                part = "_".join(field.split("_")[:2]) if field.startswith(("primary_beam", "secondary_beam")) \
                    else field.partition("_")[0]
                mat = field[len(part) + 1:].replace("_mass_kg", "")
                atoms[f"{part}|{mat}"] = atoms.get(f"{part}|{mat}", 0.0) + _v(assembly, field)
        total = sum(atoms.values()) / 1000.0
        if not math.isclose(total, float(row["prediction_t"]), rel_tol=1e-9, abs_tol=1e-9):
            mismatches.append(row.get("observation_id"))
        out.append(dict(
            observation_id=row.get("observation_id"), source=row["source"], project=row["project"],
            case_id=row["case_id"], component=row["component"], component_class=row.get("component_class"),
            material=row["material"], structural_system=row["structural_system"],
            physical_tuple=row["physical_tuple"], output_fields=row["output_fields"],
            assembly_id=row["assembly_id"], output_file=row["output_file"],
            floor_variant=str(assembly.get("floor_variant") or ""),
            floor_family=str(assembly.get("floor_family") or ""),
            area_m2=_v(assembly, "normalization_area_m2") or _v(assembly, "gfa_m2"),
            reference_t=float(row["reference_t"]), raw_prediction_t=float(row["prediction_t"]),
            raw_signed=float(row["signed_error"]), raw_ape=float(row["ape"]),
            atoms={k: v for k, v in atoms.items() if v > 0}))
    (OUT / "_v5_2_atoms.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"atoms: {len(out)} rows, {len(mismatches)} reconstruction mismatches")
    return out


def frozen_v5_1_parameters() -> dict[str, float]:
    params = {}
    with (ROOT / "outputs/industry_calibration_v5_1_pass2"
          / "INDUSTRY_CALIBRATION_PASS2_PARAMETERS.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            params[r["group"]] = float(r["final_value"])
    return params


def main() -> None:
    rows = build_atoms()
    baseline = {g: p2.BOUNDS[g][3] for g in p2.BOUNDS}
    frozen_params = frozen_v5_1_parameters()
    # The frozen Pass-2 release used the split floor groups (model C).
    split = any(g.endswith(("_flat", "_twoway", "_solid")) for g in frozen_params)

    development = [r for r in rows if r["source"] not in p2.HOLDOUTS and r["source"] not in p2.A_PRIORI]
    holdout = [r for r in rows if r["source"] in p2.HOLDOUTS]
    excluded = [r for r in rows if r["source"] in p2.A_PRIORI]

    result = {
        "population": {"rows": len(rows), "development": len(development),
                       "holdout": len(holdout), "a_priori_excluded": len(excluded),
                       "holdout_papers": p2.HOLDOUTS,
                       "development_papers": sorted({r["source"] for r in development})},
        "phase7_transfer_unchanged_v5_1_pass2": {
            "parameters": frozen_params,
            "all_rows": p2.score(rows, frozen_params, split),
            "development": p2.score(development, frozen_params, split) if development else None,
            "holdout": p2.score(holdout, frozen_params, split) if holdout else None,
        },
        "v5_2_raw": {
            "all_rows": p2.score(rows, baseline, split),
            "development": p2.score(development, baseline, split) if development else None,
            "holdout": p2.score(holdout, baseline, split) if holdout else None,
        },
    }

    if development:
        for name, groups in (("A", p2.MODEL_A), ("B", p2.MODEL_B), ("C", p2.MODEL_C)):
            s = name in p2.SPLIT
            params, trace, limits = p2.fit(development, groups, split=s)
            result.setdefault("phase8_refit", {})[name] = {
                "split_floor_groups": s,
                "active": {g: v for g, v in params.items() if abs(v - p2.BOUNDS[g][3]) > 1e-9},
                "parameters": params,
                "evidence_bounds": {g: dict(lower=v[0], upper=v[1], dominant_median_ratio=v[2],
                                            dominant_rows=v[3]) for g, v in limits.items()},
                "development": p2.score(development, params, s),
                "holdout": p2.score(holdout, params, s) if holdout else None,
                "all_rows": p2.score(rows, params, s),
            }

    (OUT / "V5_2_CALIBRATION_RESULTS.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "phase8_refit"}, indent=2, default=str)[:2500])


if __name__ == "__main__":
    main()
