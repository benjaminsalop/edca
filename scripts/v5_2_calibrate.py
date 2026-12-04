"""V5.2 calibration: atoms, unchanged-V5.1 transfer test, and a fresh V5.2 fit.

Phase 7 (transfer)   apply the V5.1 Pass-2 parameter vector UNCHANGED to V5.2
                     predictions.  Diagnostic only; nothing is refitted.
Phase 8 (refit)      re-evaluate every calibration family after the analytical
                     repairs.  A factor whose underlying defect has now been
                     repaired does not survive merely because it used to reduce
                     error (pre-registration Amendment 01 A01.5).

Holdouts are designated before fitting and are never used to choose a value.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V52 = ROOT / "outputs/validation_v5_2"
OUT = ROOT / "outputs/industry_calibration_v5_2"
COMP = (V52 / "V5_2_validation_comparisons_reconciled.csv"
        if (V52 / "V5_2_validation_comparisons_reconciled.csv").exists()
        else V52 / "V5_2_validation_comparisons.csv")

sys.path.insert(0, str(ROOT))
from scripts import pass2_calibrate as p2  # noqa: E402  (read-only: bounds + machinery)

HOLDOUTS = list(p2.HOLDOUTS)          # Hawkins, Kumar, UCSB — unchanged from Pass 2
A_PRIORI = dict(p2.A_PRIORI)
E, X = p2.E, p2.X

PARTS = ["floor", "primary_beam", "secondary_beam", "column", "lateral"]
MATS = ["concrete", "rebar", "steel", "timber", "pt", "screed"]
TOTALMAP = {"total_concrete_mass_kg": "concrete", "total_rebar_mass_kg": "rebar",
            "total_structural_steel_mass_kg": "steel", "total_timber_mass_kg": "timber",
            "total_pt_mass_kg": "pt", "total_screed_mass_kg": "screed"}
KEEP = ["assembly_id", "structural_class", "floor_family", "floor_variant", "beam_variant",
        "secondary_beam_variant", "column_variant", "normalization_area_m2", "gfa_m2"] + \
       [f"{p}_{m}_mass_kg" for p in PARTS for m in MATS] + list(TOTALMAP) + \
       ["total_material_mass_kg"]

# ── V5.2 re-evaluated bounds ────────────────────────────────────────────────
# Only the entries whose STATED MECHANISM was changed by a V5.2 repair are
# overridden; everything else inherits the Pass-2 professional bounds unchanged
# so the two fits remain comparable.
BOUNDS = dict(p2.BOUNDS)
BOUNDS["beam_concrete"] = (
    "multiplicative", 0.40, 1.05, 1.0, E,
    "no professional range: an early-design sizing bias, not a practice allowance",
    "EDCA sizes every beam from the governing bay and applies that section to all beam "
    "lines. V5.2 REMOVES the second mechanism Pass 2 cited: integral-band bookkeeping "
    "cannot double-count slab concrete because band candidates (b>h) fail closed and are "
    "never admitted (repair R-F). V5.2 also removes the forced max(1, ...) secondary-beam "
    "line (R-E). The remaining mechanism is governing-bay section reuse alone.",
    "Cross-paper over-prediction in Hart, Hafez and Belizario; magnitude fitted on "
    "development papers only.")
BOUNDS["beam_rebar"] = (
    "multiplicative", 0.15, 1.05, 1.0, E,
    "no professional range: bounded below by the ratio of a curtailed schedule to a "
    "uniform peak-As schedule",
    "EDCA still extends the peak (support or midspan) As over the whole member and links "
    "at the peak spacing throughout — repair R-G was WITHDRAWN by Amendment 01, so this "
    "simplification remains in force and a factor here compensates a KNOWN, DISCLOSED "
    "simplification rather than an industry allowance. What HAS been repaired is the link "
    "quantity itself: R-C removed an exact 2.00x over-count of stirrup steel and R-D "
    "replaced a hard-coded 400 mm stirrup leg with the real section geometry. Any V5.1 "
    "factor magnitude that was absorbing the link defect must therefore shrink.",
    "Mechanism is EC2 9.2.1.3 / ACI 318-19 9.7.3 curtailment and 9.7.6 link spacing; the "
    "magnitude is fitted on development papers and is empirical.")
BOUNDS["floor_concrete_pt"] = (
    "multiplicative", 1.00, 1.30, 1.0, X,
    "PT flat slab span/38-span/45 => up to +20% thickness",
    "Pass 2 justified this by 'EDCA's PT thickness grid rounds inward'. Repair R-B removed "
    "that inward rounding: the grid is now bounded below by the PTI/ACI 423 span/45 "
    "guidance seed and can no longer admit an unverified sub-seed thickness. The residual "
    "mechanism is only that built PT slabs sit toward the thicker end of the span/depth "
    "band for punching and serviceability.",
    "Concrete Society TR43 / PTI span-depth ranges for unbonded PT flat slabs.")
BOUNDS["column_concrete"] = (
    "multiplicative", 0.80, 1.20, 1.0, X,
    "practical column sizing; EDCA already close to unity",
    "Column cross-sections follow a coarse practical grid. V5.2 repair R-A additionally "
    "prevents an EC2-detailed section being issued for an ACI-verified project, which was "
    "displacing column concrete by (350/457)^2 = 0.586 in ASCE cases.",
    "Concrete Centre indicative column sizes.")
for _mat in ("concrete", "rebar"):
    for _kind in ("flat", "twoway", "solid"):
        BOUNDS[f"floor_{_mat}_{_kind}"] = BOUNDS[f"floor_{_mat}_cip"]

MODEL_A = [g for g, b in BOUNDS.items() if b[4] == X and not g.endswith(("_flat", "_twoway", "_solid"))]
MODEL_B = [g for g in BOUNDS if not g.endswith(("_flat", "_twoway", "_solid"))]
MODEL_C = [g for g in BOUNDS if not g.endswith("_cip")]


def _patched(fn):
    """Run a pass2 function against the V5.2 BOUNDS table."""
    def wrapper(*a, **k):
        saved = p2.BOUNDS
        p2.BOUNDS = BOUNDS
        try:
            return fn(*a, **k)
        finally:
            p2.BOUNDS = saved
    return wrapper


group_of, predict, score, direction_bounds, fit = (
    p2.group_of, _patched(p2.predict), _patched(p2.score),
    _patched(p2.direction_bounds), _patched(p2.fit))


# ── atoms ───────────────────────────────────────────────────────────────────
def build_atoms() -> list[dict[str, Any]]:
    rows = [r for r in csv.DictReader(COMP.open(encoding="utf-8-sig"))
            if r["status"] == "comparable"]
    tables: dict[str, pd.DataFrame] = {}
    for path in sorted({r["output_file"] for r in rows}):
        frame = pd.read_csv(ROOT / path, low_memory=False)
        tables[path] = frame[[c for c in KEEP if c in frame.columns]].set_index("assembly_id")

    def value(assembly, name):
        try:
            v = float(assembly.get(name))
        except (TypeError, ValueError):
            return 0.0
        return v if math.isfinite(v) else 0.0

    out, mismatches = [], []
    for row in rows:
        assembly = tables[row["output_file"]].loc[int(row["assembly_id"])]
        atoms: dict[str, float] = defaultdict(float)
        for field in row["output_fields"].split("+"):
            if field in TOTALMAP:
                mat = TOTALMAP[field]
                for p in PARTS:
                    atoms[f"{p}|{mat}"] += value(assembly, f"{p}_{mat}_mass_kg")
            elif field == "total_material_mass_kg":
                for p in PARTS:
                    for m in MATS:
                        atoms[f"{p}|{m}"] += value(assembly, f"{p}_{m}_mass_kg")
            else:
                part = "_".join(field.split("_")[:2]) if field.startswith(
                    ("primary_beam", "secondary_beam")) else field.split("_")[0]
                mat = field[len(part) + 1:].replace("_mass_kg", "")
                atoms[f"{part}|{mat}"] += value(assembly, field)
        total = sum(atoms.values()) / 1000.0
        if not math.isclose(total, float(row["prediction_t"]), rel_tol=1e-9, abs_tol=1e-9):
            mismatches.append((row["observation_id"], "SUM"))
        out.append(dict(
            observation_id=row["observation_id"], source=row["source"], project=row["project"],
            case_id=row["case_id"], component=row["component"],
            component_class=row["component_class"], material=row["material"],
            structural_system=row["structural_system"], output_fields=row["output_fields"],
            assembly_id=row["assembly_id"], output_file=row["output_file"],
            floor_variant=str(assembly.get("floor_variant") or ""),
            floor_family=str(assembly.get("floor_family") or ""),
            area_m2=value(assembly, "normalization_area_m2") or value(assembly, "gfa_m2"),
            reference_t=float(row["reference_t"]), raw_prediction_t=float(row["prediction_t"]),
            raw_signed=float(row["signed_error"]), raw_ape=float(row["ape"]),
            atoms={k: v for k, v in atoms.items() if v > 0}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "_v5_2_atoms.json").write_text(json.dumps(out, indent=1) + "\n")
    if mismatches:
        print(f"WARNING atom-sum mismatches: {len(mismatches)}")
    return out


def main() -> int:
    rows = build_atoms()
    development = [r for r in rows if r["source"] not in HOLDOUTS and r["source"] not in A_PRIORI]
    holdout = [r for r in rows if r["source"] in HOLDOUTS]
    excluded = [r for r in rows if r["source"] in A_PRIORI]
    neutral = {g: BOUNDS[g][3] for g in BOUNDS}

    v51 = json.loads((ROOT / "outputs/industry_calibration_v5_1_pass2/_models.json").read_text())
    transfer_params = {k: float(v) for k, v in v51["models"]["C"]["params"].items()}
    transfer_split = bool(v51["models"]["C"]["split"])

    result: dict[str, Any] = dict(
        population=dict(scored=len(rows), development=len(development),
                        holdout=len(holdout), a_priori_excluded=len(excluded),
                        development_papers=sorted({r["source"] for r in development}),
                        holdout_papers=sorted({r["source"] for r in holdout})),
        holdouts=HOLDOUTS, a_priori=A_PRIORI,
        raw=dict(all=score(rows, neutral),
                 development=score(development, neutral) if development else {},
                 holdout=score(holdout, neutral) if holdout else {}),
        transfer_v5_1_pass2_unchanged=dict(
            parameters=transfer_params, split=transfer_split,
            all=score(rows, transfer_params, transfer_split),
            development=score(development, transfer_params, transfer_split) if development else {},
            holdout=score(holdout, transfer_params, transfer_split) if holdout else {}),
    )

    models = {}
    if development:
        for name, groups in (("A", MODEL_A), ("B", MODEL_B), ("C", MODEL_C)):
            split = name in p2.SPLIT
            params, trace, limits = fit(development, groups, split=split)
            models[name] = dict(
                params=params, split=split,
                limits={g: dict(lower=v[0], upper=v[1], dominant_median_ratio=v[2],
                                dominant_rows=v[3]) for g, v in limits.items()},
                active=[g for g, v in params.items() if abs(v - BOUNDS[g][3]) > 1e-9],
                development=score(development, params, split),
                holdout=score(holdout, params, split) if holdout else {},
                all=score(rows, params, split))
    result["models"] = models
    (OUT / "V5_2_CALIBRATION_MODELS.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: result[k] for k in ("population", "raw",
                                             "transfer_v5_1_pass2_unchanged")},
                     indent=2, default=str)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
