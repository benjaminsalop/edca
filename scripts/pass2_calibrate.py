"""INDUSTRY CALIBRATION V5.1 — PASS 2: bounded engineering calibration.

Every structural component is in scope.  Factors act on the per-component mass
atoms of the selected assembly, so a bundled reference boundary is calibrated
component by component rather than in aggregate.

Holdouts are designated BEFORE any fitting and are never used to choose a
parameter value.
"""
from __future__ import annotations

import json, math, statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/industry_calibration_v5_1_pass2"

# Designated before fitting; never used to choose a parameter value.
HOLDOUTS = ["Hawkins", "Kumar", "UCSB"]

# A priori methodology/population exclusions, carried over from Pass 1. These are
# NOT component exclusions - every structural component stays in scope.
A_PRIORI = {
    "Belizario": "hypothetical cross-model parametric study, not a built-project take-off; "
                 "its synthetic option-cases would dominate any equally-weighted fit",
    "Gu": "unresolved decking reference boundary (+181% on a provisional control)",
    "Chen": "2 comparable observations", "Robertson": "2 comparable observations",
    "AlNajjar": "1 comparable observation",
}

E, X = "EMPIRICAL DEVELOPMENT CALIBRATION", "EXTERNALLY BOUNDED, EMPIRICALLY SELECTED"

# group -> (form, lower, upper, neutral, kind, industry_range, mechanism, evidence)
BOUNDS: dict[str, tuple] = {
    "floor_concrete_cip": ("multiplicative", 0.80, 1.05, 1.0, X, "flat/two-way slab depth span/28-span/36 => +/-15% on thickness",
        "EDCA selects the next admissible slab thickness on a coarse grid and rounds up; practical schemes sit lower in the span/depth band.",
        "Concrete Centre Economic Concrete Frame Elements span/depth guidance; IStructE EC2 Manual preliminary slab depths."),
    "floor_rebar_cip": ("multiplicative", 0.70, 1.05, 1.0, X, "in-situ slab reinforcement 90-130 kg/m3",
        "EDCA provides design As across the full panel; scheduled slabs use curtailed support/middle strips and rationalised bar sizes.",
        "Concrete Centre indicative slab reinforcement rates (flat slab ~100-130 kg/m3, two-way ~90-130 kg/m3)."),
    "floor_concrete_composite": ("multiplicative", 1.00, 1.65, 1.0, X, "composite slab concrete +5-15% (ponding/deflection allowance); historical fitted factor 1.646",
        "Concrete placed on a profiled deck exceeds the nominal slab volume because the deck deflects under wet concrete (ponding) and the flutes are filled.",
        "SCI composite slab guidance on ponding allowance; historical Calibration_Industry factor composite_slab_concrete_general = 1.646 (empirical evidence, upper bound only)."),
    "floor_concrete_pt": ("multiplicative", 1.00, 1.30, 1.0, X, "PT flat slab span/38-span/45 => up to +20% thickness",
        "EDCA's PT thickness grid rounds inward; built PT slabs commonly sit at the thicker end for punching and serviceability.",
        "Concrete Society TR43 / PTI span-depth ranges for unbonded PT flat slabs."),
    "floor_rebar_pt": ("multiplicative", 1.00, 1.45, 1.0, X, "bonded mild steel in PT slabs 0.075% Ac minimum plus practical top steel over columns",
        "EDCA schedules the minimum bonded reinforcement; practice adds column-strip top steel and integrity bars.",
        "ACI 318-19 8.6.2.3 minimum bonded reinforcement; TR43 detailing of unbonded slabs."),
    "floor_pt": ("multiplicative", 1.00, 1.45, 1.0, X, "unbonded PT flat slab tendon 4-6 kg/m2; plus stressing tails and anchorages",
        "EDCA computes in-span balanced-load strand only; supplied strand includes stressing tails, anchorage overlength and practical tendon-spacing rounding.",
        "PTI unbonded monostrand practice; TR43 typical tendon intensities."),
    "floor_rebar_composite": ("additive_area", 0.0, 3.02, 0.0, X, "BS 4483 fabric A142 = 2.22 kg/m2 to A193 = 3.02 kg/m2",
        "Composite slabs carry anti-crack fabric over the deck in addition to designed reinforcement.",
        "BS 4483 fabric masses; SCI composite slab guidance specifying A142 as the conventional minimum."),
    "floor_timber": ("multiplicative", 1.00, 1.80, 1.0, X, "CLT floors are commonly vibration-governed, giving panel depths above the strength requirement",
        "EDCA sizes CLT panels on strength/deflection; built mass-timber floors are routinely deeper because footfall vibration governs.",
        "CLT Handbook and TRADA guidance that vibration governs mass-timber floor depth at typical office spans."),
    "floor_steel": ("multiplicative", 0.95, 1.10, 1.0, X, "profiled deck is a supplied sheet product; only a small laps/wastage allowance applies",
        "Deck sheets are quantified directly; only side-lap and cutting wastage is added.",
        "Manufacturer deck weight tables (Vulcraft, ComFlor); conventional 5% sheet wastage."),
    "floor_screed": ("multiplicative", 1.00, 1.30, 1.0, E, "no independent range established (2 observations, 1 paper)",
        "Screed/topping thickness convention differs between references.", "Insufficient cross-paper support; held at unity unless the fit demands it."),
    "beam_concrete": ("multiplicative", 0.40, 1.05, 1.0, E, "no professional range: this is an early-design sizing bias, not a practice allowance",
        "EDCA sizes every beam from the governing bay and applies it to all beam lines, and its integral-band bookkeeping counts slab-band concrete that a rationalised scheme shares with the slab. The result is a stable early-design inflation of beam concrete.",
        "Cross-paper: the same over-prediction appears in Hart, Hafez and Belizario."),
    "beam_rebar": ("multiplicative", 0.15, 1.05, 1.0, E, "no professional range: bounded below by the ratio of a curtailed schedule to a uniform peak-As schedule",
        "EDCA extends the peak (support or midspan) As over the whole member length and adds links at the peak spacing throughout. A real bar schedule curtails top steel to about a quarter-span each side of the support, curtails bottom steel toward the supports, and relaxes link spacing away from the shear peak. Applying peak As over the full length can overstate a schedule several-fold.",
        "Mechanism is EC2 9.2.1.3 / ACI 318 9.7.3 curtailment and 9.7.6 link spacing; the magnitude is fitted on development papers and is therefore empirical."),
    "beam_steel": ("multiplicative", 1.00, 1.15, 1.0, X, "SCI connections and fittings allowance 5-10% simple, up to 15% moment frames",
        "Net rolled-section mass excludes end plates, cleats, splices, base plates, stiffeners and bolts.",
        "SCI / steelconstruction.info cost-planning connection allowance."),
    "beam_timber": ("multiplicative", 1.00, 2.00, 1.0, E, "no independent range; glulam beams are commonly vibration/deflection governed",
        "EDCA sizes glulam beams on strength; built mass-timber beams are deeper for vibration and for fire charring sacrificial depth.",
        "Cross-paper under-prediction in Warneford, Pierobon, Liang, Hart and Chen; magnitude fitted."),
    "column_concrete": ("multiplicative", 0.80, 1.20, 1.0, X, "practical column sizing; EDCA already close to unity",
        "Column cross-sections follow a coarse practical grid.", "Concrete Centre indicative column sizes."),
    "column_rebar": ("multiplicative", 0.50, 1.30, 1.0, X, "RC column longitudinal steel 1-4% of gross area (ACI 318-19 10.6.1.1 minimum 1%); EDCA applies a uniform 240 kg/m3 (~3.1%)",
        "EDCA applies one uniform reinforcement intensity to every column; practice varies it with load, so a single intensity at the congested end of the range over-provides for lightly loaded frames.",
        "ACI 318-19 10.6.1.1; EC2 9.5.2; Concrete Centre indicative column reinforcement rates."),
    "column_steel": ("multiplicative", 1.00, 1.15, 1.0, X, "SCI connections and fittings allowance 5-10%",
        "Excludes base plates, splice plates and bolts.", "SCI / steelconstruction.info."),
    "column_timber": ("multiplicative", 1.00, 2.00, 1.0, E, "no independent range; glulam columns are sized on practical section families",
        "EDCA sizes glulam columns on axial strength; built columns follow a coarser section family and carry fire charring depth.",
        "Cross-paper under-prediction in Warneford, Pierobon, Liang, Chen; magnitude fitted."),
    "lateral_concrete": ("multiplicative", 1.0, 1.0, 1.0, E, "single observation; no calibration attempted", "n/a", "n/a"),
}

for _mat in ("concrete", "rebar"):
    for _kind in ("flat", "twoway", "solid"):
        BOUNDS[f"floor_{_mat}_{_kind}"] = BOUNDS[f"floor_{_mat}_cip"]

MODEL_A = [g for g, b in BOUNDS.items() if b[4] == X and not g.endswith(("_flat", "_twoway", "_solid"))]
MODEL_B = [g for g in BOUNDS if not g.endswith(("_flat", "_twoway", "_solid"))]
MODEL_C = [g for g in BOUNDS if not g.endswith("_cip")]
SPLIT = {"C"}
GRID = 0.01


def group_of(atom: str, row: dict[str, Any], split: bool = False) -> str:
    part, mat = atom.split("|")
    if part in ("primary_beam", "secondary_beam"):
        part = "beam"
    if part == "floor" and mat in ("concrete", "rebar"):
        fam = (row["floor_family"] + " " + row["floor_variant"]).lower()
        kind = ("composite" if any(t in fam for t in ("vulcraft", "comflor", "smd", "composite", "deck"))
                else "precast" if any(t in fam for t in ("hollow", "double", "dt10", "durastress", "coreslab", "milbank", "bb_"))
                else "pt" if "pt_" in fam else "cip")
        if kind == "precast":
            kind = "cip"  # precast floors share the in-situ concrete/rebar group (few rows)
        if split and kind == "cip":
            variant = row["floor_variant"].lower()
            kind = ("twoway" if "twoway" in variant or "2way" in variant
                    else "flat" if "flat" in variant or "drop" in variant
                    else "solid")
        return f"floor_{mat}_{kind}"
    return f"{part}_{mat}"


def predict(row: dict[str, Any], params: dict[str, float], split: bool = False) -> float:
    total = 0.0
    for atom, mass in row["atoms"].items():
        group = group_of(atom, row, split)
        spec = BOUNDS.get(group)
        if spec and spec[0] == "multiplicative":
            total += mass * params.get(group, 1.0)
        else:
            total += mass
    if "floor_rebar_composite" in params and row["area_m2"]:
        if any(group_of(a, row, split) == "floor_rebar_composite" for a in row["atoms"]):
            total += params["floor_rebar_composite"] * row["area_m2"]
    return total / 1000.0


def score(rows: list[dict[str, Any]], params: dict[str, float], split: bool = False) -> dict[str, Any]:
    per_paper: dict[str, list[float]] = defaultdict(list)
    per_case: dict[str, list[float]] = defaultdict(list)
    signed, ape = [], []
    for row in rows:
        q = predict(row, params, split)
        ref = row["reference_t"]
        s = (q - ref) / ref
        a = abs(s)
        per_paper[row["source"]].append(a)
        per_case[row["case_id"]].append(a)
        signed.append(s)
        ape.append(a)
    paper_balanced = statistics.fmean(statistics.median(v) for v in per_paper.values())
    case_balanced = statistics.fmean(statistics.median(v) for v in per_case.values())
    return dict(paper_balanced=paper_balanced, case_balanced=case_balanced,
                observation_mdape=statistics.median(ape), bias=statistics.fmean(signed),
                within_20=statistics.fmean(a <= 0.20 for a in ape),
                papers_within_20=statistics.fmean(statistics.median(v) <= 0.20 for v in per_paper.values()),
                objective=paper_balanced + 0.5 * case_balanced + 0.10 * abs(statistics.fmean(signed)))


def direction_bounds(rows: list[dict[str, Any]], groups: list[str], split: bool = False) -> dict[str, tuple[float, float, float, int]]:
    """Restrict each parameter to the side of neutral that its OWN component
    evidence supports, so one component cannot absorb another's error.

    Evidence is the median reference/EDCA ratio over development rows in which
    that component supplies at least 90% of the predicted mass.
    """
    dominant: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        totals: dict[str, float] = defaultdict(float)
        for atom, mass in row["atoms"].items():
            totals[group_of(atom, row, split)] += mass
        overall = sum(totals.values())
        if not overall or row["raw_prediction_t"] <= 0:
            continue
        best = max(totals, key=totals.get)
        if totals[best] / overall >= 0.90:
            dominant[best].append(row["reference_t"] / row["raw_prediction_t"])
    limits = {}
    for g in groups:
        form, lo, hi, neutral, *_ = BOUNDS[g]
        ratios = dominant.get(g, [])
        if form != "multiplicative" or len(ratios) < 3:
            limits[g] = (lo, hi, statistics.median(ratios) if ratios else float("nan"), len(ratios))
            continue
        median = statistics.median(ratios)
        # The factor may move only in the direction its own component evidence
        # supports, and never past that evidence by more than 10%.
        if median < 0.98:
            lo, hi = max(lo, median * 0.90), min(hi, 1.0)
        elif median > 1.02:
            lo, hi = max(lo, 1.0), min(hi, median * 1.10)
        else:
            lo = hi = neutral
        if lo > hi:
            lo = hi = neutral
        limits[g] = (lo, hi, median, len(ratios))
    return limits


def fit(rows: list[dict[str, Any]], groups: list[str], penalty: float = 0.0015, split: bool = False) -> tuple[dict[str, float], list[dict]]:
    params = {g: BOUNDS[g][3] for g in groups}
    limits = direction_bounds(rows, groups, split)
    trace = []
    for sweep in range(6):
        improved = False
        for g in groups:
            form, _, _, neutral, *_ = BOUNDS[g]
            lo, hi = limits[g][0], limits[g][1]
            if lo == hi:
                continue
            best, best_obj = params[g], score(rows, params, split)["objective"]
            steps = [round(lo + i * GRID, 4) for i in range(int(round((hi - lo) / GRID)) + 1)]
            for value in steps:
                trial = dict(params, **{g: value})
                obj = score(rows, trial, split)["objective"]
                if obj < best_obj - 1e-12:
                    best, best_obj = value, obj
            base = score(rows, dict(params, **{g: neutral}), split)["objective"]
            if base - best_obj < penalty:
                best = neutral            # complexity penalty: keep the parameter neutral
            if abs(best - params[g]) > 1e-9:
                params[g] = best
                improved = True
                trace.append(dict(sweep=sweep, group=g, value=best, objective=best_obj))
        if not improved:
            break
    # The search grid can land a hair outside a bound; clamp so every reported
    # value is provably inside both its professional and its evidence bounds.
    for g in groups:
        lo, hi = limits[g][0], limits[g][1]
        params[g] = min(max(params[g], lo), hi)
    return params, trace, limits


def main() -> None:
    rows = json.loads((OUT / "_atoms.json").read_text())
    development = [r for r in rows if r["source"] not in HOLDOUTS and r["source"] not in A_PRIORI]
    holdout = [r for r in rows if r["source"] in HOLDOUTS]
    excluded = [r for r in rows if r["source"] in A_PRIORI]

    models = {}
    for name, groups in (("A", MODEL_A), ("B", MODEL_B), ("C", MODEL_C)):
        split = name in SPLIT
        params, trace, limits = fit(development, groups, split=split)
        models[name] = dict(params=params, trace=trace, split=split,
                            limits={g: dict(lower=v[0], upper=v[1], dominant_median_ratio=v[2], dominant_rows=v[3])
                                    for g, v in limits.items()},
                            active=[g for g, v in params.items() if abs(v - BOUNDS[g][3]) > 1e-9],
                            development=score(development, params, split), holdout=score(holdout, params, split))

    baseline = {g: BOUNDS[g][3] for g in BOUNDS}
    summary = dict(
        holdouts=HOLDOUTS, a_priori_excluded=A_PRIORI,
        development_papers=sorted({r["source"] for r in development}),
        development_rows=len(development), holdout_rows=len(holdout), excluded_rows=len(excluded),
        raw_development=score(development, baseline), raw_holdout=score(holdout, baseline),
        raw_excluded=score(excluded, baseline),
        models={k: dict(active_parameters=len(v["active"]), parameters=v["params"],
                        development=v["development"], holdout=v["holdout"],
                        excluded=score(excluded, v["params"], v["split"])) for k, v in models.items()},
    )
    (OUT / "_models.json").write_text(json.dumps(dict(summary=summary, models=models), indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str)[:3200])


if __name__ == "__main__":
    main()
