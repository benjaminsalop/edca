"""Ranking stability of the EDCA typology comparison under the frozen V5.2 calibration.

Conceptually distinct from quantity error: the question is whether the ORDER in which
EDCA ranks structural typologies survives the calibration adjustments.

Carbon scales linearly with mass for a fixed material, so the frozen calibration
factors are applied to the per-component-per-material carbon breakdown already
present in each case's summary_assemblies_ranked.csv.  No new analytical run.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs/validation_v5_2/raw_runs"
OUT = ROOT / "outputs/validation_v5_2"
CAL = ROOT / "outputs/industry_calibration_v5_2"

sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402

# Cases belonging to the five sources filtered out on scope-incompatibility
# grounds are excluded from the reported ranking analysis for consistency with
# the validation population.  Their analytical runs are untouched.
OUT_OF_SCOPE_CASE_PREFIXES = ("belizario", "gu_", "chen_", "robertson_", "alnajjar")

FACTORS = json.loads((CAL / "V5_2_CALIBRATION_MODELS.json").read_text())["models"]["C"]["params"]

# calibration group -> carbon columns it scales
CARBON_MAP = {
    "floor_concrete": ["floor_carbon_concrete_per_m2"],
    "floor_rebar": ["floor_carbon_rebar_per_m2"],
    "floor_pt": ["floor_carbon_pt_per_m2"],
    "floor_timber": ["floor_carbon_timber_per_m2"],
    "floor_steel": ["floor_carbon_structural_steel_per_m2"],
    "floor_screed": ["floor_carbon_screed_per_m2"],
    "beam_concrete": ["beam_carbon_concrete_per_m2", "sec_beam_carbon_concrete_per_m2"],
    "beam_rebar": ["beam_carbon_rebar_per_m2", "sec_beam_carbon_rebar_per_m2"],
    "beam_steel": ["beam_carbon_structural_steel_per_m2", "sec_beam_carbon_structural_steel_per_m2"],
    "beam_timber": ["beam_carbon_timber_per_m2", "sec_beam_carbon_timber_per_m2"],
    "column_concrete": ["column_carbon_concrete_per_m2"],
    "column_rebar": ["column_carbon_rebar_per_m2"],
    "column_steel": ["column_carbon_structural_steel_per_m2"],
    "column_timber": ["column_carbon_timber_per_m2"],
    "lateral_concrete": ["lateral_carbon_concrete_per_m2"],
}
ALL_CARBON = sorted({c for v in CARBON_MAP.values() for c in v})


def floor_group(row, material):
    """Reuse the frozen group_of() split so the same family mapping applies."""
    fake = {"atoms": {f"floor|{material}": 1.0},
            "floor_family": str(row.get("floor_family") or ""),
            "floor_variant": str(row.get("floor_variant") or "")}
    return v52.group_of(f"floor|{material}", fake, True)


def adjusted_carbon(row):
    total = float(row.get("total_embodied_carbon_per_m2") or 0.0)
    if total <= 0:
        return None
    delta = 0.0
    for group, cols in CARBON_MAP.items():
        for col in cols:
            v = row.get(col)
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if not (v == v) or v == 0:
                continue
            if group == "floor_concrete":
                g = floor_group(row, "concrete")
            elif group == "floor_rebar":
                g = floor_group(row, "rebar")
            else:
                g = group
            f = FACTORS.get(g, 1.0)
            delta += v * (f - 1.0)
    return total + delta


def spearman(a, b):
    n = len(a)
    if n < 2:
        return None
    ra = {v: i for i, v in enumerate(sorted(range(n), key=lambda i: a[i]))}
    rb = {v: i for i, v in enumerate(sorted(range(n), key=lambda i: b[i]))}
    x = [ra[i] for i in range(n)]
    y = [rb[i] for i in range(n)]
    mx, my = statistics.fmean(x), statistics.fmean(y)
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    den = math.sqrt(sum((xi - mx) ** 2 for xi in x) * sum((yi - my) ** 2 for yi in y))
    return num / den if den else None


def kendall(a, b):
    n = len(a)
    if n < 2:
        return None
    con = dis = 0
    for i, j in itertools.combinations(range(n), 2):
        s = (a[i] - a[j]) * (b[i] - b[j])
        if s > 0:
            con += 1
        elif s < 0:
            dis += 1
    return (con - dis) / (con + dis) if (con + dis) else None


def analyse(recs_by_case, label):
    """Shared stability computation for a given grouping of alternatives."""
    cases, reversals = [], []
    for case, recs in sorted(recs_by_case.items()):
        if len(recs) < 2:
            continue
        raw_order = sorted(recs, key=lambda x: x["raw"])
        adj_order = sorted(recs, key=lambda x: x["adj"])
        a = [x["raw"] for x in recs]; b = [x["adj"] for x in recs]
        n = len(recs); pairs = list(itertools.combinations(range(n), 2))
        rev = [(i, j) for i, j in pairs
               if (recs[i]["raw"] - recs[j]["raw"]) * (recs[i]["adj"] - recs[j]["adj"]) < 0]
        for i, j in rev:
            lo, hi = sorted((recs[i]["raw"], recs[j]["raw"]))
            reversals.append(dict(grouping=label, case=case, a=recs[i]["label"], b=recs[j]["label"],
                                  a_raw=round(recs[i]["raw"], 3), b_raw=round(recs[j]["raw"], 3),
                                  a_adj=round(recs[i]["adj"], 3), b_adj=round(recs[j]["adj"], 3),
                                  raw_separation_pct=round((hi - lo) / lo * 100, 3) if lo else None))
        cases.append(dict(grouping=label, case=case, alternatives=n,
                          top1_same=raw_order[0]["label"] == adj_order[0]["label"],
                          top2_same=set(x["label"] for x in raw_order[:2]) == set(x["label"] for x in adj_order[:2]),
                          top3_same=set(x["label"] for x in raw_order[:3]) == set(x["label"] for x in adj_order[:3]),
                          spearman=spearman(a, b), kendall=kendall(a, b),
                          pairs=len(pairs), reversals=len(rev),
                          reversal_pct=len(rev) / len(pairs) * 100 if pairs else 0.0))
    return cases, reversals


def summarise(cases, reversals):
    seps = [r["raw_separation_pct"] for r in reversals if r["raw_separation_pct"] is not None]
    tot_pairs = sum(c["pairs"] for c in cases); tot_rev = sum(c["reversals"] for c in cases)
    sp = [c["spearman"] for c in cases if c["spearman"] is not None]
    kd = [c["kendall"] for c in cases if c["kendall"] is not None]
    return dict(
        cases_analysed=len(cases), total_alternatives=sum(c["alternatives"] for c in cases),
        top1_stable_pct=round(statistics.fmean(c["top1_same"] for c in cases) * 100, 2),
        top2_stable_pct=round(statistics.fmean(c["top2_same"] for c in cases) * 100, 2),
        top3_stable_pct=round(statistics.fmean(c["top3_same"] for c in cases) * 100, 2),
        mean_spearman=round(statistics.fmean(sp), 4) if sp else None,
        min_spearman=round(min(sp), 4) if sp else None,
        mean_kendall=round(statistics.fmean(kd), 4) if kd else None,
        total_pairwise_comparisons=tot_pairs, total_reversals=tot_rev,
        reversal_pct=round(tot_rev / tot_pairs * 100, 3) if tot_pairs else 0.0,
        reversal_separation_median_pct=round(statistics.median(seps), 3) if seps else None,
        reversal_separation_p90_pct=round(statistics.quantiles(seps, n=10)[8], 3) if len(seps) > 9 else None,
        reversal_separation_max_pct=round(max(seps), 3) if seps else None,
        decision_margin={thr: dict(reversals_above=sum(1 for s in seps if s > thr),
                                   pct_of_all_reversals=round(sum(1 for s in seps if s > thr) / len(seps) * 100, 2) if seps else 0.0)
                         for thr in (1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30)})


def _group_by_floor_system(recs):
    """Decision-relevant grouping: the floor system a designer actually chooses."""
    g = defaultdict(list)
    for r in recs:
        g[str(r["label"]).split(",")[0].strip()].append(r)
    return g


def main() -> int:
    cases, rows_out, reversals = [], [], []
    by_all, by_sys = {}, {}
    for path in sorted(RAW.glob("*/summary_assemblies_ranked.csv")):
        case = path.parent.name
        if case.startswith(OUT_OF_SCOPE_CASE_PREFIXES):
            continue
        try:
            d = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        if "total_embodied_carbon_per_m2" not in d.columns:
            continue
        d = d[d.get("eligible_for_ranking", True).astype(str).str.lower() != "false"]
        recs = []
        for _, r in d.iterrows():
            raw = r.get("total_embodied_carbon_per_m2")
            try:
                raw = float(raw)
            except (TypeError, ValueError):
                continue
            if not (raw == raw) or raw <= 0:
                continue
            adj = adjusted_carbon(r)
            if adj is None:
                continue
            recs.append(dict(label=str(r.get("structural_class") or r.get("assembly_id")),
                             assembly_id=r.get("assembly_id"), raw=raw, adj=adj))
        if len(recs) < 2:
            continue
        raw_order = sorted(recs, key=lambda x: x["raw"])
        adj_order = sorted(recs, key=lambda x: x["adj"])
        a = [x["raw"] for x in recs]
        b = [x["adj"] for x in recs]
        n = len(recs)
        pairs = list(itertools.combinations(range(n), 2))
        rev = [(i, j) for i, j in pairs
               if (recs[i]["raw"] - recs[j]["raw"]) * (recs[i]["adj"] - recs[j]["adj"]) < 0]
        for i, j in rev:
            lo, hi = sorted((recs[i]["raw"], recs[j]["raw"]))
            sep = (hi - lo) / lo * 100 if lo else None
            reversals.append(dict(grouping="all eligible assemblies", case=case,
                                  a=recs[i]["label"], b=recs[j]["label"],
                                  a_raw=round(recs[i]["raw"], 3), b_raw=round(recs[j]["raw"], 3),
                                  a_adj=round(recs[i]["adj"], 3), b_adj=round(recs[j]["adj"], 3),
                                  raw_separation_pct=round(sep, 3) if sep is not None else None))
        by_all[case] = recs
        by_sys[case] = [min(v, key=lambda x: x["raw"]) for v in
                        _group_by_floor_system(recs).values()]
        cases.append(dict(
            grouping="all eligible assemblies", case=case, alternatives=n,
            top1_same=raw_order[0]["label"] == adj_order[0]["label"],
            top2_same=set(x["label"] for x in raw_order[:2]) == set(x["label"] for x in adj_order[:2]),
            top3_same=set(x["label"] for x in raw_order[:3]) == set(x["label"] for x in adj_order[:3]),
            spearman=spearman(a, b), kendall=kendall(a, b),
            pairs=len(pairs), reversals=len(rev),
            reversal_pct=len(rev) / len(pairs) * 100 if pairs else 0.0))
        rows_out.append(cases[-1])

    if not cases:
        print("NO RANKABLE CASES")
        return 1
    sys_cases, sys_rev = analyse(by_sys, "distinct floor systems (decision-relevant)")
    rows_out = rows_out + sys_cases
    reversals = reversals + sys_rev

    tot_pairs = sum(c["pairs"] for c in cases)
    tot_rev = sum(c["reversals"] for c in cases)
    seps = [r["raw_separation_pct"] for r in reversals if r["raw_separation_pct"] is not None]
    # decision margin: separation above which reversals essentially vanish
    margin = {}
    for thr in (1, 2, 3, 5, 7.5, 10, 15, 20):
        surviving = sum(1 for s in seps if s > thr)
        margin[thr] = dict(reversals_above=surviving,
                           pct_of_all_reversals=round(surviving / len(seps) * 100, 2) if seps else 0.0)

    summary = dict(
        cases_analysed=len(cases),
        total_alternatives=sum(c["alternatives"] for c in cases),
        top1_stable_pct=round(statistics.fmean(c["top1_same"] for c in cases) * 100, 2),
        top2_stable_pct=round(statistics.fmean(c["top2_same"] for c in cases) * 100, 2),
        top3_stable_pct=round(statistics.fmean(c["top3_same"] for c in cases) * 100, 2),
        mean_spearman=round(statistics.fmean(c["spearman"] for c in cases if c["spearman"] is not None), 4),
        min_spearman=round(min(c["spearman"] for c in cases if c["spearman"] is not None), 4),
        mean_kendall=round(statistics.fmean(c["kendall"] for c in cases if c["kendall"] is not None), 4),
        total_pairwise_comparisons=tot_pairs, total_reversals=tot_rev,
        reversal_pct=round(tot_rev / tot_pairs * 100, 3) if tot_pairs else 0.0,
        reversal_separation_median_pct=round(statistics.median(seps), 3) if seps else None,
        reversal_separation_p90_pct=round(statistics.quantiles(seps, n=10)[8], 3) if len(seps) > 9 else None,
        reversal_separation_max_pct=round(max(seps), 3) if seps else None,
        decision_margin=margin)

    with (OUT / "V5_2_TRANSFER_REPORT_RANKING_STABILITY.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows_out for k in r}))
        w.writeheader()
        w.writerows(rows_out)
    if reversals:
        with (OUT / "V5_2_RANKING_REVERSALS.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in reversals for k in r}))
            w.writeheader()
            w.writerows(sorted(reversals, key=lambda r: -(r["raw_separation_pct"] or 0)))
    payload = dict(all_eligible_assemblies=summary,
                   distinct_floor_systems=summarise(sys_cases, sys_rev))
    (OUT / "V5_2_RANKING_STABILITY_SUMMARY.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
