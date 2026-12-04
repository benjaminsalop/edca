#!/usr/bin/env python3
"""Uncalibrated mass error for the V5.2 observation set, re-predicted from the Oct-2026 reruns.

Observation set + selected assembly: outputs/superseded/industry_calibration_v5_2/_v5_2_atoms.json
(421 observations; each carries the reference mass, the output field(s), and the selected assembly's
structural_class + floor_variant). The assembly is re-found in the new run by (structural_class, floor_variant)
-- NOT by assembly_id, which shifts when assemblies are added. No reference value is used to select it.

New runs: outputs/rerun_check/*/runs/<case> and outputs/summaries/hart/runs/<case>.
Prediction = sum of the observation's output columns in summary_assemblies_ranked_mass.csv, kg -> t.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ATOMS = ROOT / "outputs/superseded/industry_calibration_v5_2/_v5_2_atoms.json"
OUT = ROOT / "outputs/mass_error_oct2026"
OUT.mkdir(parents=True, exist_ok=True)

run_dirs = {p.name.lower(): p for p in ROOT.glob("outputs/rerun_check/*/runs/*")}
run_dirs.update({p.name.lower(): p for p in ROOT.glob("outputs/summaries/hart/runs/*")})

# V5.2 raw-run output: the prediction the old V5.2 builder recorded, for like-for-like comparison
atoms = json.loads(ATOMS.read_text())
cache: dict[str, pd.DataFrame | None] = {}


def load(case: str):
    if case not in cache:
        p = run_dirs.get(case.lower())
        f = p / "summary_assemblies_ranked_mass.csv" if p else None
        cache[case] = pd.read_csv(f, low_memory=False) if f is not None and f.exists() else None
    return cache[case]


rows = []
for a in atoms:
    base = {k: a[k] for k in ("observation_id", "source", "project", "case_id", "component", "material", "structural_system",
                              "floor_variant", "reference_t", "raw_prediction_t", "raw_ape")}
    base["old_v52_ape"] = base.pop("raw_ape")
    df = load(a["case_id"])
    if df is None:
        rows.append({**base, "status": "no_new_run"})
        continue
    cand = df[(df["structural_class"] == a["structural_system"]) & (df["floor_variant"] == a["floor_variant"])]
    if "eligible_for_ranking" in cand.columns:
        cand = cand[cand["eligible_for_ranking"].astype(str).str.lower() != "false"]
    if cand.empty:
        rows.append({**base, "status": "assembly_not_in_new_run"})
        continue
    r = cand.sort_values("rank").iloc[0] if "rank" in cand.columns else cand.iloc[0]
    fields = a["output_fields"].split("+")
    if any(f not in df.columns for f in fields):
        rows.append({**base, "status": "field_missing"})
        continue
    pred_t = float(sum(r[f] for f in fields)) / 1000.0
    ref = a["reference_t"]
    ok = ref and ref > 0 and pred_t >= 0
    rows.append({**base, "status": "scored" if ok else "zero_or_missing_reference",
                 "new_assembly_id": r["assembly_id"], "new_pred_t": pred_t,
                 "new_signed_err": (pred_t - ref) / ref if ok else np.nan,
                 "new_ape": abs(pred_t - ref) / ref if ok else np.nan,
                 "pred_changed_vs_v52": abs(pred_t - a["raw_prediction_t"]) > 1e-6 * max(1.0, abs(pred_t))})

res = pd.DataFrame(rows)
res.to_csv(OUT / "uncalibrated_observation_errors.csv", index=False)

sc = res[res.status == "scored"]


def summ(g):
    return pd.Series({"n": len(g), "MdAPE_%": g.new_ape.median() * 100, "mean_signed_%": g.new_signed_err.mean() * 100,
                      "median_signed_%": g.new_signed_err.median() * 100,
                      "within10_%": (g.new_ape <= .10).mean() * 100, "within20_%": (g.new_ape <= .20).mean() * 100,
                      "old_v52_MdAPE_%": g.old_v52_ape.median() * 100})


print("status counts:\n", res.status.value_counts().to_string())
print("\nOVERALL\n", summ(sc).round(1).to_string())
print("\nBY SOURCE (source-balanced MdAPE = median of these medians: "
      f"{sc.groupby('source').new_ape.median().median()*100:.1f}%)")
by_src = sc.groupby("source").apply(summ).round(1)
print(by_src.to_string())
by_src.to_csv(OUT / "uncalibrated_by_source.csv")
by_mat = sc.groupby("material").apply(summ).round(1)
print("\nBY MATERIAL\n", by_mat.to_string())
by_mat.to_csv(OUT / "uncalibrated_by_material.csv")
print("\nrows whose prediction differs from old V5.2 raw:", int(sc.pred_changed_vs_v52.sum()), "of", len(sc))
print("no_new_run cases:", sorted(res[res.status == "no_new_run"].case_id.unique()))
