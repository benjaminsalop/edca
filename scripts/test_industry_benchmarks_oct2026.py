#!/usr/bin/env python3
"""Sensitivity test of industry kg/m2 benchmarks (Calibration_Industry.xlsx, 'Industry Benchmark Factors') on the
uncalibrated Oct-2026 mass predictions. Exploratory only -- nothing is fitted.

For each benchmark, applicable observations are those whose single output field and structural class match it.
Two non-fitting interventions are scored on those rows only:
  clip    - if the predicted rate (kg/m2 of floor area) is outside [low, high], move it to the nearest band edge
  typical - replace the predicted rate with the benchmark 'typical' value
Reported: n, share already in band, MdAPE before/after, rows improved/worsened, median signed error before/after.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
atoms = pd.DataFrame(json.loads((ROOT / "outputs/superseded/industry_calibration_v5_2/_v5_2_atoms.json").read_text()))
res = pd.read_csv(ROOT / "outputs/mass_error_oct2026/uncalibrated_observation_errors.csv")
d = res[res.status == "scored"].merge(atoms[["observation_id", "area_m2", "output_fields"]], on="observation_id")
d["rate"] = d.new_pred_t * 1000.0 / d.area_m2

NOT_PT = r"^(?!.*\bPT\b)"
# (name, output_field, structural_system regex, low, typical, high, source note)
TESTS = [
    ("RC floor concrete, conventional (Concrete Centre EC2 tbl 3.1)", "floor_concrete_mass_kg", NOT_PT + r"CIP (Flat|Drop|2-Way|Solid)", 440, 570, 720),
    ("RC solid slab on beams (Concrete Centre EC2 tbl 3.1, slab-on-beam)", "floor_concrete_mass_kg", NOT_PT + r"CIP Solid.*Primary Beams", 300, 380, 440),
    ("Hollowcore concrete (manufacturer)", "floor_concrete_mass_kg", r"Hollowcore", 230, 300, 380),
    ("Composite-slab concrete (SCI)", "floor_concrete_mass_kg", r"Composite Deck", 190, 225, 260),
    ("Hollowcore topping mesh (BS 4483)", "floor_rebar_mass_kg", r"Hollowcore", 2.22, 2.5, 3.02),
    ("RC flat-plate rebar (UK estimating guide)", "floor_rebar_mass_kg", NOT_PT + r"CIP (Flat|Drop)", 24, 29, 34),
    ("RC two-way/solid slab rebar (UK estimating guide)", "floor_rebar_mass_kg", NOT_PT + r"CIP (2-Way|Solid)", 17, 23, 29),
    ("PT mild rebar - workbook band (single secondary source)", "floor_rebar_mass_kg", r"CIP PT", 2.5, 2.9, 3.5),
    ("PT mild rebar - Concrete Centre band (V5.2 basis)", "floor_rebar_mass_kg", r"CIP PT", 14, 20.5, 27),
    ("PT tendon - workbook band", "floor_pt_mass_kg", r"CIP PT", 2.5, 3.2, 4.0),
    ("PT tendon - Concrete Centre band (V5.2 basis)", "floor_pt_mass_kg", r"CIP PT", 3.5, 7.6, 11.7),
    ("CLT panel mass (Stora Enso / Swedish Wood)", "floor_timber_mass_kg", r"Timber CLT Floor", 45, 65, 90),
    ("Profiled metal deck (manufacturer)", "floor_steel_mass_kg", r"Composite Deck", 9, 12, 18),
    ("Timber-floor screed (Tarmac / Mincrete)", "floor_screed_mass_kg", r"Timber|CLT", 110, 140, 165),
]

rows = []
for name, field, rx, lo, typ, hi in TESTS:
    s = d[(d.output_fields == field) & d.structural_system.str.contains(rx, regex=True)]
    s = s[s.rate > 0]
    if s.empty:
        rows.append({"test": name, "n": 0})
        continue
    out = {"test": name, "n": len(s), "in_band_%": ((s.rate >= lo) & (s.rate <= hi)).mean() * 100,
           "pred_rate_median": s.rate.median(), "band": f"{lo}-{hi}", "MdAPE_before_%": s.new_ape.median() * 100,
           "signed_before_%": s.new_signed_err.median() * 100}
    for mode in ("clip", "typical"):
        target = s.rate.clip(lo, hi) if mode == "clip" else pd.Series(typ, index=s.index)
        adj = s.new_pred_t * target / s.rate
        ape = (adj - s.reference_t).abs() / s.reference_t
        out[f"{mode}_MdAPE_%"] = ape.median() * 100
        out[f"{mode}_better"] = int((ape < s.new_ape - 1e-9).sum())
        out[f"{mode}_worse"] = int((ape > s.new_ape + 1e-9).sum())
        out[f"{mode}_signed_%"] = ((adj - s.reference_t) / s.reference_t).median() * 100
    rows.append(out)

t = pd.DataFrame(rows)
t.to_csv(ROOT / "outputs/mass_error_oct2026/industry_benchmark_tests.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(t.round(1).to_string(index=False))
