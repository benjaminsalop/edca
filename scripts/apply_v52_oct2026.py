#!/usr/bin/env python3
"""Apply the FROZEN V5.2 final calibration (model C + direct CLT rule), unchanged, to the Oct-2026 rerun population.

Nothing is refit or altered. Population = observations scored in outputs/mass_error_oct2026/uncalibrated_observation_errors.csv
(Belizario excluded: no rerun, out of scope). The frozen atoms are used only after confirming every scored row's
Oct-2026 raw prediction equals the frozen V5.2 raw prediction, i.e. atoms == new-run values.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402  (frozen bounds + predict)

CAL = ROOT / "outputs/superseded/industry_calibration_v5_2"
OUT = ROOT / "outputs/mass_error_oct2026"
OUT_OF_SCOPE = {"Belizario", "Gu", "Chen", "Robertson", "AlNajjar"}   # as flagged in the frozen V5.2 workbook
CLT_DENSITY = 470.0

models = json.loads((CAL / "V5_2_CALIBRATION_MODELS.json").read_text())["models"]["C"]
params, split = models["params"], models["split"]
atoms = {a["observation_id"]: a for a in json.loads((CAL / "_v5_2_atoms.json").read_text())}
new = pd.read_csv(OUT / "uncalibrated_observation_errors.csv")
new = new[new.status == "scored"]


def clt_thickness(a):
    m = re.search(r"\((\d+)\s*mm\s*CLT\)", a["component"], re.I)
    return int(m.group(1)) / 1000.0 if (m and a["source"] == "Warneford") else None


def final_prediction(a):
    t = clt_thickness(a)
    if t is not None and a["area_m2"]:
        return t * float(a["area_m2"]) * CLT_DENSITY / 1000.0
    return v52.predict(a, params, split)


rows = []
for _, r in new.iterrows():
    a = atoms[r.observation_id]
    atom_sum_t = sum(a["atoms"].values()) / 1000.0
    cal = final_prediction(a)
    ref = r.reference_t
    rows.append(dict(observation_id=r.observation_id, source=r.source, project=r.project, case_id=r.case_id,
                     material=r.material, component=r.component, reference_t=ref,
                     raw_new_t=r.new_pred_t, atoms_match_new_run=bool(abs(atom_sum_t - r.new_pred_t) <= 1e-6 * max(1, abs(r.new_pred_t))),
                     calibrated_t=cal, raw_ape=r.new_ape, cal_ape=abs(cal - ref) / ref,
                     raw_signed=r.new_signed_err, cal_signed=(cal - ref) / ref,
                     split="FILTERED OUT (SCOPE)" if r.source in OUT_OF_SCOPE else ("HOLDOUT" if r.source in v52.HOLDOUTS else "DEVELOPMENT")))
d = pd.DataFrame(rows)
d.to_csv(OUT / "raw_vs_v52_calibrated_observations.csv", index=False)
print("atoms == new-run raw prediction on", int(d.atoms_match_new_run.sum()), "of", len(d), "rows")


def summ(g):
    return pd.Series({"n": len(g), "raw_MdAPE_%": g.raw_ape.median() * 100, "cal_MdAPE_%": g.cal_ape.median() * 100,
                      "raw_signed_%": g.raw_signed.median() * 100, "cal_signed_%": g.cal_signed.median() * 100,
                      "raw_in20_%": (g.raw_ape <= .2).mean() * 100, "cal_in20_%": (g.cal_ape <= .2).mean() * 100,
                      "improved": int((g.cal_ape < g.raw_ape - 1e-9).sum()), "worsened": int((g.cal_ape > g.raw_ape + 1e-9).sum())})


pd.set_option("display.width", 220)
print("\nALL SCORED (Belizario excluded)\n", summ(d).round(1).to_string())
inscope = d[d.split != "FILTERED OUT (SCOPE)"]
print("\nEXCLUDING V5.2-flagged out-of-scope sources (Gu, Chen, Robertson, AlNajjar)\n", summ(inscope).round(1).to_string())
print("\nBY SPLIT\n", d.groupby("split").apply(summ).round(1).to_string())
src = d.groupby("source").apply(summ).round(1)
print("\nBY SOURCE\n", src.to_string())
print(f"\nsource-balanced MdAPE raw {d.groupby('source').raw_ape.median().median()*100:.1f}% -> cal {d.groupby('source').cal_ape.median().median()*100:.1f}%")
print("\nBY MATERIAL\n", d.groupby("material").apply(summ).round(1).to_string())
src.to_csv(OUT / "v52_by_source.csv")
