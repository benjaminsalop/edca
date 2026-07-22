#!/usr/bin/env python3
"""Builds validation_normalization_audit.csv: an explicit dimensional
normalization equation per comparable observation in validation_final_results.csv
plus the Warneford typology totals -- no unexplained constants, every equation
states units and source explicitly.
"""
import pandas as pd
import numpy as np

REPO = "/Users/benjaminsalop/Desktop/Oxford/Research/edca"
fr = pd.read_csv(f"{REPO}/outputs/resync_20260721/validation_final_results.csv", low_memory=False)
wt = pd.read_csv(f"{REPO}/outputs/resync_20260721/validation_warneford_typology_totals.csv", low_memory=False)

NUM_FLOORS = {
    "Hawkins": 6, "MKA": 7, "UCSB": 2, "Kumar": 12,
}
# Zeitz uses typical-bay-area normalization, not per-level division.
ZEITZ_BAY = {
    "Z01": {"gross_area_m2": 13300.0, "bay_m": (34.2, 17.9), "levels": 1},
    "Z02": {"gross_area_m2": 19900.0, "bay_m": (36.6, 18.3), "levels": 1},
    "Z03": {"gross_area_m2": 29100.0, "bay_m": (35.8, 18.5), "levels": 1},
    "Z04": {"gross_area_m2": 12300.0, "bay_m": (36.6, 17.1), "levels": 1},
}

rows = []
for _, r in fr.iterrows():
    obs = r["observation_id"]
    dataset = r["dataset"]
    if dataset == "Zeitz" and obs in ZEITZ_BAY:
        z = ZEITZ_BAY[obs]
        bay_area = z["bay_m"][0] * z["bay_m"][1]
        eq = (f"modeled_value = total_material_mass_kg / 1000 / gross_area_m2({z['gross_area_m2']:.1f}) "
              f"x typical_bay_area_m2({z['bay_m'][0]}m x {z['bay_m'][1]}m = {bay_area:.2f}m2) "
              f"-- one typical structural bay, one level")
        rows.append({
            "observation_id": obs, "case_study": dataset, "design": r["design"], "component": r["component"],
            "normalization_basis": "typical_structural_bay (Zeitz convention)",
            "num_floors_or_divisor": np.nan, "gross_area_m2": z["gross_area_m2"],
            "bay_area_m2": bay_area, "normalization_equation": eq,
            "modeled_value_t": r["modeled_value"], "comparable": r["comparable"],
        })
        continue
    if dataset in NUM_FLOORS and pd.notna(r["modeled_value"]):
        nf = NUM_FLOORS[dataset]
        eq = f"modeled_value = component_mass_kg / 1000 / NUM_FLOORS({nf}) -- whole-building total / {nf} levels -> t/level"
        rows.append({
            "observation_id": obs, "case_study": dataset, "design": r["design"], "component": r["component"],
            "normalization_basis": f"per_level (NUM_FLOORS={nf})",
            "num_floors_or_divisor": nf, "gross_area_m2": np.nan, "bay_area_m2": np.nan,
            "normalization_equation": eq, "modeled_value_t": r["modeled_value"], "comparable": r["comparable"],
        })
        continue
    if dataset == "Warneford":
        continue  # handled separately below (typology totals, already per-level x3)
    # Zeitz unsupported (Z02/Z04) or any other case with no modeled value
    rows.append({
        "observation_id": obs, "case_study": dataset, "design": r["design"], "component": r["component"],
        "normalization_basis": "n/a (no modeled value)", "num_floors_or_divisor": np.nan,
        "gross_area_m2": np.nan, "bay_area_m2": np.nan, "normalization_equation": "",
        "modeled_value_t": r["modeled_value"], "comparable": r["comparable"],
    })

for _, r in wt.iterrows():
    key = f"{r['span_case']}/{r['typology']}"
    eq = "modeled_value = component_sum_kg / 1000 / NUM_FLOORS(3) -- sum of floor+beams+column+reinforcement+topping+fireproofing masses, whole-building / 3 levels -> t/level"
    rows.append({
        "observation_id": key, "case_study": "Warneford", "design": r["typology"], "component": "typology_total",
        "normalization_basis": "per_level (NUM_FLOORS=3)", "num_floors_or_divisor": 3,
        "gross_area_m2": np.nan, "bay_area_m2": np.nan, "normalization_equation": eq,
        "modeled_value_t": r["component_sum"], "comparable": r["final_status"] == "reconciled",
    })

out = pd.DataFrame(rows)
out_path = f"{REPO}/outputs/resync_20260721/validation_normalization_audit.csv"
out.to_csv(out_path, index=False)
print(f"Wrote {len(out)} rows to {out_path}")

# Fail-loud: no comparable row may have a blank normalization_equation.
bad = out[out["comparable"].fillna(False) & (out["normalization_equation"].fillna("") == "")]
if not bad.empty:
    raise AssertionError(f"Comparable rows with no normalization equation: {bad['observation_id'].tolist()}")
print("OK: every comparable row has an explicit normalization equation.")
