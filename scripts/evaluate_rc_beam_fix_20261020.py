#!/usr/bin/env python3
"""Evaluate the pre-registered RC primary-beam fix (2026-10-20) against A1-A5.

Reads
  outputs/rc_beam_fix_20261020/baseline/uncalibrated_observation_errors.csv   (frozen, pre-change)
  outputs/mass_error_oct2026/uncalibrated_observation_errors.csv              (rebuilt after rerun)
  outputs/rc_beam_fix_20261020/prediction/*.csv                               (pre-registered predictions)
  outputs/summaries/hart/runs/<case>/summary_assemblies_ranked_mass.csv       (new Hart runs)
Writes
  outputs/rc_beam_fix_20261020/results/  (RESULTS.md + CSVs)

No reference value is used to select anything; this only scores.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "outputs/rc_beam_fix_20261020"
OUT = FIX / "results"
OUT.mkdir(parents=True, exist_ok=True)

BS = "Concrete floors (beams + slabs)"
SO = "Concrete floors (slabs only)"
FR = "Concrete frame (rationalised)"
RB = "Reinforcement steel"
TF = "Timber floors (glulam beams + CLT slabs)"
TR = "Timber frame (rationalised)"


def mdape(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return 100 * float(s.median()) if len(s) else float("nan")


def scored(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "scored"].copy()


base = scored(pd.read_csv(FIX / "baseline/uncalibrated_observation_errors.csv"))
new_all = pd.read_csv(ROOT / "outputs/mass_error_oct2026/uncalibrated_observation_errors.csv")
new = scored(new_all)
pred = pd.read_csv(FIX / "prediction/predicted_observations_L12.csv")
pred = pred[pred["status"] == "scored"]
pred_timber = pd.read_csv(FIX / "prediction/predicted_hart_timber_C3.csv")

lines: list[str] = ["# RC primary-beam fix: results", ""]
lines.append(f"Scored observations: baseline {len(base)}, after {len(new)}.")
status_counts = new_all["status"].value_counts().to_dict()
lines.append(f"Post-change status counts: {status_counts}")
lines.append("")

# ---------------------------------------------------------------- A1 mechanism
a1_rows = []
for cid in sorted(new[(new["source"] == "Hart") & (new["component"] == BS)]["case_id"].unique()):
    obs = new[(new["case_id"] == cid) & (new["component"] == BS)].iloc[0]
    run = ROOT / f"outputs/summaries/hart/runs/{cid}/summary_assemblies_ranked_mass.csv"
    a = pd.read_csv(run, low_memory=False)
    r = a[a["assembly_id"] == obs["new_assembly_id"]].iloc[0]
    control = next((ROOT / "setup/control_files/hart").glob(f"control_file_hart_{cid.split('_')[1]}_*.yaml"))
    text = control.read_text()
    span = float(re.search(r"range:\s*\n\s*-\s*([\d.]+)", text).group(1))
    length = float(re.search(r"length:\s*([\d.]+)", text).group(1))
    width = float(re.search(r"width:\s*([\d.]+)", text).group(1))
    nx, ny = max(1, math.ceil(length / span - 1e-9)), max(1, math.ceil(width / span - 1e-9))
    expected_factor = (ny + 1) / ny + (nx + 1) / nx
    variant = str(r.get("beam_variant", ""))
    m = re.search(r"(\d+)x(\d+)", variant)
    b, h = (int(m.group(1)), int(m.group(2))) if m else (np.nan, np.nan)
    t_eq = float(r.get("beam_slab_overlap_t_eq_m", np.nan))
    factor = float(r.get("primary_beam_layout_factor", np.nan))
    expected_mass = (b / 1000) * max(h / 1000 - t_eq, 0) * factor / span * 2400 * float(r["gfa_m2"])
    got = float(r["primary_beam_concrete_mass_kg"])
    a1_rows.append({
        "case_id": cid, "beam_variant": variant, "is_generated": variant.startswith("ec_primary_beam_gen_"),
        "layout_factor": factor, "expected_layout_factor": expected_factor,
        "factor_ok": abs(factor - expected_factor) < 1e-6,
        "t_eq_m": t_eq, "beam_concrete_kg": got, "expected_beam_concrete_kg": expected_mass,
        "mass_ok": abs(got - expected_mass) <= 0.01 * max(expected_mass, 1e-9),
    })
a1 = pd.DataFrame(a1_rows)
a1.to_csv(OUT / "A1_mechanism.csv", index=False)
a1_pass = bool(len(a1)) and bool(a1[["is_generated", "factor_ok", "mass_ok"]].all().all())
lines += ["## A1. Mechanism", "",
          f"{len(a1)} Hart RC cases. Generated section selected: {int(a1['is_generated'].sum()) if len(a1) else 0}; "
          f"layout factor matches: {int(a1['factor_ok'].sum()) if len(a1) else 0}; "
          f"beam concrete within 1%: {int(a1['mass_ok'].sum()) if len(a1) else 0}.",
          f"**A1 {'PASS' if a1_pass else 'FAIL'}** (see A1_mechanism.csv). If A1 fails, the accuracy figures below are not to be read.", ""]

# ------------------------------------------------- A2/A3 predicted vs observed
def hart(df: pd.DataFrame, comp: str, ape_col: str) -> float:
    return mdape(df[(df["source"] == "Hart") & (df["component"] == comp)][ape_col])

rows = []
for comp in (BS, FR, RB):
    rows.append({"quantity": f"Hart {comp}", "before": hart(base, comp, "new_ape"),
                 "predicted": hart(pred, comp, "ape"), "observed": hart(new, comp, "new_ape")})
for comp, label in ((TF, "Timber floors"), (TR, "Timber frame")):
    pt = pred_timber[pred_timber["comp"].str.startswith(comp[:30])]
    rows.append({"quantity": f"Hart {label}", "before": hart(base, comp, "new_ape"),
                 "predicted": mdape(pt["new_ape"]), "observed": hart(new, comp, "new_ape")})
rows.append({"quantity": "Hart all", "before": mdape(base[base["source"] == "Hart"]["new_ape"]),
             "predicted": mdape(pred[pred["source"] == "Hart"]["ape"]),
             "observed": mdape(new[new["source"] == "Hart"]["new_ape"])})
rows.append({"quantity": "Headline (all scored)", "before": mdape(base["new_ape"]),
             "predicted": mdape(pred["ape"]), "observed": mdape(new["new_ape"])})
rows.append({"quantity": "Source-balanced", "before": 100 * base.groupby("source")["new_ape"].median().median(),
             "predicted": 100 * pred.groupby("source")["ape"].median().median(),
             "observed": 100 * new.groupby("source")["new_ape"].median().median()})
rows.append({"quantity": "Within -20/+10 (%)",
             "before": 100 * base["new_signed_err"].between(-0.2, 0.1).mean(),
             "predicted": 100 * pred["err"].between(-0.2, 0.1).mean(),
             "observed": 100 * new["new_signed_err"].between(-0.2, 0.1).mean()})
cmp = pd.DataFrame(rows)
cmp["observed_minus_predicted_pp"] = cmp["observed"] - cmp["predicted"]
cmp["needs_explanation"] = cmp["quantity"].str.startswith("Hart") & cmp["observed_minus_predicted_pp"].abs().gt(5)
cmp.round(2).to_csv(OUT / "A3_predicted_vs_observed.csv", index=False)

a2_bs, a2_fr = hart(new, BS, "new_ape"), hart(new, FR, "new_ape")
a2_pass = a2_bs < 40 and a2_fr < 40
lines += ["## A2. Direction", "",
          f"Hart beams+slabs MdAPE {a2_bs:.1f}%, rationalised frame {a2_fr:.1f}% (threshold < 40%). "
          f"**A2 {'PASS' if a2_pass else 'FAIL'}**", "",
          "## A3. Predicted vs observed (MdAPE %, except where stated)", "",
          "| Quantity | Before | Predicted | Observed | Obs − pred (pp) | Explain? |", "|---|---|---|---|---|---|"]
for _, r in cmp.iterrows():
    lines.append(f"| {r['quantity']} | {r['before']:.1f} | {r['predicted']:.1f} | {r['observed']:.1f} | "
                 f"{r['observed_minus_predicted_pp']:+.1f} | {'yes' if r['needs_explanation'] else ''} |")
lines.append("")

# ---------------------------------------------------------- A4 regression guard
def control_for(case_id: str) -> Path | None:
    if case_id.startswith("hart_"):
        return next((ROOT / "setup/control_files/hart").glob(f"control_file_hart_{case_id.split('_')[1]}_*.yaml"), None)
    p = ROOT / "setup/control_files" / f"control_file_{case_id}.yaml"
    if p.exists():
        return p
    hits = list((ROOT / "setup/control_files").rglob(f"control_file_{case_id}*.yaml"))
    return hits[0] if len(hits) == 1 else None


def c3_affected(path: Path | None) -> bool | None:
    """C3 touches a control only when it declares FLOOR_PLATE dims and no STRUCTURAL_GRID."""
    if path is None:
        return None
    text = path.read_text()
    has_grid = bool(re.search(r"^(STRUCTURAL_GRID|GRID):", text, flags=re.M))
    dims = bool(re.search(r"^FLOOR_PLATE:\s*\n(?:[ \t].*\n)*?[ \t]+mode:\s*dims", text, flags=re.M))
    return dims and not has_grid


RUN_DIRS = {p.name.lower(): p for p in ROOT.glob("outputs/rerun_check/*/runs/*")}
RUN_DIRS.update({p.name.lower(): p for p in ROOT.glob("outputs/summaries/hart/runs/*")})
_run_cache: dict[str, pd.DataFrame | None] = {}


def rc_beam_concrete_after(case_id: str, assembly_id) -> float | None:
    if case_id not in _run_cache:
        d = RUN_DIRS.get(str(case_id).lower())
        f = d / "summary_assemblies_ranked_mass.csv" if d else None
        _run_cache[case_id] = pd.read_csv(f, low_memory=False) if f is not None and f.exists() else None
    a = _run_cache[case_id]
    if a is None or pd.isna(assembly_id):
        return None
    r = a[a["assembly_id"] == assembly_id]
    if r.empty:
        return None
    r = r.iloc[0]
    return float(r.get("primary_beam_concrete_mass_kg", 0) or 0) + float(r.get("secondary_beam_concrete_mass_kg", 0) or 0)


m = base[["observation_id", "source", "case_id", "component", "reference_t", "new_pred_t", "new_ape"]].merge(
    new[["observation_id", "new_pred_t", "new_ape", "new_assembly_id"]], on="observation_id", how="outer",
    suffixes=("_before", "_after"))
m["rel_change"] = (m["new_pred_t_after"] - m["new_pred_t_before"]) / m["new_pred_t_before"].abs()
c3 = {c: c3_affected(control_for(c)) for c in m["case_id"].dropna().unique()}
m["c3_affected_control"] = m["case_id"].map(c3)
m["rc_beam_concrete_kg_after"] = [rc_beam_concrete_after(c, a) for c, a in zip(m["case_id"], m["new_assembly_id"])]
# Amendment 01 guard set: controls C3 does not touch, and assemblies with no RC beam concrete.
m["in_guard_set"] = m["c3_affected_control"].eq(False) & m["rc_beam_concrete_kg_after"].fillna(0).eq(0)
m.to_csv(OUT / "all_observations_before_after.csv", index=False)
guard = m[m["in_guard_set"]]
moved = guard[guard["rel_change"].abs().gt(0.005) | guard["new_pred_t_after"].isna() | guard["new_pred_t_before"].isna()]
moved.to_csv(OUT / "A4_guard_violations.csv", index=False)
unknown = m[m["c3_affected_control"].isna()]["case_id"].nunique()
lines += ["## A4. Regression guard", "",
          f"Guard set (Amendment 01) = observations in controls C3 does not touch whose selected assembly has no RC beam concrete: {len(guard)} rows. "
          f"Moved by more than 0.5% or lost or gained: {len(moved)}. Controls not resolvable: {unknown} cases "
          "(these are not guarded; check by hand).",
          f"**A4 {'PASS' if moved.empty else 'FAIL'}** (see A4_guard_violations.csv).",
          "Not automated: beamless assemblies inside C3 controls (also guarded per Amendment 01) are listed in "
          "all_observations_before_after.csv with c3_affected_control=True and rc_beam_concrete_kg_after=0.", ""]

# ---------------------------------------------------------------- full report
by_src = pd.DataFrame({
    "n_before": base.groupby("source")["new_ape"].size(),
    "MdAPE_before": 100 * base.groupby("source")["new_ape"].median(),
    "n_after": new.groupby("source")["new_ape"].size(),
    "MdAPE_after": 100 * new.groupby("source")["new_ape"].median(),
}).round(1)
by_src.to_csv(OUT / "by_source_before_after.csv")
lines += ["## By source", "", "| Source | n before | MdAPE before | n after | MdAPE after |", "|---|---|---|---|---|"]
for s, r in by_src.iterrows():
    lines.append(f"| {s} | {r['n_before']:.0f} | {r['MdAPE_before']:.1f} | {r['n_after']:.0f} | {r['MdAPE_after']:.1f} |")
lines += ["", "A5 (no tuning after results) is procedural: record any later change as an amendment.", ""]

(OUT / "RESULTS.md").write_text("\n".join(lines))
print("\n".join(lines))
