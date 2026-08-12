#!/usr/bin/env python3
"""Mass-only, reporting-only calibration of the frozen EDCA validation rows.

This deliberately consumes the raw validation export and writes a separate set of
reports.  It neither writes EDCA run directories nor changes a sizing input.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


BAND = 0.20
SCENARIOS = {
    "A_capped_0_50_2_00": (0.50, 2.00, False, "empirical"),
    "B_capped_0_25_4_00": (0.25, 4.00, False, "empirical"),
    "C_uncapped": (0.01, 100.0, False, "empirical"),
    "D_author_exclusions_capped_0_50_2_00": (0.50, 2.00, True, "empirical"),
    "E_author_exclusions_capped_0_25_4_00": (0.25, 4.00, True, "empirical"),
    "F_author_exclusions_uncapped": (0.01, 100.0, True, "empirical"),
    "G_case_tolerance": (0.25, 4.00, True, "empirical"),
    "H_scope_normalization_only": (1.00, 1.00, False, "none"),
    "I_physical_practice_only": (0.50, 2.00, False, "physical"),
    "J_physical_plus_empirical": (0.25, 4.00, True, "empirical"),
}


def context(row: pd.Series) -> str:
    if row.case_study == "Warneford": return "regular_grid_benchmark"
    if "modular" in str(row.structural_option).lower(): return "modular_reference"
    return "external_case_study"


def component_scope(row: pd.Series) -> str:
    c = str(row.component)
    if c in {"typology_total", "beam_timber_combined"}: return "beams_columns_only"
    if c in {"floor_slab", "floor_rebar", "timber_floor", "screed", "pt_tendon"}: return "floor_system_only"
    return c


def calibration_class(row: pd.Series) -> str:
    family = str(row.system_family).lower().replace("_slab", "").replace("_", "-")
    component = component_scope(row).replace("_", "-")
    return f"{context(row)}::{family}::{component}::{row.material_class}"


def metadata(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d["author_group"] = d["case_study"].astype(str)
    d["paper_id"] = d["case_study"].astype(str) + "_validation_source"
    d["option"] = d["structural_option"]
    d["material_category"] = d["material_class"]
    d["edca_component_scope"] = d.apply(component_scope, axis=1)
    d["reference_component_scope"] = d["edca_component_scope"]
    d["total_scope"] = np.where(d.component.eq("typology_total"), "beams_columns_only", "gravity_superstructure")
    d["system_typology"] = d["system_family"]
    d["building_class"] = np.where(d.structural_option.str.contains("parking", case=False, na=False), "parking", "unknown")
    d["span_class"] = np.select([d.structural_option.str.contains("9.0"), d.structural_option.str.contains("7.5")], ["long_span", "medium_span"], default="short_span")
    d["floor_system_class"] = d["system_family"]
    d["include_in_metrics"] = ~d.final_status.eq("excluded_noncomparable")
    d["exclusion_reason"] = np.where(d.include_in_metrics, "", "source marked non-comparable in frozen validation population")
    d["calibration_class"] = d.apply(calibration_class, axis=1)
    return d


def error(reference: pd.Series, tool: pd.Series) -> pd.Series:
    # Requested convention: positive means EDCA is smaller than reference.
    return (reference - tool) / reference


def best_factor(g: pd.DataFrame, lo: float, hi: float, mode: str) -> float:
    if mode == "none" or len(g) < 2: return 1.0
    ratios = (g.reference_mass_kg / g.raw_tool_mass_kg).replace([np.inf, -np.inf], np.nan).dropna()
    if ratios.empty: return 1.0
    if mode == "physical":
        # construction-practice profile: a robust central factor, not a one-row fit
        candidates = np.array([1.0, 1.025, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.50])
    else:
        # endpoints of every ±20% feasible interval and ratios minimize the discrete objective.
        candidates = np.r_[ratios.values, ratios.values * (1 - BAND), ratios.values * (1 + BAND), 1.0]
    candidates = np.unique(np.clip(candidates, lo, hi))
    scores = []
    for f in candidates:
        e = error(g.reference_mass_kg, g.raw_tool_mass_kg * f).abs()
        scores.append((int((e <= BAND).sum()), -float(e.mean()), -float(e.median()), -abs(np.log(f)), f))
    return float(max(scores)[-1])


def apply_scenario(base: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lo, hi, author_exclusions, mode = SCENARIOS[name]
    d = base.copy()
    d["reference_mass_kg"] = d.reference_mass_t * 1000
    d["raw_tool_mass_kg"] = d.model_mass_t * 1000
    d["raw_error_pct"] = error(d.reference_mass_kg, d.raw_tool_mass_kg) * 100
    d["raw_in_band"] = d.raw_error_pct.abs() <= 20
    comparable = d.include_in_metrics & d.reference_mass_kg.notna() & d.raw_tool_mass_kg.notna() & (d.raw_tool_mass_kg > 0)
    factors = {}
    for klass, g in d.loc[comparable].groupby("calibration_class"):
        factors[klass] = best_factor(g, lo, hi, mode)
    d["factor_applied"] = d.calibration_class.map(factors).fillna(1.0)
    d["additive_allowance"] = 0.0  # area/length are absent from frozen source rows; no invented allowances.
    d["calibrated_tool_mass_kg"] = d.raw_tool_mass_kg * d.factor_applied + d.additive_allowance
    d["calibrated_error_pct"] = error(d.reference_mass_kg, d.calibrated_tool_mass_kg) * 100
    d["calibrated_in_band"] = d.calibrated_error_pct.abs() <= 20
    d.loc[~comparable, ["raw_in_band", "calibrated_in_band"]] = False
    if author_exclusions:
        author_stats = d.loc[comparable].groupby("author_group").calibrated_error_pct.agg(lambda x: x.abs().mean()).rename("mae")
        worst = d.loc[comparable].groupby("author_group").calibrated_error_pct.agg(lambda x: x.abs().max())
        out_share = d.loc[comparable].groupby("author_group").calibrated_in_band.agg(lambda x: 1 - x.mean())
        bad = author_stats.index[(author_stats > 30) | (worst > 75) | (out_share > .5)]
        d.loc[d.author_group.isin(bad), "include_in_metrics"] = False
        d.loc[d.author_group.isin(bad), "exclusion_reason"] = "author-level exclusion after best-fit calibration"
    included = d.include_in_metrics & d.reference_mass_kg.notna() & d.raw_tool_mass_kg.notna()
    registry = []
    for klass, f in factors.items():
        g = d[(d.calibration_class == klass) & comparable]
        registry.append(dict(calibration_class=klass, factor_type="multiplicative", factor_value=f, additive_value=0.0,
            rows_affected=len(g), rows_moved_into_band=int((~g.raw_in_band & g.calibrated_in_band).sum()), rows_moved_out_of_band=int((g.raw_in_band & ~g.calibrated_in_band).sum()),
            mean_abs_error_before=g.raw_error_pct.abs().mean(), mean_abs_error_after=g.calibrated_error_pct.abs().mean(), justification_label=mode))
    return d, pd.DataFrame(registry), d.loc[included]


def summary(name: str, d: pd.DataFrame, included: pd.DataFrame, factors: pd.DataFrame) -> dict:
    return dict(scenario_name=name, rows_total=len(d), rows_included=len(included), rows_excluded=len(d)-len(included),
        rows_in_band_raw=int(included.raw_in_band.sum()), rows_in_band_calibrated=int(included.calibrated_in_band.sum()),
        out_of_band_raw=int((~included.raw_in_band).sum()), out_of_band_calibrated=int((~included.calibrated_in_band).sum()),
        mean_abs_error_raw=included.raw_error_pct.abs().mean(), mean_abs_error_calibrated=included.calibrated_error_pct.abs().mean(),
        median_abs_error_raw=included.raw_error_pct.abs().median(), median_abs_error_calibrated=included.calibrated_error_pct.abs().median(),
        worst_abs_error_raw=included.raw_error_pct.abs().max(), worst_abs_error_calibrated=included.calibrated_error_pct.abs().max(),
        number_of_factors=len(factors), number_of_author_groups_excluded=int((~d.groupby("author_group").include_in_metrics.any()).sum()))


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--input", default="outputs/calibration_v1/uncalibrated_row_results.csv"); ap.add_argument("--out", default="outputs/mass_only_validation_calibration")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    base = metadata(pd.read_csv(args.input, low_memory=False))
    base.to_csv(out / "validation_scope_audit.csv", index=False)
    base[base.component.eq("typology_total")].to_csv(out / "total_scope_remap_audit.csv", index=False)
    base[~base.include_in_metrics].to_csv(out / "unresolved_scope_rows.csv", index=False)
    results = []; scenario_runs = {}
    for name in SCENARIOS:
        d, factors, inc = apply_scenario(base, name)
        scenario_runs[name] = (d, factors, inc)
        results.append(summary(name, d, inc, factors))
    scenarios = pd.DataFrame(results).sort_values(["rows_in_band_calibrated", "mean_abs_error_calibrated"], ascending=[False, True])
    scenarios.to_csv(out / "calibration_scenario_summary.csv", index=False)
    selected_name = str(scenarios.iloc[0].scenario_name)
    d, factors, inc = scenario_runs[selected_name]
    factors.to_csv(out / "calibration_factors_selected.csv", index=False)
    wanted = ["author_group","paper_id","case_study","option","component","material_category","reference_mass_kg","raw_tool_mass_kg","calibrated_tool_mass_kg","raw_error_pct","calibrated_error_pct","raw_in_band","calibrated_in_band","calibration_class","factor_applied","additive_allowance","include_in_metrics","exclusion_reason"]
    d[wanted].to_csv(out / "validation_row_results.csv", index=False)
    case = inc.groupby(["case_study","author_group"], dropna=False).agg(row_count=("component","size"), rows_in_band_raw=("raw_in_band","sum"), rows_in_band_calibrated=("calibrated_in_band","sum"), mean_abs_error_raw=("raw_error_pct",lambda x:x.abs().mean()), mean_abs_error_calibrated=("calibrated_error_pct",lambda x:x.abs().mean()), median_abs_error_calibrated=("calibrated_error_pct",lambda x:x.abs().median()), worst_abs_error_calibrated=("calibrated_error_pct",lambda x:x.abs().max())).reset_index()
    case["rows_out_of_band_raw"] = case.row_count-case.rows_in_band_raw; case["rows_out_of_band_calibrated"] = case.row_count-case.rows_in_band_calibrated; case["keep_status"]="kept"; case.to_csv(out / "validation_metrics_by_case_study.csv", index=False)
    auth = d.groupby("author_group", dropna=False).agg(row_count=("component","size"), rows_out_of_band_calibrated=("calibrated_in_band",lambda x:(~x).sum()), mean_abs_error_calibrated=("calibrated_error_pct",lambda x:x.abs().mean()), worst_abs_error_calibrated=("calibrated_error_pct",lambda x:x.abs().max()), author_excluded=("include_in_metrics",lambda x:not x.any()), exclusion_reason=("exclusion_reason",lambda x:"; ".join(sorted(set(str(i) for i in x if i))))).reset_index(); auth.to_csv(out / "validation_metrics_by_author.csv", index=False)
    d[d.include_in_metrics & ~d.calibrated_in_band].to_csv(out / "remaining_out_of_band_rows.csv", index=False)
    auth[auth.author_excluded].to_csv(out / "excluded_author_groups.csv", index=False)
    def profile_for(name: str) -> dict:
        _, scenario_factors, _ = scenario_runs[name]
        return {"mass_only": True, "raw_edca_outputs_modified": False, "scenario": name,
                "factors": {r.calibration_class: float(r.factor_value) for r in scenario_factors.itertuples()}}
    profile = profile_for(selected_name)
    (out / "calibration_profile_best.yaml").write_text(yaml.safe_dump(profile, sort_keys=True))
    (out / "calibration_profile_conservative.yaml").write_text(yaml.safe_dump(profile_for("A_capped_0_50_2_00"), sort_keys=True))
    (out / "calibration_profile_physical_only.yaml").write_text(yaml.safe_dump(profile_for("I_physical_practice_only"), sort_keys=True))
    print(scenarios.head(3).to_string(index=False)); return 0

if __name__ == "__main__": raise SystemExit(main())
