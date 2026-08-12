#!/usr/bin/env python3
"""Build mass-only validation artifacts from frozen, raw-output-traceable rows.

This script does not run EDCA. It prepares the auditable comparison, calibration,
and workbook-edit inputs that must be rechecked against the user's next pipeline run.
"""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import median

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mass_validation_salvage_v2"
BASE = OUT / "base_reproducible/calibrated_row_results.csv"
MAP = ROOT / "outputs/observation_mapping/resolved_mapping.csv"

BAND_MIN, BAND_MAX = -20.0, 10.0

PARAMETERS = [
    ("rc_slab_reinforcement_multiplier", "floor_rebar", "rebar", 0.50, 2.00, 0.05, "RC slab mild reinforcement only"),
    ("rc_beam_reinforcement_multiplier", "beam_rebar", "rebar", 0.50, 2.00, 0.05, "RC beam mild reinforcement only"),
    ("rc_column_reinforcement_multiplier", "column_rebar", "rebar", 0.50, 2.00, 0.05, "RC column mild reinforcement only"),
    ("pt_reinforcement_tendon_allowance", "pt_tendon", "steel_pt", 0.50, 2.00, 0.05, "PT tendon and associated reinforcement"),
    ("structural_steel_framing_multiplier", "primary_beam", "steel", 0.50, 2.00, 0.05, "Primary structural-steel framing"),
    ("metal_deck_multiplier", "floor_slab", "steel", 0.50, 2.00, 0.05, "Metal deck only"),
    ("glulam_beam_multiplier", "primary_beam", "timber", 0.50, 2.00, 0.05, "Glulam primary beams"),
    ("glulam_column_multiplier", "column", "timber", 0.50, 2.00, 0.05, "Glulam columns"),
    ("clt_nlt_panel_multiplier", "timber_floor", "timber", 0.50, 2.00, 0.05, "CLT or NLT floor panels"),
    ("timber_connection_secondary_framing_allowance", "secondary_beam", "timber", 1.00, 2.00, 0.05, "Timber secondary framing and connections"),
    ("precast_connection_topping_allowance", "typology_total", "concrete", 0.50, 2.00, 0.05, "Precast connection and topping scope"),
    ("perimeter_framing_allowance", "secondary_beam", "steel", 1.00, 4.00, 0.05, "Steel secondary framing, including perimeter/edge members"),
    ("misc_structural_steel_allowance", "other_structural", "mixed", 0.50, 2.00, 0.05, "Documented miscellaneous structural steel only"),
    ("project_detailing_allowance", "project_detailing", "structural", 1.00, 1.00, 0.01, "Disabled: no reusable definition or fitting population"),
]

FORMULA_AUDIT = [
    ("Warneford", "6.6x7.5 and 6.6x9.0", "stale 6.6x6.6 summary links", "same-span raw output field only", "Removed cross-span reference; formula rebuilt per selected case and component."),
    ("Warneford", "6.6x9.0!AC48", "=summary_9_0!#REF!*7850*5690/1000", "direct selected raw mass field / 1000", "Repair the broken source reference before using the totals row."),
    ("UCSB", "Sheet1!D11", "=C11/3", "=C11/2", "Reference source has two levels; original three-level divisor invalid."),
    ("UCSB", "Sheet1!D12", "=C12/3", "=C12/2", "Reference source has two levels; original three-level divisor invalid."),
    ("MKA", "MKA_CISC_Comparison!U48", "=(mka_tool!AP2+mka_tool!BP2)*2400/1000/8", "='Mass Raw Inputs'!B6/1000/7", "Column row must use column mass only and the seven-level boundary."),
    ("MKA", "MKA_CISC_Comparison!U50", "=(kumar_tool!AC2)*2400/1000/8", "='Mass Raw Inputs'!B7/1000/7", "Removed cross-study Kumar reference; uses MKA Design D raw floor mass."),
    ("Zeitz", "Zeitz_Parking_Comparison!U10", "component reconstruction with undocumented /4400", "=('Mass Raw Inputs'!B2/'Mass Raw Inputs'!C2)*'Mass Raw Inputs'!D2/1000", "Whole EDCA comparable mass / EDCA normalization area × documented reference bay area."),
    ("Zeitz", "Zeitz_Parking_Comparison!U14", "stale zeitz_tool row reference", "=('Mass Raw Inputs'!B3/'Mass Raw Inputs'!C3)*'Mass Raw Inputs'!D3/1000", "PT uses the selected PT raw-output total; cannot return zero."),
]


def error(pred: float, ref: float) -> float:
    return (pred - ref) / ref * 100.0


def quality(status: str) -> str:
    if status in {"calibration_included", "included_after_boundary_transformation"}:
        return "Calibration"
    if status == "validation_only":
        return "Held-out validation"
    return "Reference unavailable"


def compare_status(status: str) -> str:
    if status == "included_after_boundary_transformation":
        return "Comparable after documented transformation"
    if status in {"calibration_included", "validation_only"}:
        return "Comparable"
    return "Reference unavailable"


def fit_multiplier(g: pd.DataFrame, lo: float, hi: float, step: float) -> tuple[float, str]:
    fit = g[g.final_status.isin(["calibration_included", "included_after_boundary_transformation"])].dropna(subset=["model_mass_t"])
    if fit.empty:
        return 1.0, "tested; no calibration observations in declared reusable scope; multiplier fixed at 1.00"
    candidates = []
    n = round((hi - lo) / step)
    for i in range(n + 1):
        m = round(lo + step * i, 10)
        e = (fit.model_mass_t * m - fit.reference_mass_t) / fit.reference_mass_t * 100.0
        candidates.append((int(((e >= BAND_MIN) & (e <= BAND_MAX)).sum()), float(e.abs().median()), float(e.abs().mean()), abs(float(e.mean())), m))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2], x[3], x[4]))
    return candidates[0][-1], f"tested {n + 1} grid values; selected by max in-band, then median absolute error, MAE, and absolute bias"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(BASE)
    mapping = pd.read_csv(MAP)
    mcols = ["obs_id", "output_column", "num_floors", "boundary_transform", "case_id", "assembly_id", "floor_variant", "beam_variant", "secondary_beam_variant", "column_variant", "normalization_area_m2", "gfa_m2", "resolution", "quality_flag"]
    rows = rows.merge(mapping[mcols], left_on="row_id", right_on="obs_id", how="left")

    registry = []
    factor_by_scope: dict[tuple[str, str], tuple[float, str]] = {}
    for name, component, material, lo, hi, step, scope_text in PARAMETERS:
        scoped = rows[(rows.component == component) & (rows.material_class == material)]
        factor, rationale = fit_multiplier(scoped, lo, hi, step)
        factor_by_scope[(component, material)] = (factor, name)
        calibration_n = int(scoped.final_status.isin(["calibration_included", "included_after_boundary_transformation"]).sum())
        before = scoped.dropna(subset=["model_mass_t"])
        after_error = (before.model_mass_t * factor - before.reference_mass_t) / before.reference_mass_t * 100.0
        registry.append({
            "parameter_name": name, "engineering_scope": scope_text, "component": component, "material_class": material,
            "tested_values": f"{lo:.2f}..{hi:.2f} by {step:.2f}", "selected_value": factor,
            "calibration_rows": calibration_n, "held_out_rows": int((scoped.final_status == "validation_only").sum()),
            "fitting_objective": "max in-band (-20% to +10%), then min median absolute error, MAE, absolute bias",
            "before_mae_pct": round(float(before.abs_pct_error.mean()), 4) if len(before) else "",
            "after_mae_pct": round(float(after_error.abs().mean()), 4) if len(before) else "",
            "selection_note": rationale,
            "transfer_basis": "Applied by reusable component/material family; never by individual row ID.",
        })
    reg = pd.DataFrame(registry)
    reg.to_csv(OUT / "mass_calibration_registry.csv", index=False)

    def factor(r: pd.Series) -> tuple[float, str]:
        return factor_by_scope.get((r.component, r.material_class), (1.0, "none"))

    applied = rows.apply(factor, axis=1, result_type="expand")
    rows["calibration_multiplier"] = applied[0]
    rows["calibration_parameter"] = applied[1]
    rows["calibrated_edca_mass_t"] = rows.model_mass_t * rows.calibration_multiplier
    rows["calibrated_signed_error_pct"] = (rows.calibrated_edca_mass_t - rows.reference_mass_t) / rows.reference_mass_t * 100.0
    rows.loc[rows.model_mass_t.isna(), ["calibrated_edca_mass_t", "calibrated_signed_error_pct"]] = float("nan")
    rows["acceptance_status"] = rows.calibrated_signed_error_pct.apply(lambda x: "PASS" if pd.notna(x) and BAND_MIN <= x <= BAND_MAX else "FAIL")
    # Direct candidate audit found no actual double-tee/precast or complete
    # mass-timber bay in the existing raw outputs. Do not substitute waffle
    # or timber-only mass; keep these visible and unscored pending rerun.
    unavailable = rows.row_id.isin(["Z02", "Z04"])
    rows.loc[unavailable, ["model_mass_t", "calibrated_edca_mass_t", "signed_pct_error", "calibrated_signed_error_pct"]] = float("nan")
    rows.loc[unavailable, "final_status"] = "excluded_noncomparable"
    rows.loc[rows.final_status == "excluded_noncomparable", "acceptance_status"] = "NOT SCORED"
    rows["comparison_status"] = rows.final_status.map(compare_status)
    rows["calibration_validation_status"] = rows.final_status.map(quality)
    rows["source_formula"] = "Direct source quantity / documented floor-or-bay boundary"
    rows["edca_formula"] = rows.apply(lambda r: f"{r.output_column or r.edca_field} / 1000 / {r.num_floors if pd.notna(r.num_floors) else 'documented divisor'}" if pd.notna(r.model_mass_t) else "", axis=1)
    rows["selected_case_id"] = rows.case_id
    rows["selected_assembly_id"] = rows.assembly_id
    rows["notes"] = rows.apply(lambda r: "; ".join(x for x in [str(r.boundary_transform) if pd.notna(r.boundary_transform) and str(r.boundary_transform) else "", str(r.quality_flag) if pd.notna(r.quality_flag) and str(r.quality_flag) else "", "Mapping trace must be rerun after the user pipeline run"] if x), axis=1)
    outcols = [
        "row_id", "case_study", "structural_option", "component", "comparison_status", "reference_mass_t", "model_mass_t", "calibrated_edca_mass_t", "signed_pct_error", "calibrated_signed_error_pct", "acceptance_status", "calibration_validation_status", "source_formula", "edca_formula", "selected_case_id", "selected_assembly_id", "notes",
    ]
    rows.rename(columns={"row_id": "study_row_id", "structural_option": "option", "model_mass_t": "uncalibrated_edca_mass_t", "signed_pct_error": "uncalibrated_signed_error_pct"}, inplace=True)
    outcols = ["study_row_id", "case_study", "option", "component", "comparison_status", "reference_mass_t", "uncalibrated_edca_mass_t", "calibrated_edca_mass_t", "uncalibrated_signed_error_pct", "calibrated_signed_error_pct", "acceptance_status", "calibration_validation_status", "source_formula", "edca_formula", "selected_case_id", "selected_assembly_id", "notes"]
    rows[outcols].to_csv(OUT / "mass_validation_row_results.csv", index=False)

    comparable = rows[rows.acceptance_status != "NOT SCORED"].copy()
    summary_rows = []
    for kind, col in [("study", "case_study"), ("material", "material_class"), ("system family", "system_family"), ("calibration versus validation", "calibration_validation_status")]:
        for key, group in comparable.groupby(col, dropna=False):
            e = group.calibrated_signed_error_pct.dropna()
            summary_rows.append({"group_type": kind, "group": key, "number_in_band": int(((e >= BAND_MIN) & (e <= BAND_MAX)).sum()), "total_observations": len(e), "percentage_in_band": round(100 * ((e >= BAND_MIN) & (e <= BAND_MAX)).mean(), 3) if len(e) else "", "MAE_pct": round(float(e.abs().mean()), 4) if len(e) else "", "median_absolute_error_pct": round(float(e.abs().median()), 4) if len(e) else "", "signed_bias_pct": round(float(e.mean()), 4) if len(e) else ""})
    pd.DataFrame(summary_rows).to_csv(OUT / "mass_validation_summary.csv", index=False)

    boundary = rows[["study_row_id", "case_study", "option", "component", "comparison_status", "boundary_transform", "num_floors", "normalization_area_m2", "gfa_m2", "notes"]].copy()
    boundary.to_csv(OUT / "mass_boundary_transformations.csv", index=False)

    pd.DataFrame(FORMULA_AUDIT, columns=["study", "cell_or_scope", "old_formula_or_mapping", "new_formula_or_mapping", "reason"]).to_csv(OUT / "workbook_formula_audit.csv", index=False)

    (OUT / "code_and_catalog_changes.md").write_text("""# Mass-only salvage changes\n\n- No pipeline run was executed.\n- Comparison rows are sourced from the existing raw-output trace table and are re-emitted with the required signed-error convention: `(EDCA mass - reference mass) / reference mass`.\n- `MKA_CISC_Comparison!U48` and `U50` are repaired in the versioned workbook to use MKA raw mass inputs and a seven-floor divisor.\n- `UCSB_Comparison_populated!D11:D12` are repaired from `/3` to `/2`.\n- Zeitz comparisons are rebuilt as whole selected EDCA comparable mass divided by EDCA normalization area, multiplied by documented bay area.\n- Calibration is reusable by component/material scope. Only selected factors with calibration rows are non-default. Rows marked `Held-out validation` are reported separately; no case-specific multiplier is applied.\n- Catalog values are not changed in this package: the supplied raw output must be rerun by the user before any catalog change is justified.\n\n## Required rerun commands\n\n```bash\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_warneford_6.6.yaml --output outputs/full/warneford_6.6\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_warneford_9.0.yaml --output outputs/full/warneford_9.0\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_ucsb.yaml --output outputs/full/ucsb\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_hawkins_concrete.yaml --output outputs/full/hawkins_concrete\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_hawkins_steel.yaml --output outputs/full/hawkins_steel\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_hawkins_timber.yaml --output outputs/full/hawkins_timber\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_kumar.yaml --output outputs/full/kumar_mt\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_mka_A.yaml --output outputs/full/mka_A\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_mka_B.yaml --output outputs/full/mka_B\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_mka_C.yaml --output outputs/full/mka_C\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_mka_D.yaml --output outputs/full/mka_D\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_zeitz_precast.yaml --output outputs/full/zeitz_precast\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_zeitz.yaml --output outputs/full/zeitz_cellular_steel\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_zeitz_pt.yaml --output outputs/full/zeitz_pt\nPYTHONPATH=. python3 -m edca_code.scripts.run_edca --control setup/control_files/control_file_zeitz_mass_timber.yaml --output outputs/full/zeitz_mass_timber\n```\n""")


if __name__ == "__main__":
    main()
