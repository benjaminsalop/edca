#!/usr/bin/env python3
"""Deterministic build for the EDCA Calibration V1 (repaired/reproducible) release.

Regenerates every derived Calibration V1 artifact from authoritative inputs only:
  - outputs/calibration_v1/uncalibrated_row_results.csv     (row-level model output)
  - outputs/calibration_v1/final_observation_status_matrix.csv (authoritative status)
  - calibration_specs/calibration_v1_parameter_spec.json    (scope, bounds, grid, rule)

Parameters are applied by declared (component, material_class) SCOPE, never by an
observation-ID list. This script does not read any previously-derived calibrated
file (calibrated_row_results.csv, parameter_search_log.csv, calibration_parameter_
registry.csv, validation_only_results.csv, the two before/after summaries, or
either report) as a computational input -- those are only opened afterward, by the
separate compare_against_release() step, purely for a side-by-side diff.

Usage:
    PYTHONPATH=. python3 scripts/build_calibration_v1.py --out outputs/calibration_v1_1_build
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AUTHORITATIVE_ROW_RESULTS = Path("outputs/calibration_v1/uncalibrated_row_results.csv")
AUTHORITATIVE_STATUS_MATRIX = Path("outputs/calibration_v1/final_observation_status_matrix.csv")
PARAMETER_SPEC = Path("calibration_specs/calibration_v1_parameter_spec.json")

# Files from the prior release this script must NEVER read for computation --
# only compare_against_release() may open these, and only after the new build
# is fully written.
PRIOR_RELEASE_DERIVED_FILES = [
    "outputs/calibration_v1/calibrated_row_results.csv",
    "outputs/calibration_v1/parameter_search_log.csv",
    "outputs/calibration_v1/calibration_parameter_registry.csv",
    "outputs/calibration_v1/validation_only_results.csv",
    "outputs/calibration_v1/family_error_summary_before_after.csv",
    "outputs/calibration_v1/case_study_error_summary_before_after.csv",
    "outputs/calibration_v1/calibration_v1_report.md",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_hash() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def pip_freeze() -> str:
    return subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    ).stdout


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = pd.read_csv(AUTHORITATIVE_ROW_RESULTS, low_memory=False)
    matrix = pd.read_csv(AUTHORITATIVE_STATUS_MATRIX, low_memory=False)
    spec = json.loads(PARAMETER_SPEC.read_text())

    # Cross-validate the two authoritative inputs agree before trusting either.
    merged = rows.merge(
        matrix[["obs_id", "final_status"]], left_on="row_id", right_on="obs_id", how="left",
        suffixes=("_rows", "_matrix"),
    )
    mismatched = merged[merged["final_status_rows"] != merged["final_status_matrix"]]
    if not mismatched.empty:
        raise SystemExit(
            f"FATAL: {len(mismatched)} row(s) disagree on final_status between "
            f"{AUTHORITATIVE_ROW_RESULTS} and {AUTHORITATIVE_STATUS_MATRIX}: "
            f"{mismatched['row_id'].tolist()}"
        )
    missing = set(rows["row_id"]) ^ set(matrix["obs_id"])
    if missing:
        raise SystemExit(f"FATAL: obs_id sets differ between the two authoritative inputs: {missing}")

    return rows, matrix, spec


def in_band(signed_pct_error: pd.Series, band: dict) -> pd.Series:
    return (signed_pct_error >= band["min_signed_pct_error"]) & (
        signed_pct_error <= band["max_signed_pct_error"]
    )


def grid_search_one_parameter(
    df: pd.DataFrame, param: dict, spec: dict
) -> tuple[float, pd.DataFrame]:
    """Grid-search a single parameter's multiplier by its declared scope.

    Only rows matching the parameter's (component, material_class) scope AND
    belonging to the fitting population contribute to the selection metrics --
    exactly mirroring the acceptance-band / calibration-only-rows rule in the
    original sprint spec, but computed fresh here rather than trusted from a
    prior artifact.
    """
    scope = param["scope"]
    scope_mask = (df["component"] == scope["component"]) & (
        df["material_class"] == scope["material_class"]
    )
    fitting_mask = scope_mask & df["final_status"].isin(spec["fitting_population_statuses"])
    fitting = df.loc[fitting_mask].copy()
    if fitting.empty:
        raise SystemExit(f"FATAL: parameter {param['name']} scope matches zero fitting-population rows")

    lower, upper, step = param["lower_bound"], param["upper_bound"], param["grid_step"]
    n_steps = round((upper - lower) / step)
    grid = [round(lower + i * step, 10) for i in range(n_steps + 1)]

    log_rows = []
    for mult in grid:
        calibrated_mass = fitting["model_mass_t"] * mult
        signed = (calibrated_mass - fitting["reference_mass_t"]) / fitting["reference_mass_t"] * 100.0
        band_hit = in_band(signed, spec["acceptance_band"])
        log_rows.append(
            {
                "parameter": param["name"],
                "mult": mult,
                "n": len(fitting),
                "n_in_band": int(band_hit.sum()),
                "median_abs_pct_error": float(signed.abs().median()),
                "mae": float(signed.abs().mean()),
                "signed_bias": float(signed.mean()),
            }
        )
    log_df = pd.DataFrame(log_rows)

    rule = spec["selection_rule"]
    sort_cols, ascending = [], []
    for criterion in rule:
        if criterion == "max_n_in_band":
            sort_cols.append("n_in_band"); ascending.append(False)
        elif criterion == "min_median_abs_pct_error":
            sort_cols.append("median_abs_pct_error"); ascending.append(True)
        elif criterion == "min_mae":
            sort_cols.append("mae"); ascending.append(True)
        elif criterion == "min_abs_signed_bias":
            log_df["_abs_signed_bias"] = log_df["signed_bias"].abs()
            sort_cols.append("_abs_signed_bias"); ascending.append(True)
        else:
            raise SystemExit(f"FATAL: unknown selection_rule criterion {criterion!r}")
    ranked = log_df.sort_values(sort_cols, ascending=ascending, kind="mergesort")
    fitted_mult = float(ranked.iloc[0]["mult"])
    log_df = log_df.drop(columns=[c for c in log_df.columns if c.startswith("_")])
    return fitted_mult, log_df


def apply_parameters(df: pd.DataFrame, spec: dict, fitted: dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    out["applied_multiplier"] = 1.0
    out["applied_parameter"] = ""
    for param in spec["parameters"]:
        scope = param["scope"]
        mult = fitted[param["name"]]
        scope_mask = (out["component"] == scope["component"]) & (
            out["material_class"] == scope["material_class"]
        )
        # Scope-based application: every row matching this parameter's declared
        # scope receives the multiplier, regardless of calibration/validation
        # status. There is no observation-ID list anywhere in this function.
        out.loc[scope_mask, "applied_multiplier"] = mult
        out.loc[scope_mask, "applied_parameter"] = param["name"]

    out["calibrated_model_mass_t"] = out["model_mass_t"] * out["applied_multiplier"]
    out["calibrated_signed_pct_error"] = (
        (out["calibrated_model_mass_t"] - out["reference_mass_t"]) / out["reference_mass_t"] * 100.0
    )
    out["calibrated_abs_pct_error"] = out["calibrated_signed_pct_error"].abs()
    band = spec["acceptance_band"]
    out["calibrated_in_band"] = in_band(out["calibrated_signed_pct_error"], band)
    # NaN model rows (excluded_noncomparable) must stay NaN/False, not silently 0.
    excluded = out["model_mass_t"].isna()
    out.loc[excluded, ["calibrated_model_mass_t", "calibrated_signed_pct_error", "calibrated_abs_pct_error"]] = np.nan
    out.loc[excluded, "calibrated_in_band"] = False
    return out


def build_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    comparable = df[df["abs_pct_error"].notna()].copy()
    rows = []
    for key, g in comparable.groupby(group_col, dropna=False):
        rows.append(
            {
                group_col: key,
                "n": len(g),
                "before_in_band_n": int(g["in_band"].sum()),
                "before_in_band_pct": round(100.0 * g["in_band"].mean(), 1),
                "before_MAE": round(g["abs_pct_error"].mean(), 2),
                "before_median_abs": round(g["abs_pct_error"].median(), 2),
                "before_signed_bias": round(g["signed_pct_error"].mean(), 2),
                "after_in_band_n": int(g["calibrated_in_band"].sum()),
                "after_in_band_pct": round(100.0 * g["calibrated_in_band"].mean(), 1),
                "after_MAE": round(g["calibrated_abs_pct_error"].mean(), 2),
                "after_median_abs": round(g["calibrated_abs_pct_error"].median(), 2),
                "after_signed_bias": round(g["calibrated_signed_pct_error"].mean(), 2),
            }
        )
    return pd.DataFrame(rows)


def headline_metrics(df: pd.DataFrame) -> dict:
    comparable = df[df["abs_pct_error"].notna()]
    return {
        "n_total": len(df),
        "n_comparable": len(comparable),
        "in_band_before": int(comparable["in_band"].sum()),
        "in_band_after": int(comparable["calibrated_in_band"].sum()),
        "mae_before": round(float(comparable["abs_pct_error"].mean()), 2),
        "mae_after": round(float(comparable["calibrated_abs_pct_error"].mean()), 2),
        "median_abs_before": round(float(comparable["abs_pct_error"].median()), 2),
        "median_abs_after": round(float(comparable["calibrated_abs_pct_error"].median()), 2),
        "signed_bias_before": round(float(comparable["signed_pct_error"].mean()), 2),
        "signed_bias_after": round(float(comparable["calibrated_signed_pct_error"].mean()), 2),
    }


def run_assertions(df: pd.DataFrame, spec: dict, fitted: dict[str, float], metrics: dict) -> list[str]:
    """Fail loudly (raise) on any mismatch. Returns the list of assertions that passed, for logging."""
    passed = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            raise SystemExit(f"ASSERTION FAILED: {name}. {detail}")
        passed.append(name)

    counts = spec["expected_row_counts"]
    check("total_rows", len(df) == counts["total"], f"got {len(df)}")
    comparable = df[df["abs_pct_error"].notna()]
    check("modeled_comparable_rows", len(comparable) == counts["modeled_comparable"], f"got {len(comparable)}")
    calib_n = df["final_status"].isin(spec["fitting_population_statuses"]).sum()
    check("calibration_set_rows", calib_n == counts["calibration_set"], f"got {calib_n}")
    val_n = df["final_status"].isin(spec["validation_statuses"]).sum()
    check("validation_only_rows", val_n == counts["validation_only"], f"got {val_n}")
    excl_n = df["final_status"].isin(spec["excluded_statuses"]).sum()
    check("excluded_rows", excl_n == counts["excluded"], f"got {excl_n}")

    val_rows = df[df["final_status"].isin(spec["validation_statuses"])]
    check(
        "validation_only_multiplier_is_1.0",
        (val_rows["applied_multiplier"] == 1.0).all(),
        f"non-1.0 multipliers on validation rows: {val_rows.loc[val_rows.applied_multiplier != 1.0, 'row_id'].tolist()}",
    )
    val_comparable = val_rows[val_rows["abs_pct_error"].notna()]
    check(
        "validation_only_masses_unchanged",
        np.allclose(val_comparable["model_mass_t"], val_comparable["calibrated_model_mass_t"], equal_nan=True),
        "validation-only calibrated_model_mass_t differs from model_mass_t",
    )
    check(
        "validation_only_errors_unchanged",
        np.allclose(val_comparable["signed_pct_error"], val_comparable["calibrated_signed_pct_error"], equal_nan=True),
        "validation-only calibrated_signed_pct_error differs from signed_pct_error",
    )
    check(
        "validation_only_in_band_flags_unchanged",
        (val_comparable["in_band"] == val_comparable["calibrated_in_band"]).all(),
        "validation-only in_band flag changed after calibration",
    )

    expected_vals = spec["expected_fitted_values"]
    for name, expected in expected_vals.items():
        check(f"fitted_value_{name}", abs(fitted[name] - expected) < 1e-9, f"got {fitted[name]}, expected {expected}")

    tol = spec["expected_headline_metrics"]["tolerance_abs"]
    exp = spec["expected_headline_metrics"]
    for key in ["in_band_before", "in_band_after"]:
        check(f"headline_{key}", metrics[key] == exp[key], f"got {metrics[key]}, expected {exp[key]}")
    for key in ["mae_before", "mae_after", "median_abs_before", "median_abs_after", "signed_bias_before", "signed_bias_after"]:
        check(f"headline_{key}", abs(metrics[key] - exp[key]) <= tol, f"got {metrics[key]}, expected {exp[key]} +/- {tol}")

    return passed


def compare_against_release(new_dir: Path, old_dir: Path = Path("outputs/calibration_v1")) -> str:
    """Read the PRIOR release's derived files only for a side-by-side diff -- never as
    computational input to the new build (that build already completed by this point)."""
    lines = ["# Comparison: new build vs prior outputs/calibration_v1/", ""]
    file_pairs = [
        ("calibrated_row_results.csv", "row_id"),
        ("validation_only_results.csv", "row_id"),
        ("family_error_summary_before_after.csv", "system_family"),
        ("case_study_error_summary_before_after.csv", "case_study"),
    ]
    for fname, key in file_pairs:
        new_path, old_path = new_dir / fname, old_dir / fname
        if not old_path.exists():
            lines.append(f"## {fname}\nNo prior file to compare -- SKIPPED.\n")
            continue
        new_df = pd.read_csv(new_path, low_memory=False)
        old_df = pd.read_csv(old_path, low_memory=False)
        lines.append(f"## {fname}")
        lines.append(f"- prior rows: {len(old_df)}, new rows: {len(new_df)}")
        common_cols = [c for c in old_df.columns if c in new_df.columns]
        if key in common_cols:
            merged = old_df[common_cols].merge(new_df[common_cols], on=key, suffixes=("_prior", "_new"))
            num_cols = [
                c for c in common_cols
                if c != key
                and pd.api.types.is_numeric_dtype(old_df[c])
                and not pd.api.types.is_bool_dtype(old_df[c])
                and pd.api.types.is_numeric_dtype(new_df[c])
                and not pd.api.types.is_bool_dtype(new_df[c])
            ]
            max_abs_diff = 0.0
            for c in num_cols:
                d = (merged[f"{c}_prior"] - merged[f"{c}_new"]).abs()
                max_abs_diff = max(max_abs_diff, float(d.max()) if len(d) else 0.0)
            lines.append(f"- max abs numeric diff across {len(num_cols)} shared numeric columns: {max_abs_diff:.4f}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/calibration_v1_1_build")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, matrix, spec = load_inputs()

    fitted: dict[str, float] = {}
    search_logs = []
    for param in spec["parameters"]:
        mult, log_df = grid_search_one_parameter(rows, param, spec)
        fitted[param["name"]] = mult
        search_logs.append(log_df)
    search_log = pd.concat(search_logs, ignore_index=True)

    calibrated = apply_parameters(rows, spec, fitted)

    registry_rows = []
    for param in spec["parameters"]:
        scope = param["scope"]
        scope_mask = (calibrated["component"] == scope["component"]) & (
            calibrated["material_class"] == scope["material_class"]
        )
        registry_rows.append(
            {
                "parameter_name": param["name"],
                "scope_component": scope["component"],
                "scope_material_class": scope["material_class"],
                "lower_bound": param["lower_bound"],
                "upper_bound": param["upper_bound"],
                "grid_step": param["grid_step"],
                "fitted_value": fitted[param["name"]],
                "n_rows_in_scope_total": int(scope_mask.sum()),
                "n_rows_in_scope_fitting_population": int(
                    (scope_mask & calibrated["final_status"].isin(spec["fitting_population_statuses"])).sum()
                ),
                "affected_observations_verification_only": ",".join(
                    sorted(calibrated.loc[scope_mask, "row_id"].tolist())
                ),
            }
        )
    registry = pd.DataFrame(registry_rows)

    validation_only = calibrated[calibrated["final_status"].isin(spec["validation_statuses"])].copy()
    family_summary = build_summary(calibrated, "system_family")
    case_summary = build_summary(calibrated, "case_study")
    metrics = headline_metrics(calibrated)

    passed_assertions = run_assertions(calibrated, spec, fitted, metrics)

    calibrated.to_csv(out_dir / "calibrated_row_results.csv", index=False)
    validation_only.to_csv(out_dir / "validation_only_results.csv", index=False)
    family_summary.to_csv(out_dir / "family_error_summary_before_after.csv", index=False)
    case_summary.to_csv(out_dir / "case_study_error_summary_before_after.csv", index=False)
    search_log.to_csv(out_dir / "parameter_search_log.csv", index=False)
    registry.to_csv(out_dir / "calibration_parameter_registry.csv", index=False)
    (out_dir / "headline_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "assertions_passed.json").write_text(json.dumps(passed_assertions, indent=2))

    provenance = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit_hash(),
        "input_hashes": {
            str(AUTHORITATIVE_ROW_RESULTS): sha256_file(AUTHORITATIVE_ROW_RESULTS),
            str(AUTHORITATIVE_STATUS_MATRIX): sha256_file(AUTHORITATIVE_STATUS_MATRIX),
            str(PARAMETER_SPEC): sha256_file(PARAMETER_SPEC),
        },
        "command": " ".join(sys.argv),
        "fitted_values": fitted,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (out_dir / "pip_freeze.txt").write_text(pip_freeze())

    output_hashes = {
        f.name: sha256_file(f) for f in sorted(out_dir.glob("*.csv"))
    }
    (out_dir / "output_hashes.json").write_text(json.dumps(output_hashes, indent=2))

    comparison = compare_against_release(out_dir)
    (out_dir / "comparison_vs_prior_release.md").write_text(comparison)

    print(f"Build complete: {out_dir}")
    print(f"Fitted parameters: {fitted}")
    print(f"Headline metrics: {metrics}")
    print(f"All {len(passed_assertions)} assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
