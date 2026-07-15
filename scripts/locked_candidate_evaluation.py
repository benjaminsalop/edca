#!/usr/bin/env python3
"""Locked mass-prediction audit harness for production-model candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
LOCKED_REFERENCE = REPO / "outputs/calibration_v1/uncalibrated_row_results.csv"
LOCKED_STATUS_MATRIX = REPO / "outputs/calibration_v1/final_observation_status_matrix.csv"
MIN_SIGNED_ERROR = -20.0
MAX_SIGNED_ERROR = 10.0
PRODUCTION_DIRS = ("edca_code/", "inputs/canonical/", "inputs/source/", "setup/control_files/")
CALIBRATION_STATUSES = {"calibration_included", "included_after_boundary_transformation"}
VALIDATION_STATUSES = {"validation_only"}
EXCLUDED_STATUSES = {"excluded_noncomparable"}
EXPECTED_RELEASE = {
    "total": 98,
    "modeled": 92,
    "calibration": 34,
    "validation_only": 58,
    "excluded": 6,
    "overall_in_band": 59,
    "calibration_in_band": 20,
    "validation_in_band": 39,
    "overall_mae": 20.289928,
    "overall_median_abs_error": 7.583190,
    "overall_signed_bias": -4.327493,
}


def run(cmd: list[str], *, cwd: Path, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check, env=env)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_id(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def _clean_status(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def read_table(path: Path, *, status_matrix_path: Path | None = LOCKED_STATUS_MATRIX) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    out = df.copy()
    if "row_id" in out.columns:
        out = out.rename(
            columns={
                "row_id": "obs_id",
                "structural_option": "design_option",
                "reference_mass_t": "ref_mass_t",
                "model_mass_t": "after_prediction_t",
            }
        )
    if "final_status" not in out.columns and "calibration_status" in out.columns:
        out["final_status"] = out["calibration_status"]
    required = {"obs_id", "case_study", "component", "material_class", "ref_mass_t", "after_prediction_t", "final_status"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns after normalization: {sorted(missing)}")

    out["obs_id"] = _clean_id(out["obs_id"])
    out["final_status"] = _clean_status(out["final_status"])
    if out["obs_id"].isna().any() or out["obs_id"].eq("").any():
        raise ValueError(f"{path} contains null/empty observation IDs")
    if out["obs_id"].duplicated().any():
        dupes = sorted(out.loc[out["obs_id"].duplicated(keep=False), "obs_id"].astype(str).unique())
        raise ValueError(f"{path} contains duplicate observation IDs: {dupes}")

    if status_matrix_path is not None and status_matrix_path.exists() and path.resolve() == LOCKED_REFERENCE.resolve():
        status = pd.read_csv(status_matrix_path, low_memory=False)
        status["obs_id"] = _clean_id(status["obs_id"])
        status["final_status"] = _clean_status(status["final_status"])
        merged = out.merge(
            status[["obs_id", "final_status", "ref_mass_t", "manifest_run"]],
            on="obs_id",
            how="outer",
            suffixes=("", "_status"),
            indicator=True,
        )
        if not (merged["_merge"] == "both").all():
            missing_ids = merged.loc[merged["_merge"] != "both", "obs_id"].astype(str).tolist()
            raise ValueError(f"{path} and {status_matrix_path} disagree on observation IDs: {missing_ids}")
        if not (merged["final_status"] == merged["final_status_status"]).all():
            bad = merged.loc[merged["final_status"] != merged["final_status_status"], "obs_id"].astype(str).tolist()
            raise ValueError(f"{path} and {status_matrix_path} disagree on final_status: {bad}")
        ref_delta = (pd.to_numeric(merged["ref_mass_t"], errors="coerce") - pd.to_numeric(merged["ref_mass_t_status"], errors="coerce")).abs()
        if ref_delta.fillna(0).max() > 1e-9:
            raise ValueError(f"{path} and {status_matrix_path} disagree on reference masses")
        out["manifest_run"] = merged["manifest_run"]

    ref = pd.to_numeric(out["ref_mass_t"], errors="coerce")
    pred = pd.to_numeric(out["after_prediction_t"], errors="coerce")
    out["signed_error_pct_locked"] = (pred - ref) / ref * 100.0
    out["abs_error_pct_locked"] = out["signed_error_pct_locked"].abs()
    out["in_band_locked"] = out["signed_error_pct_locked"].between(
        MIN_SIGNED_ERROR, MAX_SIGNED_ERROR, inclusive="both"
    )
    out.loc[out["signed_error_pct_locked"].isna(), "in_band_locked"] = False
    out["modeled_locked"] = out["abs_error_pct_locked"].notna()
    out["population_locked"] = "other"
    out.loc[out["final_status"].isin(CALIBRATION_STATUSES), "population_locked"] = "calibration"
    out.loc[out["final_status"].isin(VALIDATION_STATUSES), "population_locked"] = "validation_only"
    out.loc[out["final_status"].isin(EXCLUDED_STATUSES), "population_locked"] = "excluded"
    return out


def population_mask(df: pd.DataFrame, population: str) -> pd.Series:
    if population == "calibration":
        return df["final_status"].isin(CALIBRATION_STATUSES)
    if population == "validation":
        return df["final_status"].isin(VALIDATION_STATUSES)
    if population == "excluded":
        return df["final_status"].isin(EXCLUDED_STATUSES)
    return pd.Series(True, index=df.index)


def metrics(df: pd.DataFrame) -> dict[str, Any]:
    comparable = df[df["modeled_locked"]].copy()

    def one(mask: pd.Series) -> dict[str, Any]:
        g = comparable[mask.reindex(comparable.index, fill_value=False)]
        return {
            "n": int(len(g)),
            "in_band": int(g["in_band_locked"].sum()),
            "mae": round(float(g["abs_error_pct_locked"].mean()), 6) if len(g) else None,
            "median_abs_error": round(float(g["abs_error_pct_locked"].median()), 6) if len(g) else None,
            "signed_bias": round(float(g["signed_error_pct_locked"].mean()), 6) if len(g) else None,
        }

    return {
        "overall": one(pd.Series(True, index=df.index)),
        "calibration": one(population_mask(df, "calibration")),
        "validation_only": one(population_mask(df, "validation")),
    }


def release_counts(df: pd.DataFrame) -> dict[str, int]:
    return {
        "total": int(len(df)),
        "unique_obs_ids": int(df["obs_id"].nunique()),
        "modeled": int(df["modeled_locked"].sum()),
        "calibration": int((df["modeled_locked"] & population_mask(df, "calibration")).sum()),
        "validation_only": int((df["modeled_locked"] & population_mask(df, "validation")).sum()),
        "excluded": int(population_mask(df, "excluded").sum()),
        "duplicates": int(df["obs_id"].duplicated().sum()),
        "missing_obs_ids": int(df["obs_id"].isna().sum() + df["obs_id"].eq("").sum()),
    }


def assert_authoritative_release(df: pd.DataFrame) -> None:
    counts = release_counts(df)
    expected_counts = {k: EXPECTED_RELEASE[k] for k in ["total", "modeled", "calibration", "validation_only", "excluded"]}
    for key, expected in expected_counts.items():
        if counts[key] != expected:
            raise AssertionError(f"release {key} count mismatch: got {counts[key]}, expected {expected}")
    if counts["unique_obs_ids"] != EXPECTED_RELEASE["total"] or counts["duplicates"] or counts["missing_obs_ids"]:
        raise AssertionError(f"observation ID integrity failed: {counts}")

    got = metrics(df)
    checks = {
        "overall_in_band": got["overall"]["in_band"],
        "calibration_in_band": got["calibration"]["in_band"],
        "validation_in_band": got["validation_only"]["in_band"],
    }
    expected_band = {
        "overall_in_band": EXPECTED_RELEASE["overall_in_band"],
        "calibration_in_band": EXPECTED_RELEASE["calibration_in_band"],
        "validation_in_band": EXPECTED_RELEASE["validation_in_band"],
    }
    for key, value in checks.items():
        if value != expected_band[key]:
            raise AssertionError(f"release {key} mismatch: got {value}, expected {expected_band[key]}")
    for metric_key, expected in [
        ("mae", EXPECTED_RELEASE["overall_mae"]),
        ("median_abs_error", EXPECTED_RELEASE["overall_median_abs_error"]),
        ("signed_bias", EXPECTED_RELEASE["overall_signed_bias"]),
    ]:
        value = got["overall"][metric_key]
        if abs(value - expected) > 0.000001:
            raise AssertionError(f"release overall {metric_key} mismatch: got {value}, expected {expected}")


def group_summary(df: pd.DataFrame, group_col: str) -> list[dict[str, Any]]:
    if group_col not in df.columns:
        return []
    comparable = df[df["modeled_locked"]].copy()
    rows = []
    for key, g in comparable.groupby(group_col, dropna=False):
        rows.append(
            {
                group_col: "" if pd.isna(key) else key,
                "n": int(len(g)),
                "in_band": int(g["in_band_locked"].sum()),
                "mae": round(float(g["abs_error_pct_locked"].mean()), 6),
                "median_abs_error": round(float(g["abs_error_pct_locked"].median()), 6),
                "signed_bias": round(float(g["signed_error_pct_locked"].mean()), 6),
            }
        )
    return rows


def row_transitions(baseline: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, Any]:
    cols = ["obs_id", "in_band_locked", "signed_error_pct_locked", "abs_error_pct_locked"]
    merged = baseline[cols].merge(candidate[cols], on="obs_id", how="outer", suffixes=("_baseline", "_candidate"))
    regress = merged[(merged["in_band_locked_baseline"] == True) & (merged["in_band_locked_candidate"] == False)]
    improve = merged[(merged["in_band_locked_baseline"] == False) & (merged["in_band_locked_candidate"] == True)]
    unchanged = merged[merged["in_band_locked_baseline"] == merged["in_band_locked_candidate"]]
    return {
        "regressions_newly_out_of_band": int(len(regress)),
        "improvements_newly_in_band": int(len(improve)),
        "unchanged_rows": int(len(unchanged)),
        "regression_obs_ids": sorted(regress["obs_id"].dropna().astype(str).tolist()),
        "improvement_obs_ids": sorted(improve["obs_id"].dropna().astype(str).tolist()),
    }


def severe_validation_errors(df: pd.DataFrame) -> int:
    val = df[population_mask(df, "validation") & df["modeled_locked"]]
    return int((val["abs_error_pct_locked"] > 50.0).sum())


def code_qa(commit: str, baseline_commit: str, reference: pd.DataFrame) -> dict[str, Any]:
    diff = run(["git", "diff", "--unified=0", f"{baseline_commit}..{commit}", "--", *PRODUCTION_DIRS], cwd=REPO, check=False).stdout
    numstat = run(["git", "diff", "--numstat", f"{baseline_commit}..{commit}"], cwd=REPO, check=False).stdout
    added = "\n".join(line[1:] for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++"))
    obs_ids = set(reference["obs_id"].dropna().astype(str))
    manifests = set(reference["manifest_run"].dropna().astype(str)) if "manifest_run" in reference.columns else set()
    forbidden_literals = sorted(x for x in (obs_ids | manifests) if x and re.search(rf"['\"]{re.escape(x)}['\"]", added))
    ref_masses = []
    for value in reference["ref_mass_t"].dropna().unique():
        text = f"{float(value):g}"
        if re.search(rf"(?<![\w.]){re.escape(text)}(?![\w.])", added):
            ref_masses.append(text)
    changed_files = [line[6:] for line in diff.splitlines() if line.startswith("+++ b/")]
    changed_rows = []
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            added_rows = None if parts[0] == "-" else int(parts[0])
            deleted_rows = None if parts[1] == "-" else int(parts[1])
            changed_rows.append({"file": parts[2], "added": added_rows, "deleted": deleted_rows})
    production_path_change = any(path.startswith(PRODUCTION_DIRS) for path in changed_files)
    return {
        "no_forbidden_conditionals": not forbidden_literals and not ref_masses,
        "forbidden_literals": forbidden_literals,
        "reference_mass_literals": sorted(set(ref_masses)),
        "changed_files": changed_files,
        "changed_rows": changed_rows,
        "production_path_change": production_path_change,
    }


def summarize_changed_outputs(baseline_root: Path, candidate_root: Path) -> dict[str, Any]:
    baseline_files = {p.relative_to(baseline_root): p for p in baseline_root.rglob("*") if p.is_file()}
    candidate_files = {p.relative_to(candidate_root): p for p in candidate_root.rglob("*") if p.is_file()}
    common = sorted(set(baseline_files) & set(candidate_files))
    changed = []
    identical = 0
    for rel in common:
        if sha256_file(baseline_files[rel]) == sha256_file(candidate_files[rel]):
            identical += 1
        else:
            changed.append(str(rel))
    return {
        "baseline_file_count": len(baseline_files),
        "candidate_file_count": len(candidate_files),
        "common_file_count": len(common),
        "byte_identical_common_files": identical,
        "changed_common_files": changed,
        "candidate_only_files": sorted(str(p) for p in (set(candidate_files) - set(baseline_files))),
        "baseline_only_files": sorted(str(p) for p in (set(baseline_files) - set(candidate_files))),
    }


def manifest_level_report(manifests: dict[str, Any], candidate_root: Path, baseline_root: Path | None = None) -> dict[str, Any]:
    records = manifests.get("records", [])
    cases = [r.get("case") for r in records]
    winner_counts = {}
    summary_hashes = {}
    for case in cases:
        if not case:
            continue
        summary = candidate_root / case / "summary_assemblies_ranked_mass.csv"
        if summary.exists():
            df = pd.read_csv(summary, low_memory=False)
            winner_counts[case] = int(len(df))
            summary_hashes[case] = sha256_file(summary)
        else:
            winner_counts[case] = 0
            summary_hashes[case] = None

    hawkins = next((r for r in records if r.get("case") == "hawkins"), None)
    case_byte_identity = {}
    if baseline_root is not None and baseline_root.exists():
        for case in cases:
            base_summary = baseline_root / case / "summary_assemblies_ranked_mass.csv"
            cand_summary = candidate_root / case / "summary_assemblies_ranked_mass.csv"
            if base_summary.exists() and cand_summary.exists():
                case_byte_identity[case] = sha256_file(base_summary) == sha256_file(cand_summary)
            else:
                case_byte_identity[case] = None

    return {
        "winner_counts": winner_counts,
        "summary_hashes": summary_hashes,
        "hawkins_status": hawkins,
        "case_summary_byte_identical_to_baseline": case_byte_identity,
    }


def install_dependencies(worktree: Path) -> dict[str, Any]:
    # Offline check: the committed environment already contains runtime deps.
    # Avoid build isolation/dependency resolution so pip never attempts network
    # access while still validating that the local package installs/editable-loads.
    cmd = [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(worktree)]
    install_base = worktree / ".audit_userbase"
    env = {**os.environ, "PIP_NO_INDEX": "1", "PYTHONUSERBASE": str(install_base)}
    result = run(cmd, cwd=worktree, check=False, env=env)
    return {"command": " ".join(cmd), "exit_status": result.returncode, "stderr_tail": result.stderr[-4000:]}


def run_tests(worktree: Path) -> dict[str, Any]:
    result = run([sys.executable, "-m", "pytest"], cwd=worktree, check=False, env={**os.environ, "PYTHONPATH": str(worktree)})
    return {"exit_status": result.returncode, "stdout_tail": result.stdout[-8000:], "stderr_tail": result.stderr[-4000:]}


def run_manifests(worktree: Path, out_root: Path) -> dict[str, Any]:
    result = run(
        [sys.executable, "scripts/run_final_manifests.py", "--out-root", str(out_root.relative_to(worktree)), "--clean"],
        cwd=worktree,
        check=False,
        env={**os.environ, "PYTHONPATH": str(worktree)},
    )
    manifest_path = out_root / "run_manifest.json"
    records = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    return {
        "exit_status": result.returncode,
        "manifest_path": str(manifest_path),
        "records": records,
        "all_eight_succeeded": len(records) == 8 and all(r.get("exit_status") == 0 and r.get("summary_exists") for r in records),
        "stdout_tail": result.stdout[-8000:],
        "stderr_tail": result.stderr[-4000:],
    }


def classify_candidate(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame | None,
    qa: dict[str, Any],
    tests_ok: bool,
    manifests_ok: bool,
) -> str:
    if not qa["no_forbidden_conditionals"] or not qa["production_path_change"]:
        return "REJECT"
    if not tests_ok or not manifests_ok:
        return "REJECT"
    if candidate is None:
        return "INCONCLUSIVE"
    bm = metrics(baseline)["validation_only"]
    cm = metrics(candidate)["validation_only"]
    if cm["n"] == 0:
        return "INCONCLUSIVE"
    if cm["in_band"] < bm["in_band"]:
        return "REJECT"
    if cm["in_band"] > bm["in_band"]:
        return "ACCEPT"
    return "ACCEPT" if cm["mae"] <= bm["mae"] else "REJECT"


def materialize_worktree(commit: str, root: Path) -> Path:
    path = root / f"candidate_{commit[:12]}"
    run(["git", "worktree", "add", "--detach", str(path), commit], cwd=REPO)
    return path


def remove_worktree(path: Path) -> None:
    run(["git", "worktree", "remove", "--force", str(path)], cwd=REPO, check=False)


def locate_observation_table(worktree: Path, explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_absolute() else worktree / path
    generated = worktree / "outputs" / "candidate_observations" / "final_corrected_observation_table.csv"
    if generated.exists():
        return generated
    return None


def evaluate_commit(commit: str, args: argparse.Namespace, baseline: pd.DataFrame) -> dict[str, Any]:
    out_dir = (REPO / args.out_dir / commit[:12]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    qa = code_qa(commit, args.baseline_commit, baseline)
    with tempfile.TemporaryDirectory(prefix="edca_candidate_eval_") as tmp:
        wt = materialize_worktree(commit, Path(tmp))
        try:
            install = install_dependencies(wt)
            tests = run_tests(wt)
            manifest_root = wt / "outputs" / "candidate_eval" / "final_runs"
            manifests = run_manifests(wt, manifest_root)
            table_path = locate_observation_table(wt, args.candidate_observation_table)
            if table_path is None:
                candidate = None
                hashes = {"locked_reference": sha256_file(LOCKED_REFERENCE)}
                observation_evaluation = {
                    "status": "unevaluable",
                    "modeled_rows_evaluable": 0,
                    "modeled_rows_unevaluable": int(baseline["modeled_locked"].sum()),
                    "excluded_rows": int(population_mask(baseline, "excluded").sum()),
                    "reason": (
                        "No regenerated candidate observation table was supplied or produced. "
                        "The locked V1 row table is authoritative for baseline only; exact "
                        "observation-to-output lineage from fresh candidate manifests is absent."
                    ),
                }
            else:
                candidate = read_table(table_path, status_matrix_path=None)
                hashes = {"candidate_observation_table": sha256_file(table_path), "locked_reference": sha256_file(LOCKED_REFERENCE)}
                observation_evaluation = {"status": "evaluated", "modeled_rows_evaluable": int(candidate["modeled_locked"].sum())}
            level1 = manifest_level_report(
                manifests,
                manifest_root,
                Path(args.baseline_manifest_dir) if args.baseline_manifest_dir else None,
            )
        finally:
            remove_worktree(wt)

    report = {
        "commit": commit,
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "qa": qa,
        "dependency_install": install,
        "tests": tests,
        "manifests": manifests,
        "level1_production_pipeline": level1,
        "hashes": hashes,
        "observation_evaluation": observation_evaluation,
        "metrics": metrics(candidate) if candidate is not None else None,
        "counts": release_counts(candidate) if candidate is not None else None,
        "transitions_vs_baseline": row_transitions(baseline, candidate) if candidate is not None else None,
        "severe_validation_errors": severe_validation_errors(candidate) if candidate is not None else None,
        "component_summary": group_summary(candidate, "component") if candidate is not None else [],
        "family_summary": group_summary(candidate, "system_family") if candidate is not None else [],
    }
    report["classification"] = classify_candidate(baseline, candidate, qa, tests["exit_status"] == 0, manifests["all_eight_succeeded"])
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")

    public = {
        "commit": commit,
        "classification": report["classification"],
        "validation_only": report["metrics"]["validation_only"] if report["metrics"] else None,
        "overall": report["metrics"]["overall"] if report["metrics"] else None,
        "observation_evaluation": observation_evaluation,
        "transitions_vs_baseline_counts": (
            {k: v for k, v in report["transitions_vs_baseline"].items() if not k.endswith("_obs_ids")}
            if report["transitions_vs_baseline"] else None
        ),
        "tests_exit_status": tests["exit_status"],
        "all_eight_manifests_succeeded": manifests["all_eight_succeeded"],
        "level1_production_pipeline": level1,
        "qa": {k: qa[k] for k in ["no_forbidden_conditionals", "production_path_change"]},
    }
    (out_dir / "aggregate_validation_only_report.json").write_text(json.dumps(public, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", default=[], help="Candidate commit/ref. Repeatable.")
    parser.add_argument("--baseline-commit", default="87ba17d21e934e3e676e3d19ec3c6adc5d64e076")
    parser.add_argument("--locked-reference", default=str(LOCKED_REFERENCE))
    parser.add_argument("--candidate-observation-table", help="Path inside each candidate worktree, if different.")
    parser.add_argument("--baseline-manifest-dir", help="Clean baseline manifest output directory for byte-identity comparison.")
    parser.add_argument("--out-dir", default="outputs/locked_candidate_evaluation")
    args = parser.parse_args()

    reference_path = Path(args.locked_reference)
    if not reference_path.is_absolute():
        reference_path = REPO / reference_path
    baseline = read_table(reference_path)
    assert_authoritative_release(baseline)
    out_root = REPO / args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    baseline_report = {
        "commit": args.baseline_commit,
        "locked_reference": str(reference_path),
        "hash": sha256_file(reference_path),
        "counts": release_counts(baseline),
        "metrics": metrics(baseline),
        "component_summary": group_summary(baseline, "component"),
        "family_summary": group_summary(baseline, "system_family"),
    }
    (out_root / "baseline_clean_checkout_metrics.json").write_text(json.dumps(baseline_report, indent=2) + "\n")
    print(json.dumps({"baseline": baseline_report["metrics"]}, indent=2))

    reports = [evaluate_commit(c, args, baseline) for c in args.candidate]
    table = [
        {
            "commit": r["commit"],
            "classification": r["classification"],
            "validation_in_band": r["metrics"]["validation_only"]["in_band"] if r["metrics"] else None,
            "validation_n": r["metrics"]["validation_only"]["n"] if r["metrics"] else None,
            "validation_mae": r["metrics"]["validation_only"]["mae"] if r["metrics"] else None,
            "severe_validation_errors": r["severe_validation_errors"],
            "observation_status": r["observation_evaluation"]["status"],
        }
        for r in reports
    ]
    (out_root / "candidate_classification_table.json").write_text(json.dumps(table, indent=2) + "\n")
    if table:
        print(json.dumps({"candidates": table}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
