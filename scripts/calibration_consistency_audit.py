#!/usr/bin/env python3
"""Audit calibration prediction packages for consistency and stale outputs."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


PRIMARY_MIN_ERROR_PCT = -20.0
PRIMARY_MAX_ERROR_PCT = 10.0

REQUIRED_PREDICTION_COLUMNS = {
    "obs_id",
    "case_study",
    "design_option",
    "component",
    "edca_field",
    "material_class",
    "split_role",
    "ref_mass_t",
    "manifest_run",
    "normalization_num_floors",
    "mass_column_used",
    "calibrated_prediction_t",
    "signed_error_pct",
    "abs_error_pct",
    "prediction_status",
    "notes",
}

MATERIAL_COLUMN_TOKENS = {
    "concrete": "concrete",
    "rebar": "rebar",
    "steel": "steel",
    "steel_pt": None,
    "timber": "timber",
    "screed": "screed",
    "mixed": None,
}

MATERIAL_MASS_COLUMNS = [
    "concrete_mass_kg",
    "rebar_mass_kg",
    "screed_mass_kg",
    "steel_mass_kg",
    "timber_mass_kg",
]

COMPONENT_PREFIXES = ["floor", "primary_beam", "secondary_beam", "column", "lateral"]

FINAL_REPAIR_REQUIRED_COLUMNS = {
    "obs_id",
    "case_study",
    "design_option",
    "component",
    "edca_field",
    "material_class",
    "ref_mass_t",
    "before_signed_error_pct",
    "after_prediction_t",
    "after_signed_error_pct",
    "after_abs_error_pct",
    "corrected_status_category",
    "match_status",
    "calibration_status",
    "manifest_run",
}

REPAIRED_COLUMN_REBAR_OBS = {"W04", "W10", "W15", "W32", "W38", "W43", "W58", "W63"}
STEEL_COLUMN_MAPPING_OBS = {"W20", "W23", "W48", "W51", "W68", "W71"}
CLT_PRIMARY_BEAM_OBS = {"W21", "W25"}
REFERENCE_AGGREGATION_OBS = {"MK05", "KU01"}


@dataclass(frozen=True)
class AuditIssue:
    check_id: str
    severity: str
    obs_id: str
    manifest_run: str
    detail: str
    value: object = ""
    expected: object = ""


def _issue(
    issues: list[AuditIssue],
    check_id: str,
    severity: str,
    detail: str,
    *,
    obs_id: object = "",
    manifest_run: object = "",
    value: object = "",
    expected: object = "",
) -> None:
    issues.append(
        AuditIssue(
            check_id=check_id,
            severity=severity,
            obs_id="" if pd.isna(obs_id) else str(obs_id),
            manifest_run="" if pd.isna(manifest_run) else str(manifest_run),
            detail=detail,
            value=value,
            expected=expected,
        )
    )


def _safe_float(value: object) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _norm_text(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def _parse_span_pair(span_pair: object) -> tuple[float, float] | None:
    if pd.isna(span_pair):
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", str(span_pair))
    if len(nums) < 2:
        return None
    return float(nums[0]), float(nums[1])


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def _file_metadata(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "mtime_epoch": stat.st_mtime,
        "mtime_iso_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)),
        "size_bytes": stat.st_size,
    }


def _prediction_mtime_ok(predictions_path: Path, manifest_dir: Path) -> tuple[bool, str]:
    if not predictions_path.exists():
        return False, "prediction file missing"
    if not manifest_dir.exists():
        return False, "manifest directory missing"

    newest_manifest = 0.0
    manifest_files = list(manifest_dir.glob("edca_run_*/summary_assemblies_ranked_mass.csv"))
    if not manifest_files:
        return False, "manifest has no assembly mass summaries"
    for path in manifest_files:
        newest_manifest = max(newest_manifest, path.stat().st_mtime)
    pred_mtime = predictions_path.stat().st_mtime
    if pred_mtime + 1e-6 < newest_manifest:
        return False, f"prediction mtime {pred_mtime:.0f} older than newest manifest summary {newest_manifest:.0f}"
    return True, "fresh"


def _manifest_summary_files(manifest_dir: Path) -> list[Path]:
    if not manifest_dir.exists():
        return []
    files = list(manifest_dir.glob("edca_run_*/summary_assemblies_ranked_mass.csv"))
    files.extend(manifest_dir.glob("*/summary_assemblies_ranked_mass.csv"))
    return sorted(set(files))


def _manifest_mtime_ok(predictions_path: Path, manifest_dir: Path) -> tuple[bool, str]:
    if not predictions_path.exists():
        return False, "prediction table missing"
    if not manifest_dir.exists():
        return False, f"manifest directory missing: {manifest_dir}"
    manifest_files = _manifest_summary_files(manifest_dir)
    if not manifest_files:
        return False, f"manifest has no assembly mass summaries: {manifest_dir}"
    oldest_manifest = min(path.stat().st_mtime for path in manifest_files)
    prediction_mtime = predictions_path.stat().st_mtime
    if prediction_mtime < oldest_manifest - 1e-6:
        return False, "prediction table is older than fresh manifest summaries"
    return True, "fresh"


def _beam_reference_weight_kg_m(row: pd.Series) -> tuple[float | None, str]:
    """Return reference-implied kg/m when total beam length is explicit.

    Supported row fields:
      - total_beam_length_m / reference_total_beam_length_m / modeled_total_beam_length_m
      - or beam_span_m * beam_member_count * normalization_num_floors

    `ref_mass_t` is always tonnes and is converted to kg here.
    """

    total_length = None
    basis = ""
    for col in ("reference_total_beam_length_m", "modeled_total_beam_length_m", "total_beam_length_m"):
        if col in row.index:
            value = _safe_float(row[col])
            if value and value > 0:
                total_length = value
                basis = col
                break

    if total_length is None:
        span = _safe_float(row.get("beam_span_m"))
        members = _safe_float(row.get("beam_member_count"))
        floors = _safe_float(row.get("normalization_num_floors")) or _safe_float(row.get("num_floors"))
        if span and members and floors and span > 0 and members > 0 and floors > 0:
            total_length = span * members * floors
            basis = "beam_span_m * beam_member_count * normalization_num_floors"

    ref_mass_t = _safe_float(row.get("ref_mass_t"))
    if total_length is None:
        return None, "missing total beam length basis"
    if ref_mass_t is None or ref_mass_t <= 0:
        return None, "missing positive ref_mass_t"
    return (ref_mass_t * 1000.0) / total_length, basis


def audit_predictions(predictions: pd.DataFrame, predictions_path: Path, manifest_dir: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []

    missing_cols = sorted(REQUIRED_PREDICTION_COLUMNS - set(predictions.columns))
    for col in missing_cols:
        _issue(issues, "missing_prediction_field", "error", f"Missing required prediction column: {col}", expected=col)
    if missing_cols:
        return issues

    fresh, fresh_detail = _prediction_mtime_ok(predictions_path, manifest_dir)
    if not fresh:
        _issue(issues, "stale_outputs", "error", fresh_detail, expected="predictions generated after manifest summaries")

    for idx, row in predictions.iterrows():
        obs_id = row["obs_id"]
        run = row["manifest_run"]
        status = str(row["prediction_status"])
        signed = _safe_float(row["signed_error_pct"])
        abs_error = _safe_float(row["abs_error_pct"])
        pred = _safe_float(row["calibrated_prediction_t"])
        ref = _safe_float(row["ref_mass_t"])
        floors = _safe_float(row["normalization_num_floors"])

        if ref is None or ref <= 0:
            _issue(issues, "unit_or_normalization", "error", "Reference mass is missing or non-positive", obs_id=obs_id, manifest_run=run, value=row["ref_mass_t"])
        if floors is None or floors <= 0 or floors > 200:
            _issue(issues, "unit_or_normalization", "error", "Invalid normalization_num_floors", obs_id=obs_id, manifest_run=run, value=row["normalization_num_floors"], expected="0 < floors <= 200")

        if status == "ok":
            if pred is None:
                _issue(issues, "missing_prediction_value", "error", "OK row has missing calibrated_prediction_t", obs_id=obs_id, manifest_run=run)
            elif pred < 0:
                _issue(issues, "unit_or_normalization", "error", "Prediction mass is negative", obs_id=obs_id, manifest_run=run, value=pred)
            if signed is None or abs_error is None:
                _issue(issues, "missing_prediction_value", "error", "OK row has missing error fields", obs_id=obs_id, manifest_run=run)
            elif not math.isclose(abs(signed), abs_error, rel_tol=1e-6, abs_tol=1e-6):
                _issue(issues, "unit_or_normalization", "error", "abs_error_pct does not match abs(signed_error_pct)", obs_id=obs_id, manifest_run=run, value=abs_error, expected=abs(signed))
            elif signed < PRIMARY_MIN_ERROR_PCT or signed > PRIMARY_MAX_ERROR_PCT:
                _issue(issues, "outside_primary_error_band", "warning", "Prediction is outside -20% to +10%", obs_id=obs_id, manifest_run=run, value=signed, expected=f"{PRIMARY_MIN_ERROR_PCT} <= error <= {PRIMARY_MAX_ERROR_PCT}")

        field = str(row["edca_field"]).lower()
        mass_col = "" if pd.isna(row["mass_column_used"]) else str(row["mass_column_used"]).lower()
        mat = str(row["material_class"]).lower()
        token = MATERIAL_COLUMN_TOKENS.get(mat)
        if status == "ok" and token and token not in mass_col:
            _issue(issues, "material_category_mismatch", "error", "Mass column does not match material_class", obs_id=obs_id, manifest_run=run, value=mass_col, expected=token)
        if status == "ok" and "rebar" in field and "rebar" not in mass_col:
            _issue(issues, "material_category_mismatch", "error", "Rebar field is not mapped to rebar mass", obs_id=obs_id, manifest_run=run, value=mass_col, expected="rebar")

        assembly = str(row.get("selected_assembly_after", ""))
        if status == "ok" and row["component"] == "column" and "concrete" in field and pred and pred > 0:
            if "Steel Columns" in assembly or "Timber Columns" in assembly:
                _issue(issues, "material_category_mismatch", "error", "Concrete column mass assigned to non-concrete column assembly", obs_id=obs_id, manifest_run=run, value=assembly, expected="RC/concrete columns")

        notes = str(row["notes"]).lower()
        if signed is not None:
            favourable_note = any(key in notes for key in ["within", "near-perfect", "good agreement", "acceptable"])
            significant_note = any(key in notes for key in ["significant", "mismatch", "scope issue"])
            if favourable_note and (signed < PRIMARY_MIN_ERROR_PCT or signed > PRIMARY_MAX_ERROR_PCT):
                _issue(issues, "evidence_note_inconsistent", "warning", "Evidence note implies acceptable agreement but row is outside primary band", obs_id=obs_id, manifest_run=run, value=signed, expected="-20% to +10%")
            if significant_note and abs(signed) <= 5.0:
                _issue(issues, "evidence_note_inconsistent", "info", "Evidence note implies significant mismatch but numerical error is small", obs_id=obs_id, manifest_run=run, value=signed, expected="abs(error) > 5%")

        if status == "ok" and row["component"] in {"primary_beam", "secondary_beam"}:
            kg_m, basis = _beam_reference_weight_kg_m(row)
            if kg_m is None:
                if any(col in predictions.columns for col in ["beam_span_m", "beam_member_count", "total_beam_length_m", "reference_total_beam_length_m"]):
                    _issue(issues, "missing_beam_length_basis", "warning", "Cannot compute reference-implied beam kg/m", obs_id=obs_id, manifest_run=run, expected="explicit total length or span*count*floors")
            elif kg_m <= 0 or kg_m > 1000.0:
                _issue(issues, "impossible_implied_kg_per_m", "warning", "Reference beam mass implies implausible kg/m using explicit length basis", obs_id=obs_id, manifest_run=run, value=round(kg_m, 3), expected=f"basis={basis}; 0 < kg/m <= 1000")

    return issues


def audit_final_repair_table(predictions: pd.DataFrame, predictions_path: Path, manifest_dir: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []

    missing_cols = sorted(FINAL_REPAIR_REQUIRED_COLUMNS - set(predictions.columns))
    for col in missing_cols:
        _issue(issues, "missing_prediction_field", "error", f"Missing required final repair column: {col}", expected=col)
    if missing_cols:
        return issues

    fresh, fresh_detail = _manifest_mtime_ok(predictions_path, manifest_dir)
    if not fresh:
        _issue(issues, "stale_outputs", "error", fresh_detail, expected="final table and manifest summaries from same fresh run")

    status_total = int(predictions["corrected_status_category"].value_counts(dropna=False).sum())
    if status_total != len(predictions):
        _issue(
            issues,
            "dataset_status_count_mismatch",
            "error",
            "corrected_status_category counts do not sum to the final observation table row count",
            value=status_total,
            expected=len(predictions),
        )

    zeitz_manifest = manifest_dir / "zeitz" / "summary_assemblies_ranked_mass.csv"
    if zeitz_manifest.exists() and not predictions["case_study"].map(_norm_text).eq("Zeitz").any():
        _issue(
            issues,
            "zeitz_observation_missing",
            "error",
            "Zeitz has a successful final manifest but no final observation rows",
            manifest_run="zeitz",
            expected="Zeitz rows present in final observation table",
        )

    for _, row in predictions.iterrows():
        obs_id = row["obs_id"]
        run = row["manifest_run"]
        status = str(row["corrected_status_category"])
        match_status = str(row["match_status"])
        signed = _safe_float(row["after_signed_error_pct"])
        abs_error = _safe_float(row["after_abs_error_pct"])
        pred = _safe_float(row["after_prediction_t"])
        ref = _safe_float(row["ref_mass_t"])

        if ref is None or ref <= 0:
            _issue(issues, "unit_or_normalization", "error", "Reference mass is missing or non-positive", obs_id=obs_id, manifest_run=run, value=row["ref_mass_t"])

        comparable = not (
            status in {"reference_aggregation_mismatch", "model_output_missing"}
            or match_status in {"excluded_reference_aggregation_mismatch", "model_output_missing"}
        )
        if comparable:
            if pred is None:
                _issue(issues, "missing_prediction_value", "error", "Comparable row has missing after_prediction_t", obs_id=obs_id, manifest_run=run)
            if signed is None or abs_error is None:
                _issue(issues, "missing_prediction_value", "error", "Comparable row has missing after error fields", obs_id=obs_id, manifest_run=run)
            elif not math.isclose(abs(signed), abs_error, rel_tol=1e-6, abs_tol=1e-6):
                _issue(issues, "unit_or_normalization", "error", "after_abs_error_pct does not match abs(after_signed_error_pct)", obs_id=obs_id, manifest_run=run, value=abs_error, expected=abs(signed))
            elif signed < PRIMARY_MIN_ERROR_PCT or signed > PRIMARY_MAX_ERROR_PCT:
                _issue(issues, "outside_primary_error_band", "warning", "Prediction is outside -20% to +10%", obs_id=obs_id, manifest_run=run, value=signed, expected=f"{PRIMARY_MIN_ERROR_PCT} <= error <= {PRIMARY_MAX_ERROR_PCT}")

        if row["component"] == "column" and str(row["material_class"]).lower() == "steel":
            if str(row["edca_field"]) != "column_steel_mass":
                _issue(issues, "material_category_mismatch", "error", "Steel column row is not mapped to column_steel_mass", obs_id=obs_id, manifest_run=run, value=row["edca_field"], expected="column_steel_mass")
        if row["component"] == "column" and str(row["material_class"]).lower() == "concrete":
            if "Steel" in str(row["design_option"]) or "CLT" in str(row["design_option"]):
                _issue(issues, "material_category_mismatch", "error", "Concrete column mass assigned to steel/timber design option", obs_id=obs_id, manifest_run=run, value=row["design_option"], expected="steel/timber options should use steel/timber column material")

        if row["component"] in {"primary_beam", "secondary_beam"}:
            kg_m, basis = _beam_reference_weight_kg_m(row)
            if kg_m is None:
                if any(col in predictions.columns for col in ["beam_span_m", "beam_member_count", "total_beam_length_m", "reference_total_beam_length_m"]):
                    _issue(issues, "missing_beam_length_basis", "warning", "Cannot compute reference-implied beam kg/m", obs_id=obs_id, manifest_run=run, expected="explicit total length or span*count*floors")
            elif kg_m <= 0 or kg_m > 1000.0:
                _issue(issues, "impossible_implied_kg_per_m", "warning", "Reference beam mass implies implausible kg/m using explicit length basis", obs_id=obs_id, manifest_run=run, value=round(kg_m, 3), expected=f"basis={basis}; 0 < kg/m <= 1000")

    # Explicit final-package checks requested by Claude/user.
    rebar_rows = predictions[predictions["obs_id"].isin(REPAIRED_COLUMN_REBAR_OBS)]
    missing_rebar = sorted(REPAIRED_COLUMN_REBAR_OBS - set(rebar_rows["obs_id"]))
    for obs_id in missing_rebar:
        _issue(issues, "repaired_column_rebar_prediction", "error", "Expected repaired column-rebar observation missing", obs_id=obs_id)
    for _, row in rebar_rows.iterrows():
        signed = _safe_float(row["after_signed_error_pct"])
        if str(row["edca_field"]) != "column_rebar_mass" or _safe_float(row["after_prediction_t"]) is None:
            _issue(issues, "repaired_column_rebar_prediction", "error", "Column rebar row does not use repaired prediction fields", obs_id=row["obs_id"], manifest_run=row["manifest_run"])
        if signed is None or signed <= -20.0 or signed > 10.01:
            _issue(issues, "repaired_column_rebar_prediction", "warning", "Column rebar repaired prediction is outside expected repaired tolerance", obs_id=row["obs_id"], manifest_run=row["manifest_run"], value=signed, expected="-20% < error <= 10.01%")

    steel_rows = predictions[predictions["obs_id"].isin(STEEL_COLUMN_MAPPING_OBS)]
    missing_steel = sorted(STEEL_COLUMN_MAPPING_OBS - set(steel_rows["obs_id"]))
    for obs_id in missing_steel:
        _issue(issues, "steel_column_mapping", "error", "Expected steel-column observation missing", obs_id=obs_id)
    for _, row in steel_rows.iterrows():
        if str(row["material_class"]) != "steel" or str(row["edca_field"]) != "column_steel_mass":
            _issue(issues, "steel_column_mapping", "error", "Steel-column row does not use column_steel_mass", obs_id=row["obs_id"], manifest_run=row["manifest_run"], value=f"{row['material_class']}/{row['edca_field']}", expected="steel/column_steel_mass")
        if _safe_float(row["before_signed_error_pct"]) != -100.0 or _safe_float(row["after_prediction_t"]) is None:
            _issue(issues, "steel_column_mapping", "error", "Steel-column mapping correction evidence missing", obs_id=row["obs_id"], manifest_run=row["manifest_run"], value=row["before_signed_error_pct"], expected="before=-100 and non-null after prediction")

    clt_rows = predictions[predictions["obs_id"].isin(CLT_PRIMARY_BEAM_OBS)]
    for _, row in clt_rows.iterrows():
        if "rematched_after_selfweight_fix" not in str(row["match_status"]) or _safe_float(row["after_prediction_t"]) is None:
            _issue(issues, "clt_primary_beam_selfweight_repair", "error", "CLT primary beam row does not show self-weight repair rematch", obs_id=row["obs_id"], manifest_run=row["manifest_run"], value=row["match_status"], expected="ok(rematched_after_selfweight_fix)")

    pt_rows = predictions[predictions["component"].eq("pt_tendon")]
    for _, row in pt_rows.iterrows():
        if _safe_float(row["after_prediction_t"]) is None:
            _issue(issues, "pt_tendon_prediction_missing", "error", "PT tendon observation has null final prediction", obs_id=row["obs_id"], manifest_run=row["manifest_run"], expected="non-null if output implemented")

    for obs_id in REFERENCE_AGGREGATION_OBS:
        rows = predictions[predictions["obs_id"].eq(obs_id)]
        if rows.empty:
            _issue(issues, "reference_aggregation_status", "error", "Expected aggregation-mismatch observation missing", obs_id=obs_id)
            continue
        row = rows.iloc[0]
        if row["corrected_status_category"] != "reference_aggregation_mismatch" or row["match_status"] != "excluded_reference_aggregation_mismatch":
            _issue(issues, "reference_aggregation_status", "error", "Observation does not carry final evidence-based aggregation status", obs_id=obs_id, manifest_run=row["manifest_run"], value=f"{row['corrected_status_category']}/{row['match_status']}", expected="reference_aggregation_mismatch/excluded_reference_aggregation_mismatch")

    return issues


def audit_manifest_reconciliation(manifest_dir: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for summary_path in _manifest_summary_files(manifest_dir):
        run = summary_path.parent.name.replace("edca_run_", "")
        df = pd.read_csv(summary_path, low_memory=False)
        for idx, row in df.iterrows():
            row_id = str(row.get("structural_class", idx))
            for material_col in MATERIAL_MASS_COLUMNS:
                if material_col not in row.index:
                    continue
                material = material_col.removesuffix("_mass_kg")
                parts = []
                for prefix in COMPONENT_PREFIXES:
                    col = f"{prefix}_{material}_mass_kg"
                    if col in row.index:
                        parts.append(_safe_float(row[col]) or 0.0)
                if not parts:
                    continue
                expected = sum(parts)
                actual = _safe_float(row[material_col]) or 0.0
                if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-3):
                    _issue(
                        issues,
                        "component_total_reconciliation",
                        "error",
                        f"{material_col} does not reconcile with component sub-total for {row_id}",
                        manifest_run=run,
                        value=actual,
                        expected=expected,
                    )
            total_cols = [col for col in MATERIAL_MASS_COLUMNS if col in row.index]
            if "total_material_mass_kg" in row.index and total_cols:
                actual_total = _safe_float(row["total_material_mass_kg"]) or 0.0
                expected_total = sum((_safe_float(row[col]) or 0.0) for col in total_cols)
                if not math.isclose(actual_total, expected_total, rel_tol=1e-6, abs_tol=1e-3):
                    _issue(
                        issues,
                        "component_total_reconciliation",
                        "error",
                        f"total_material_mass_kg does not reconcile with material sub-total for {row_id}",
                        manifest_run=run,
                        value=actual_total,
                        expected=expected_total,
                    )
    return issues


def write_audit(issues: Iterable[AuditIssue], output_path: Path) -> pd.DataFrame:
    rows = [issue.__dict__ for issue in issues]
    df = pd.DataFrame(rows, columns=["check_id", "severity", "obs_id", "manifest_run", "detail", "value", "expected"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def write_metadata(
    metadata_path: Path,
    *,
    predictions_path: Path,
    manifest_dir: Path,
    output_path: Path,
    predictions: pd.DataFrame,
    mode: str,
) -> dict[str, object]:
    manifest_files = _manifest_summary_files(manifest_dir)
    metadata = {
        "git_commit": _git_commit(),
        "audit_mode": mode,
        "predictions": _file_metadata(predictions_path),
        "manifest_dir": str(manifest_dir),
        "manifest_summary_count": len(manifest_files),
        "manifest_summaries": [_file_metadata(path) for path in manifest_files],
        "audit_output": str(output_path),
        "row_count": int(len(predictions)),
        "generated_at_epoch": time.time(),
        "generated_at_iso_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if "corrected_status_category" in predictions.columns:
        metadata["dataset_status_counts"] = {
            str(k): int(v)
            for k, v in predictions["corrected_status_category"].value_counts(dropna=False).to_dict().items()
        }
        metadata["dataset_status_total"] = int(sum(metadata["dataset_status_counts"].values()))
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="outputs/calibration_prep/calibrated_predictions.csv")
    parser.add_argument("--manifest-dir", default="outputs/calibration_prep/calibration_cycle/final_manifest_v2")
    parser.add_argument("--out", default="outputs/calibration_prep/calibration_consistency_audit.csv")
    parser.add_argument("--metadata-out", default=None)
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    manifest_dir = Path(args.manifest_dir)
    output_path = Path(args.out)
    metadata_path = Path(args.metadata_out) if args.metadata_out else output_path.with_suffix(".metadata.json")

    predictions = pd.read_csv(predictions_path, low_memory=False)
    if FINAL_REPAIR_REQUIRED_COLUMNS.issubset(predictions.columns):
        mode = "final_repair_table"
        issues = audit_final_repair_table(predictions, predictions_path, manifest_dir)
    else:
        mode = "calibrated_predictions"
        issues = audit_predictions(predictions, predictions_path, manifest_dir)
    issues.extend(audit_manifest_reconciliation(manifest_dir))
    df = write_audit(issues, output_path)
    metadata = write_metadata(
        metadata_path,
        predictions_path=predictions_path,
        manifest_dir=manifest_dir,
        output_path=output_path,
        predictions=predictions,
        mode=mode,
    )

    print(f"Wrote {len(df)} audit issues -> {output_path}")
    print(f"Wrote audit metadata -> {metadata_path}")
    print(f"git_commit={metadata.get('git_commit', '')}")
    print(f"predictions={predictions_path}")
    print(f"manifest_dir={manifest_dir}")
    if not df.empty:
        print(df.groupby(["severity", "check_id"]).size().to_string())
    return 1 if (not df.empty and (df["severity"] == "error").any()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
