"""Apply auditable validation-boundary exclusions without changing model data."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

EXCLUDED_STATUS = "excluded_boundary_mismatch"
REQUIRED = {"case_id", "component", "boundary_classification", "calibration_eligible", "pass_fail_eligible"}


def read_exclusion_mapping(path: str | Path) -> pd.DataFrame:
    mapping = pd.read_csv(path)
    missing = REQUIRED - set(mapping.columns)
    if missing:
        raise ValueError(f"exclusion mapping missing required columns: {sorted(missing)}")
    return mapping.copy()


def apply_exclusions(observations: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Return a visible, annotated dataset; modeled/reference quantities are untouched."""
    result = observations.copy()
    result["boundary_classification"] = result.get("boundary_classification", pd.Series(index=result.index, dtype="object"))
    result["calibration_eligible"] = result.get("calibration_eligible", True)
    result["pass_fail_eligible"] = result.get("pass_fail_eligible", True)
    result["validation_exclusion_reason"] = result.get("validation_exclusion_reason", pd.Series(index=result.index, dtype="object"))
    result["mapping_version"] = result.get("mapping_version", pd.Series(index=result.index, dtype="object"))
    for _, rule in mapping.iterrows():
        mask = result["case_id"].eq(rule["case_id"]) & result["component"].eq(rule["component"])
        if not mask.any():
            continue
        result.loc[mask, "boundary_classification"] = rule["boundary_classification"]
        result.loc[mask, "calibration_eligible"] = False
        result.loc[mask, "pass_fail_eligible"] = False
        result.loc[mask, "validation_exclusion_reason"] = rule.get("exclusion_reason", "boundary mismatch")
        result.loc[mask, "mapping_version"] = rule.get("mapping_version", "")
        result.loc[mask, "acceptance_status"] = EXCLUDED_STATUS
    return result


def metric_eligible(observations: pd.DataFrame) -> pd.Series:
    """Eligibility gate for aggregate metrics, pass/fail counts, and factor fitting."""
    if "included_in_metrics" in observations:
        return observations["included_in_metrics"].astype(bool)
    calibration = observations.get("calibration_eligible", pd.Series(True, index=observations.index))
    pass_fail = observations.get("pass_fail_eligible", pd.Series(True, index=observations.index))
    boundary = observations.get("boundary_classification", pd.Series("", index=observations.index)).astype(str)
    return calibration.astype(bool) & pass_fail.astype(bool) & ~boundary.eq("E_UNRESOLVED_COMBINED_PACKAGE")


def calibration_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """The only population permitted to enter calibration/factor-fitting code."""
    return observations.loc[metric_eligible(observations)].copy()
