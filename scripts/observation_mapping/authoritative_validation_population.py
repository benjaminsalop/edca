"""Single exclusion-aware validation population builder.

The population is derived from Claude's audited integrated register, not from
non-existent component-reconciliation exports.  Exclusion rules are exact
identity matches and therefore fail closed.
"""
from __future__ import annotations
import pandas as pd

IDENTITY = ["case", "workbook", "sheet", "ref_cell", "design", "component", "material"]


def _is_derived_total(population: pd.DataFrame) -> pd.Series:
    """Identify source totals that merely re-sum separately observed rows.

    This is deliberately a mapping rule, rather than a project/case rule:
    a source row explicitly marked as a duplicate/correlated ``OPTION TOTAL``
    is useful as a consistency check, but it is not an independent validation
    observation and must not be counted again in metrics or calibration.
    """
    component = population.get("component", pd.Series("", index=population.index)).fillna("").astype(str)
    duplicated = population.get(
        "duplicate_or_correlated_observation", pd.Series(False, index=population.index)
    ).fillna(False).astype(str).str.strip().str.lower().isin({"y", "yes", "true", "1"})
    return component.str.contains(r"\boption\s+total\b", case=False, regex=True) & duplicated

def stable_observation_id(df: pd.DataFrame) -> pd.Series:
    return df[IDENTITY].fillna("").astype(str).agg("|".join, axis=1)

def apply_authoritative_exclusions(population: pd.DataFrame, rules: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = set(IDENTITY + ["exclusion_id", "expected_match_count", "exclusion_reason"]) - set(rules.columns)
    if missing:
        raise ValueError(f"exclusion rules missing required identity fields: {sorted(missing)}")
    result = population.copy()
    result["observation_id"] = stable_observation_id(result)
    result["original_status"] = result.get("observation_status", "OBSERVED")
    result["exclusion_id"] = pd.NA
    result["exclusion_reason"] = result.get("exclusion_reason", "")
    result["included_in_metrics"] = result.get("metric_eligibility", result.grade.isin(["A", "B"])).astype(bool)
    result["included_in_fitting"] = result.get("calibration_eligibility", result.grade.isin(["A", "B"])).astype(bool)
    result["included_in_cross_validation"] = result["included_in_fitting"]
    migrations = []
    for rule in rules.itertuples(index=False):
        fields = {f: getattr(rule, f) for f in IDENTITY}
        mask = pd.Series(True, index=result.index)
        for field, value in fields.items():
            mask &= result[field].fillna("").astype(str).eq(str(value))
        actual = int(mask.sum())
        expected = int(rule.expected_match_count)
        if actual != expected:
            raise ValueError(f"exclusion {rule.exclusion_id} expected {expected} match(es), got {actual}; fields={fields}")
        result.loc[mask, ["included_in_metrics", "included_in_fitting", "included_in_cross_validation"]] = False
        result.loc[mask, "exclusion_id"] = rule.exclusion_id
        result.loc[mask, "exclusion_reason"] = rule.exclusion_reason
        result.loc[mask, "observation_status"] = "EXCLUDED_FROM_METRICS"
        migrations.append({"exclusion_id": rule.exclusion_id, "observation_id": result.loc[mask, "observation_id"].iloc[0], "expected_match_count": expected, "actual_match_count": actual, "mapping_status": "MATCHED"})

    # Derived source totals are not boundary exclusions: retain both raw
    # quantities and their signed error as an auditable consistency check.
    # They are simply not an additional, independent calibration observation.
    derived = _is_derived_total(result) & result["exclusion_id"].isna()
    result.loc[derived, ["included_in_metrics", "included_in_fitting", "included_in_cross_validation"]] = False
    result.loc[derived, "exclusion_reason"] = "derived total of separately observed component rows; consistency check only"
    result.loc[derived, "observation_status"] = "DERIVED_CONSISTENCY_CHECK"
    return result, pd.DataFrame(migrations)
