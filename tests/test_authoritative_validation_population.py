from pathlib import Path
import pandas as pd
import pytest

from scripts.observation_mapping.authoritative_validation_population import apply_authoritative_exclusions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagnostics/secondary_framing_closure_20260728"

def test_all_eleven_real_exclusions_match_exactly_once():
    rules = pd.read_csv(OUT / "VALIDATION_EXCLUSION_MAPPING.csv")
    migration = pd.read_csv(OUT / "EXCLUSION_TO_REAL_OBSERVATION_ID_MIGRATION.csv")
    assert len(rules) == 11
    assert (rules.expected_match_count == 1).all()
    assert (rules.actual_match_count == 1).all()
    assert len(migration) == 11 and migration.observation_id.is_unique
    assert set(rules.ref_cell) >= {"C36", "C45", "C51", "C58"}

def test_real_population_keeps_excluded_rows_visible_and_preserves_quantities():
    d = pd.read_csv(OUT / "AUTHORITATIVE_VALIDATION_POPULATION.csv")
    excluded = d[d.exclusion_id.notna()]
    assert len(excluded) == 11
    assert excluded.reference_quantity.notna().all()
    assert excluded.unadjusted_edca_quantity.notna().all()
    assert (~excluded.included_in_metrics).all()
    assert (~excluded.included_in_fitting).all()
    assert set(excluded.comparability_grade) == {"D"}
    before = d.grade.isin(["A", "B"])
    derived = d.observation_status.eq("DERIVED_CONSISTENCY_CHECK")
    assert derived.any()
    assert (~d.loc[derived, "included_in_metrics"]).all()
    assert d.included_in_metrics.sum() == before.sum() - len(excluded) - int(derived.sum())

def test_unmatched_or_ambiguous_rule_fails_closed():
    population = pd.read_csv(ROOT / "diagnostics/independent_calibration_review_20260728/COMPARABILITY_REGISTER.csv")
    rules = pd.read_csv(OUT / "VALIDATION_EXCLUSION_MAPPING.csv").head(1).copy()
    rules.loc[0, "ref_cell"] = "NOT_A_REAL_CELL"
    with pytest.raises(ValueError, match="expected 1 match"):
        apply_authoritative_exclusions(population, rules)
    rules = pd.read_csv(OUT / "VALIDATION_EXCLUSION_MAPPING.csv").head(1).copy()
    rules.loc[0, "expected_match_count"] = 2
    with pytest.raises(ValueError, match="expected 2 match"):
        apply_authoritative_exclusions(population, rules)
