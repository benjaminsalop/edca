import pandas as pd

from scripts.observation_mapping.authoritative_validation_population import apply_authoritative_exclusions


def test_derived_option_total_is_visible_but_never_metric_eligible():
    population = pd.DataFrame([
        {"case": "Any", "workbook": "x", "sheet": "s", "ref_cell": "C1", "design": "Steel", "component": "Primary beam", "material": "steel", "grade": "A"},
        {"case": "Any", "workbook": "x", "sheet": "s", "ref_cell": "C2", "design": "Steel", "component": "Steel framing OPTION TOTAL", "material": "steel", "grade": "B", "duplicate_or_correlated_observation": "y"},
    ])
    rules = pd.DataFrame(columns=[
        "case", "workbook", "sheet", "ref_cell", "design", "component", "material",
        "exclusion_id", "expected_match_count", "exclusion_reason",
    ])

    result, _ = apply_authoritative_exclusions(population, rules)

    total = result.loc[result.component.eq("Steel framing OPTION TOTAL")].iloc[0]
    assert total.observation_status == "DERIVED_CONSISTENCY_CHECK"
    assert not total.included_in_metrics
    assert not total.included_in_fitting
