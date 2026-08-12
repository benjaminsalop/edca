import pandas as pd
import pytest

from scripts.observation_mapping.build_validation_reporting import build_reports


def _rows() -> pd.DataFrame:
    return pd.DataFrame([
        {"case": "Author A", "design": "Steel total", "component": "Steel total", "material": "steel", "reference_quantity": 100., "unadjusted_edca_quantity": 80., "included_in_metrics": True, "reference_source_cluster_id": "paper-a", "case_study_cluster_id": "case-a"},
        {"case": "Author A", "design": "Floor", "component": "Slab", "material": "concrete", "reference_quantity": 100., "unadjusted_edca_quantity": 130., "included_in_metrics": True, "reference_source_cluster_id": "paper-a", "case_study_cluster_id": "case-a"},
        {"case": "Author B", "design": "Other", "component": "Columns", "material": "steel", "reference_quantity": 100., "unadjusted_edca_quantity": 100., "included_in_metrics": True, "reference_source_cluster_id": "paper-b", "case_study_cluster_id": "case-b"},
    ])


def test_report_uses_matched_quantity_and_requested_error_sign():
    audit = build_reports(_rows())["audit"]
    steel = audit.iloc[0]
    assert steel.total_scope == "beams_columns_only"
    assert steel.tool_scope == "steel_beams_columns_only = primary_steel + secondary_steel + steel_columns"
    assert steel.mapped_comparison_mass == 80.
    assert steel.final_error_pct == pytest.approx(20.)
    assert audit.iloc[1].final_error_pct == pytest.approx(-30.)


def test_author_paper_exclusion_keeps_rows_in_audit():
    rules = pd.DataFrame([{"author_group": "Author A", "paper_id": "paper-a", "exclusion_reason": "not comparable"}])
    reports = build_reports(_rows(), rules)
    assert len(reports["audit"]) == 3
    assert len(reports["excluded"]) == 2
    assert not reports["audit"].iloc[0].include_in_metrics


def test_two_or_fewer_case_failures_are_flagged_residual_not_excluded():
    audit = build_reports(_rows(), retain_residual_case_studies=True)["audit"]
    assert audit.iloc[1].residual_failure
    assert audit.iloc[1].include_in_metrics
