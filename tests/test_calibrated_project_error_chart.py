from pathlib import Path

import pandas as pd
import pytest

from edca_code.scripts.figures.compare_edca_to_reference import (
    PROJECT_ERROR_SOURCES,
    calibrated_project_category_contribution_table,
    calibrated_project_error_table,
    concise_project_typology,
    load_v51_project_error_rows,
    project_weight_pct_error_table,
)


ROOT = Path(__file__).resolve().parent.parent
V51_WORKBOOK = ROOT / "outputs/validation_v5_1_workbook/Calibration_Complete_V5_1_Raw.xlsx"


def test_repeated_cases_are_grouped_by_author_and_typology():
    rows = pd.DataFrame(
        [
            {
                "source": "Hart",
                "project": "Hart hart_001 — RC frame",
                "typology": "RC frame",
                "component_category": "concrete",
                "ref_weight_t": 100.0,
                "tool_weight_t": 110.0,
            },
            {
                "source": "Hart",
                "project": "Hart hart_002 — RC frame",
                "typology": "RC frame",
                "component_category": "concrete",
                "ref_weight_t": 300.0,
                "tool_weight_t": 330.0,
            },
            {
                "source": "Liang",
                "project": "Liang concrete",
                "typology": "concrete",
                "component_category": "concrete",
                "ref_weight_t": 1.0,
                "tool_weight_t": 100.0,
            },
        ]
    )

    table = calibrated_project_error_table(rows, sources=("Hart",))

    assert len(table) == 1
    assert table.iloc[0]["label"] == "Hart – RC frame"
    assert table.iloc[0]["pct_error"] == pytest.approx(10.0)


def test_typology_labels_remove_case_and_storey_noise():
    assert concise_project_typology(
        "Hart", "Hart hart_127 — timber frame", "unused"
    ) == "timber frame"
    assert concise_project_typology(
        "Hafez",
        "Hafez 2024 - Flat slab - 7.0 m x 7.5 m - 10 storeys - C30/37",
        "unused",
    ) == "Flat slab – 7.0 × 7.5 m"
    assert concise_project_typology(
        "Warneford", "PT Flat slab 6.6x7.5", "unused"
    ) == "PT Flat slab 6.6 × 7.5"


def test_v51_workbook_contains_every_requested_author():
    if not V51_WORKBOOK.exists():
        pytest.skip(f"validation workbook not found at {V51_WORKBOOK}")

    rows = load_v51_project_error_rows(V51_WORKBOOK)

    assert set(PROJECT_ERROR_SOURCES).issubset(set(rows["source"]))


def test_project_error_table_produces_one_aggregate_bar_per_project():
    rows = pd.DataFrame(
        [
            {
                "is_component_row": True,
                "use_in_component_charts": True,
                "ref_option_group": "Project A",
                "tool_option_group": "Project A",
                "ref_weight_t": 40.0,
                "tool_weight_t": 44.0,
            },
            {
                "is_component_row": True,
                "use_in_component_charts": True,
                "ref_option_group": "Project A",
                "tool_option_group": "Project A",
                "ref_weight_t": 60.0,
                "tool_weight_t": 66.0,
            },
        ]
    )

    table = project_weight_pct_error_table(rows)

    assert len(table) == 1
    assert table.iloc[0]["project"] == "Project A"
    assert table.iloc[0]["pct_error"] == pytest.approx(10.0)


def test_category_contributions_sum_to_the_project_error():
    rows = pd.DataFrame(
        [
            {
                "source": "Hart",
                "typology": "RC frame",
                "component_category": "concrete",
                "ref_weight_t": 80.0,
                "tool_weight_t": 88.0,
            },
            {
                "source": "Hart",
                "typology": "RC frame",
                "component_category": "rebar",
                "ref_weight_t": 20.0,
                "tool_weight_t": 18.0,
            },
        ]
    )

    table = calibrated_project_category_contribution_table(rows, sources=("Hart",))

    assert table["pct_point_contribution"].sum() == pytest.approx(6.0)
    assert set(table["label"]) == {"Hart – RC frame"}
