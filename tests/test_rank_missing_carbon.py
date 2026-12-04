from __future__ import annotations

import pandas as pd

from edca_code.scripts.core.rank import rank_and_export_summary


def test_rank_skips_groups_with_only_missing_carbon() -> None:
    candidates = pd.DataFrame(
        [
            {"system_family": "supported", "system_variant": "a", "material_family": "composite", "carbon_total_kgCO2": 12.0},
            {"system_family": "supported", "system_variant": "a", "material_family": "composite", "carbon_total_kgCO2": 8.0},
            {"system_family": "unsupported", "system_variant": "b", "material_family": "unknown", "carbon_total_kgCO2": None},
        ]
    )

    summaries = rank_and_export_summary(candidates, material_col="material_family")

    assert summaries["lowest_per_brand"]["carbon_total_kgCO2"].tolist() == [8.0]
    assert summaries["lowest_per_type"]["carbon_total_kgCO2"].tolist() == [8.0]
    assert summaries["lowest_per_material"]["carbon_total_kgCO2"].tolist() == [8.0]


def test_rank_returns_empty_minimum_summaries_when_all_carbon_is_missing() -> None:
    candidates = pd.DataFrame(
        [{"system_family": "unsupported", "system_variant": "b", "material_family": "unknown", "carbon_total_kgCO2": None}]
    )

    summaries = rank_and_export_summary(candidates, material_col="material_family")

    assert len(summaries["ranked_all"]) == 1
    assert summaries["lowest_per_brand"].empty
    assert summaries["lowest_per_type"].empty
    assert summaries["lowest_per_material"].empty
