from pathlib import Path

import pandas as pd

from scripts.warneford_quantity_reconstruction_audit import (
    candidate_defect,
    selected_summary_row_by_mass,
)


def test_mass_backmatch_recovers_summary_row_without_mapping_sidecar(tmp_path: Path):
    manifest = tmp_path / "final_runs" / "warneford_6.6"
    manifest.mkdir(parents=True)
    pd.DataFrame([
        {
            "floor_variant": "floor_a",
            "beam_variant": "primary_a",
            "secondary_beam_variant": "secondary_a",
            "column_variant": "column_a",
            "rank_carbon": 7,
            "secondary_beam_steel_mass_kg": 270435.354545,
        }
    ]).to_csv(manifest / "summary_assemblies_ranked_mass.csv", index=False)
    pd.DataFrame([
        {
            "floor_variant": "floor_a",
            "beam_variant": "primary_a",
            "secondary_beam_variant": "secondary_a",
            "column_variant": "column_a",
            "rank_carbon": 7,
            "secondary_beam_layout_factor": 2.0,
        }
    ]).to_csv(manifest / "summary_assemblies_ranked.csv", index=False)
    row = pd.Series({
        "obs_id": "W19",
        "manifest_run": "warneford_6.6",
        "component": "secondary_beam",
        "material_class": "steel",
        "after_prediction_t": 90.1451181817,
        "normalization_num_floors": 3,
    })

    summary, status = selected_summary_row_by_mass(row, tmp_path / "final_runs")

    assert status.startswith("mass_backmatch")
    assert summary["secondary_beam_variant"] == "secondary_a"


def test_candidate_defect_flags_w19_style_four_x_length_gap():
    row = {
        "component": "secondary_beam",
        "reference_to_modeled_length_ratio": 3.73,
        "reference_to_reported_mass_ratio": 3.73,
    }

    assert "4x" in candidate_defect(row)
