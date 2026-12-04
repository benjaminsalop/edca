from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "postprocess_corrected_baseline_v2.py"


def _input(path: Path) -> None:
    pd.DataFrame([
        {
            "observation_id": "OBS-1", "author_group": "Source A", "case_id": "Case 1",
            "system_typology": "RC slab", "component": "floor", "material_category": "concrete",
            "reference_quantity": 100.0, "unadjusted_edca_quantity": 110.0,
            "include_in_metrics": True, "span_m": 6.0, "level_count": 5,
        },
        {
            "observation_id": "OBS-2", "author_group": "Source B", "case_id": "Case 2",
            "system_typology": "RC slab", "component": "floor", "material_category": "concrete",
            "reference_quantity": 0.25, "unadjusted_edca_quantity": 0.5,
            "include_in_metrics": True,
        },
        {
            "observation_id": "OBS-3", "author_group": "Source A", "case_id": "Case 1",
            "system_typology": "RC slab", "component": "total", "material_category": "steel",
            "reference_quantity": 200.0, "unadjusted_edca_quantity": 190.0,
            "include_in_metrics": False, "exclusion_reason": "derived total of child rows",
        },
    ]).to_csv(path, index=False)


def test_postprocessor_preserves_rows_and_suppresses_tiny_quantity_percentages(tmp_path):
    current = tmp_path / "current.csv"
    output = tmp_path / "out"
    _input(current)
    subprocess.run([
        sys.executable, str(SCRIPT), "--current", str(current), "--out", str(output),
        "--min-reference-for-percent", "1.0",
    ], check=True)
    register = pd.read_csv(output / "immutable_observation_register.csv")
    metrics = pd.read_csv(output / "metrics_overall.csv")
    assert register["observation_id"].tolist() == ["OBS-1", "OBS-2", "OBS-3"]
    assert not bool(register.loc[register.observation_id == "OBS-2", "percent_metric_eligible"].iloc[0])
    assert register.loc[register.observation_id == "OBS-3", "boundary_classification"].iloc[0] == "Diagnostic only"
    assert int(metrics.loc[0, "n"]) == 2
    assert int(metrics.loc[0, "n_percent_metric"]) == 1
    populations = pd.read_csv(output / "metrics_by_population.csv").set_index("population")
    assert int(populations.loc["A_primary_validation", "n"]) == 2
    assert int(populations.loc["B_primary_plus_valid_scope_adjustment", "n"]) == 2
    assert int(populations.loc["C_diagnostic_only", "n"]) == 1
    assert int(populations.loc["D_all_technically_mapped", "n"]) == 3


def test_boundary_only_mode_does_not_emit_headline_metrics(tmp_path):
    current = tmp_path / "current.csv"
    output = tmp_path / "out"
    _input(current)
    subprocess.run([
        sys.executable, str(SCRIPT), "--current", str(current), "--out", str(output), "--boundary-only",
    ], check=True)
    assert (output / "validation_boundary_audit.csv").exists()
    assert not (output / "metrics_overall.csv").exists()


def test_postprocessor_can_join_reference_and_prediction_files_by_observation_id(tmp_path):
    reference = tmp_path / "reference.csv"
    prediction = tmp_path / "prediction.csv"
    output = tmp_path / "out"
    _input(reference)
    pd.DataFrame([
        {"observation_id": "OBS-1", "edca_analytical_quantity": 120.0},
        {"observation_id": "OBS-2", "edca_analytical_quantity": 0.5},
        {"observation_id": "OBS-3", "edca_analytical_quantity": 190.0},
    ]).to_csv(prediction, index=False)
    subprocess.run([
        sys.executable, str(SCRIPT), "--reference", str(reference), "--predictions", str(prediction), "--out", str(output),
    ], check=True)
    register = pd.read_csv(output / "immutable_observation_register.csv")
    assert register.loc[register.observation_id == "OBS-1", "edca_analytical_quantity"].iloc[0] == 120.0
