from __future__ import annotations

import json
import sys
from pathlib import Path
import subprocess

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edca_code.scripts.core.validation_crosswalk import emit_crosswalk_predictions, load_crosswalk


def _rule(**overrides: object) -> pd.DataFrame:
    row = {
        "observation_id": "REFV1-TEST", "reference_source": "Paper", "project_case": "Case",
        "component": "floor", "material": "concrete", "reference_quantity": "10", "units": "t",
        "mapping_status": "Verified", "edca_case_id": "case_a",
        "edca_output_field": "floor_concrete_mass_per_m2",
        "assembly_selector_json": json.dumps({"floor_variant": "exact_floor"}),
        "mapping_evidence": "control file and source scope reviewed",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_crosswalk_emits_only_an_exact_non_rank_selector():
    assemblies = pd.DataFrame([
        {"floor_variant": "exact_floor", "floor_concrete_mass_per_m2": 20.0, "rank": 99},
        {"floor_variant": "other_floor", "floor_concrete_mass_per_m2": 100.0, "rank": 1},
    ])
    predictions, audit = emit_crosswalk_predictions(assemblies, _rule(), case_id="case_a", total_gfa_m2=1000.0)
    assert predictions.loc[0, "prediction_quantity"] == 20.0
    assert audit.loc[0, "emission_status"] == "emitted_verified"


def test_crosswalk_does_not_emit_unreviewed_rules():
    assemblies = pd.DataFrame([{"floor_variant": "exact_floor", "floor_concrete_mass_per_m2": 20.0}])
    predictions, audit = emit_crosswalk_predictions(
        assemblies, _rule(mapping_status="Requires manual review"), case_id="case_a", total_gfa_m2=1000.0
    )
    assert predictions.empty
    assert audit.loc[0, "emission_status"] == "not_emitted_unreviewed_mapping"


def test_crosswalk_rejects_rank_based_selectors():
    assemblies = pd.DataFrame([{"floor_variant": "exact_floor", "floor_concrete_mass_per_m2": 20.0, "rank": 1}])
    with pytest.raises(ValueError, match="rank"):
        emit_crosswalk_predictions(
            assemblies, _rule(assembly_selector_json=json.dumps({"rank": 1})), case_id="case_a", total_gfa_m2=1000.0
        )


def test_consolidator_rejects_duplicate_observation_ids(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "consolidate_industry_calibration.py"
    for case in ("case_a", "case_b"):
        directory = tmp_path / case
        directory.mkdir()
        pd.DataFrame([{
            "observation_id": "REFV1-DUP", "reference_quantity": 1.0, "prediction_quantity": 1.0,
            "mapping_status": "Verified", "emission_status": "emitted_verified",
        }]).to_csv(directory / "industry_calibration.csv", index=False)
    result = subprocess.run(
        [sys.executable, str(script), "--runs-root", str(tmp_path), "--out", str(tmp_path / "combined.csv")],
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Duplicate observation IDs" in result.stderr


def test_v3_register_aliases_are_normalized_without_mapping_inference(tmp_path):
    path = tmp_path / "register.csv"
    pd.DataFrame([{
        "observation_id": "REFV1-REGISTER", "source": "Paper", "project": "Case",
        "component": "floor", "material": "concrete", "reference_quantity": "10",
        "reference_unit": "t", "mapping_status": "Requires manual review",
        "edca_case_id": "", "edca_output_field": "", "assembly_selector_json": "",
        "mapping_evidence": "",
    }]).to_csv(path, index=False)
    loaded = load_crosswalk(path)
    assert loaded.loc[0, "reference_source"] == "Paper"
    assert loaded.loc[0, "project_case"] == "Case"
    assert loaded.loc[0, "units"] == "t"


def test_postprocessor_uses_declared_cluster_fields(tmp_path):
    register = tmp_path / "register.csv"
    predictions = tmp_path / "predictions.csv"
    out = tmp_path / "metrics.json"
    pd.DataFrame([
        {"observation_id": "O1", "comparability_grade": "A", "reference_quantity": 100,
         "design_case_cluster_id": "case-1", "source_cluster_id": "source-1"},
        {"observation_id": "O2", "comparability_grade": "B", "reference_quantity": 200,
         "design_case_cluster_id": "case-2", "source_cluster_id": "source-1"},
        {"observation_id": "O3", "comparability_grade": "C", "reference_quantity": 10,
         "design_case_cluster_id": "case-3", "source_cluster_id": "source-2"},
    ]).to_csv(register, index=False)
    pd.DataFrame([
        {"observation_id": "O1", "prediction_quantity": 110},
        {"observation_id": "O2", "prediction_quantity": 160},
    ]).to_csv(predictions, index=False)
    script = Path(__file__).resolve().parents[1] / "scripts" / "postprocess_validation_metrics.py"
    result = subprocess.run(
        [sys.executable, str(script), "--register", str(register), "--predictions", str(predictions), "--out", str(out)],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    metrics = pd.read_json(out, typ="series")
    assert metrics["coverage"]["grade_counts"]["A"] == 1
    assert metrics["accuracy_m1_observation_weighted"]["mae"] == pytest.approx(25.0)
