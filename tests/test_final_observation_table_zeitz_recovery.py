"""Regression guards for Zeitz final observation-table recovery."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_final_observation_table.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("build_final_observation_table", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _empty_predictions(path: Path) -> None:
    pd.DataFrame(columns=[
        "obs_id", "case_study", "design_option", "component", "edca_field",
        "material_class", "ref_mass_t", "signed_error_pct", "floor_variant",
        "beam_variant", "secondary_beam_variant", "column_variant",
        "mass_column_used", "normalization_num_floors", "manifest_run",
        "calibration_status",
    ]).to_csv(path, index=False)


def _zeitz_reference(path: Path) -> None:
    pd.DataFrame([
        {
            "case_study": "Structural_BoM - Zeitz_Parking_Comparison",
            "ref_option_group": "Zeitz Cellular steel parking garage",
            "component_category": "steel",
            "ref_weight_t": 172.0,
            "tool_weight_t": 161.568814,
            "raw_pct_error_weight_t": -6.064643,
            "has_weight_pair": True,
            "use_in_component_charts": True,
        },
        {
            "case_study": "Structural_BoM - Zeitz_Parking_Comparison",
            "ref_option_group": "Zeitz Precast concrete parking garage",
            "component_category": "concrete",
            "ref_weight_t": 319.0,
            "tool_weight_t": 333.962391,
            "raw_pct_error_weight_t": 4.690405,
            "has_weight_pair": True,
            "use_in_component_charts": True,
        },
    ]).to_csv(path, index=False)


def _zeitz_manifest(manifest_dir: Path) -> None:
    run_dir = manifest_dir / "zeitz"
    run_dir.mkdir(parents=True)
    pd.DataFrame([{"case_id": "zeitz", "rank_carbon": 1}]).to_csv(
        run_dir / "summary_assemblies_ranked_mass.csv",
        index=False,
    )


def test_zeitz_mapped_reference_rows_are_generated_from_successful_manifest(tmp_path):
    mod = _load_module()
    predictions = tmp_path / "calibrated_predictions.csv"
    zeitz_reference = tmp_path / "zeitz_reference.csv"
    manifest_dir = tmp_path / "final_runs"
    _empty_predictions(predictions)
    _zeitz_reference(zeitz_reference)
    _zeitz_manifest(manifest_dir)

    out = mod.build(predictions, manifest_dir, zeitz_reference)
    zeitz = out[out["case_study"] == "Zeitz"]

    assert len(zeitz) == 2
    assert set(zeitz["obs_id"]) == {"Z01", "Z02"}
    assert set(zeitz["match_status"]) == {"ok(zeitz_validation_reference_extraction)"}
    assert zeitz["after_prediction_t"].notna().all()
    assert zeitz["corrected_status_category"].eq("in_band").all()


def test_successful_manifest_with_mapped_reference_cannot_silently_drop_zeitz(tmp_path):
    mod = _load_module()
    zeitz_reference = tmp_path / "zeitz_reference.csv"
    manifest_dir = tmp_path / "final_runs"
    _zeitz_reference(zeitz_reference)
    _zeitz_manifest(manifest_dir)
    empty_output = pd.DataFrame(columns=["case_study"])

    with pytest.raises(RuntimeError, match="zero Zeitz observations"):
        mod.assert_no_silent_mapped_case_drop(empty_output, manifest_dir, zeitz_reference)
