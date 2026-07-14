"""Regression guard for PT tendon propagation through the live final table builder."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_final_observation_table.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("build_final_observation_table", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_pt_tendon_row_is_not_null_when_manifest_has_nonzero_pt_mass(tmp_path):
    mod = _load_module()

    # Minimal mapping row for a PT tendon observation. The pre-fix table left
    # mass_column_used blank; the live builder must route PT rows to
    # floor_pt_mass_kg when that upstream final-manifest quantity exists.
    mapping = pd.DataFrame([{
        "obs_id": "W13", "case_study": "Warneford", "design_option": "PT Flat slab 6.6x6.6",
        "component": "pt_tendon", "edca_field": "pt_tendon_mass", "material_class": "steel_pt",
        "ref_mass_t": 57.0, "signed_error_pct": float("nan"),
        "floor_variant": "ec_pt_flatplate_200_7", "beam_variant": "", "secondary_beam_variant": "",
        "column_variant": "ec_gravity_column_350x350", "mass_column_used": float("nan"),
        "normalization_num_floors": 3.0, "manifest_run": "warneford_6.6",
        "calibration_status": "calibration",
    }])
    mapping_path = tmp_path / "calibrated_predictions.csv"
    mapping.to_csv(mapping_path, index=False)

    manifest = pd.DataFrame([{
        "floor_variant": "ec_pt_flatplate_200_7", "beam_variant": "", "secondary_beam_variant": "",
        "column_variant": "ec_gravity_column_350x350", "rank_carbon": 1,
        "floor_pt_mass_kg": 171000.0,  # nonzero upstream PT quantity
    }])
    manifest_dir = tmp_path / "final_runs" / "warneford_6.6"
    manifest_dir.mkdir(parents=True)
    manifest.to_csv(manifest_dir / "summary_assemblies_ranked_mass.csv", index=False)

    out = mod.build(mapping_path, tmp_path / "final_runs", tmp_path / "missing_zeitz.csv")
    row = out[out["obs_id"] == "W13"].iloc[0]

    assert row["match_status"] == "ok(n=1)"
    assert row["after_prediction_t"] == 57.0
    assert row["corrected_status_category"] != "model_output_missing"
