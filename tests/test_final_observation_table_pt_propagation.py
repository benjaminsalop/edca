"""Regression guard: a nonzero upstream PT tendon quantity must not become a
null prediction in the final calibration observation table.

This is the end-to-end counterpart to
test_assembly_mass_summary.py::test_pt_tendon_mass_survives_to_final_summary
(which guards the assembly_mass_summary module in isolation). This test
guards the downstream extraction script that builds the final observation
table from a manifest run, which is where the PT propagation defect actually
surfaced: pt_tendon_mass reached summary_assemblies_ranked_mass.csv correctly,
but the observation-to-model mapping table still pointed at mass_column_used
= NaN for PT rows, producing a null prediction despite a real, nonzero,
extractable model quantity.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "outputs" / "final_repair_2026_07_12" / "build_final_observation_table.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("build_final_observation_table", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_pt_tendon_row_is_not_null_when_manifest_has_nonzero_pt_mass(tmp_path, monkeypatch):
    mod = _load_module()

    # Minimal mapping row for a PT tendon observation, mimicking the real
    # calibrated_predictions.csv shape but with mass_column_used left NaN
    # (the pre-fix state) to prove the correction set repairs it.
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

    monkeypatch.setattr(mod, "MAPPING_SOURCE", mapping_path)
    monkeypatch.setattr(mod, "MANIFEST_DIR", tmp_path / "final_runs")
    monkeypatch.setattr(mod, "PT_TENDON_MAPPING_FIX", {"W13"})
    monkeypatch.setattr(mod, "STEEL_COLUMN_MAPPING_FIX", set())
    monkeypatch.setattr(mod, "NONCOMPARABLE_REFERENCE_AGGREGATION", set())
    monkeypatch.setattr(mod, "CLT_REMATCH_GROUPS", [])

    out = mod.build()
    row = out[out["obs_id"] == "W13"].iloc[0]

    assert row["extraction_status"] == "ok"
    assert pd.notna(row["final_prediction_t"])
    assert row["final_prediction_t"] > 0
    assert row["corrected_status_category"] != "model_output_missing"


def test_pt_tendon_row_without_mapping_fix_is_reported_as_missing_not_silently_wrong(tmp_path, monkeypatch):
    """Sanity check on the other direction: if a PT row is NOT in the mapping
    correction set and mass_column_used is genuinely NaN, it must be reported
    as model_output_missing rather than silently producing a value."""
    mod = _load_module()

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

    manifest_dir = tmp_path / "final_runs" / "warneford_6.6"
    manifest_dir.mkdir(parents=True)
    pd.DataFrame([{
        "floor_variant": "ec_pt_flatplate_200_7", "beam_variant": "", "secondary_beam_variant": "",
        "column_variant": "ec_gravity_column_350x350", "rank_carbon": 1,
        "floor_pt_mass_kg": 171000.0,
    }]).to_csv(manifest_dir / "summary_assemblies_ranked_mass.csv", index=False)

    monkeypatch.setattr(mod, "MAPPING_SOURCE", mapping_path)
    monkeypatch.setattr(mod, "MANIFEST_DIR", tmp_path / "final_runs")
    monkeypatch.setattr(mod, "PT_TENDON_MAPPING_FIX", set())  # fix NOT applied
    monkeypatch.setattr(mod, "STEEL_COLUMN_MAPPING_FIX", set())
    monkeypatch.setattr(mod, "NONCOMPARABLE_REFERENCE_AGGREGATION", set())
    monkeypatch.setattr(mod, "CLT_REMATCH_GROUPS", [])

    out = mod.build()
    row = out[out["obs_id"] == "W13"].iloc[0]

    assert row["extraction_status"] == "model_output_missing"
    assert pd.isna(row["final_prediction_t"])
