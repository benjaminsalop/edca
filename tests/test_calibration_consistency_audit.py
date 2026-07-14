from pathlib import Path

import pandas as pd
import pytest

from scripts.calibration_consistency_audit import (
    _beam_reference_weight_kg_m,
    audit_final_repair_table,
    audit_manifest_reconciliation,
    audit_predictions,
)


def _prediction_row(**overrides):
    row = {
        "obs_id": "T01",
        "case_study": "Case",
        "design_option": "Option",
        "component": "floor_slab",
        "edca_field": "floor_concrete_mass",
        "material_class": "concrete",
        "split_role": "validation",
        "ref_mass_t": 100.0,
        "manifest_run": "case",
        "normalization_num_floors": 1,
        "mass_column_used": "floor_concrete_mass_kg",
        "calibrated_prediction_t": 105.0,
        "signed_error_pct": 5.0,
        "abs_error_pct": 5.0,
        "prediction_status": "ok",
        "notes": "good agreement",
        "selected_assembly_after": "CIP Flat Slab Floor, RC Columns",
        "span_pair": "6.0x6.0",
    }
    row.update(overrides)
    return row


def _manifest(tmp_path: Path) -> Path:
    manifest_dir = tmp_path / "manifest"
    run_dir = manifest_dir / "edca_run_case"
    run_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "structural_class": "ok",
                "floor_concrete_mass_kg": 100.0,
                "primary_beam_concrete_mass_kg": 10.0,
                "secondary_beam_concrete_mass_kg": 0.0,
                "column_concrete_mass_kg": 5.0,
                "lateral_concrete_mass_kg": 0.0,
                "concrete_mass_kg": 115.0,
                "rebar_mass_kg": 0.0,
                "screed_mass_kg": 0.0,
                "steel_mass_kg": 0.0,
                "timber_mass_kg": 0.0,
                "total_material_mass_kg": 115.0,
            }
        ]
    ).to_csv(run_dir / "summary_assemblies_ranked_mass.csv", index=False)
    return manifest_dir


def test_primary_error_band_and_note_checks(tmp_path):
    manifest_dir = _manifest(tmp_path)
    predictions_path = tmp_path / "predictions.csv"
    df = pd.DataFrame(
        [
            _prediction_row(
                calibrated_prediction_t=125.0,
                signed_error_pct=25.0,
                abs_error_pct=25.0,
                notes="good agreement",
            )
        ]
    )
    df.to_csv(predictions_path, index=False)

    issues = audit_predictions(df, predictions_path, manifest_dir)
    check_ids = {issue.check_id for issue in issues}

    assert "outside_primary_error_band" in check_ids
    assert "evidence_note_inconsistent" in check_ids


def test_material_mismatch_and_non_concrete_column_check(tmp_path):
    manifest_dir = _manifest(tmp_path)
    predictions_path = tmp_path / "predictions.csv"
    df = pd.DataFrame(
        [
            _prediction_row(
                component="column",
                edca_field="column_concrete_mass",
                material_class="concrete",
                mass_column_used="column_steel_mass_kg",
                selected_assembly_after="CIP Flat Slab Floor, Steel Columns",
            )
        ]
    )
    df.to_csv(predictions_path, index=False)

    issues = audit_predictions(df, predictions_path, manifest_dir)
    check_ids = [issue.check_id for issue in issues]

    assert check_ids.count("material_category_mismatch") >= 2


def test_manifest_reconciliation_flags_bad_total(tmp_path):
    manifest_dir = _manifest(tmp_path)
    summary = manifest_dir / "edca_run_case" / "summary_assemblies_ranked_mass.csv"
    df = pd.read_csv(summary)
    df.loc[0, "concrete_mass_kg"] = 999.0
    df.to_csv(summary, index=False)

    issues = audit_manifest_reconciliation(manifest_dir)

    assert any(issue.check_id == "component_total_reconciliation" for issue in issues)


def test_w19_reference_implied_weight_uses_total_length_basis():
    row = pd.Series(
        {
            "obs_id": "W19",
            "component": "secondary_beam",
            "ref_mass_t": 336.0,
            "beam_span_m": 6.6,
            "beam_member_count": 87,
            "normalization_num_floors": 3,
        }
    )

    kg_m, basis = _beam_reference_weight_kg_m(row)

    assert basis == "beam_span_m * beam_member_count * normalization_num_floors"
    assert kg_m == pytest.approx(195.3, rel=0.01)


def test_final_repair_schema_checks_requested_rows(tmp_path):
    manifest_dir = _manifest(tmp_path)
    predictions_path = tmp_path / "final_corrected_observation_table.csv"
    rows = []
    for obs_id in ["W04", "W10", "W15", "W32", "W38", "W43", "W58", "W63"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Warneford",
                "design_option": "RC Flat Slab",
                "component": "column_rebar",
                "edca_field": "column_rebar_mass",
                "material_class": "rebar",
                "ref_mass_t": 23.0,
                "before_signed_error_pct": -33.0,
                "after_prediction_t": 24.6,
                "after_signed_error_pct": 7.1,
                "after_abs_error_pct": 7.1,
                "corrected_status_category": "in_band",
                "match_status": "ok(n=1)",
                "calibration_status": "validation_only",
                "manifest_run": "case",
            }
        )
    for obs_id in ["W20", "W23", "W48", "W51", "W68", "W71"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Warneford",
                "design_option": "Steel with CLT Slabs",
                "component": "column",
                "edca_field": "column_steel_mass",
                "material_class": "steel",
                "ref_mass_t": 30.0,
                "before_signed_error_pct": -100.0,
                "after_prediction_t": 20.0,
                "after_signed_error_pct": -33.0,
                "after_abs_error_pct": 33.0,
                "corrected_status_category": "corrected_mapping_fixed",
                "match_status": "ok(n=1)",
                "calibration_status": "calibration",
                "manifest_run": "case",
            }
        )
    for obs_id in ["W21", "W25"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Warneford",
                "design_option": "Steel with CLT Slabs",
                "component": "primary_beam",
                "edca_field": "beam_steel_mass",
                "material_class": "steel",
                "ref_mass_t": 151.0,
                "before_signed_error_pct": -35.0,
                "after_prediction_t": 112.0,
                "after_signed_error_pct": -26.0,
                "after_abs_error_pct": 26.0,
                "corrected_status_category": "out_of_band_open",
                "match_status": "ok(rematched_after_selfweight_fix)",
                "calibration_status": "validation_only",
                "manifest_run": "case",
            }
        )
    for obs_id in ["MK05", "KU01"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Holdout",
                "design_option": "Holdout",
                "component": "floor_slab",
                "edca_field": "floor_concrete_mass",
                "material_class": "concrete",
                "ref_mass_t": 100.0,
                "before_signed_error_pct": 700.0,
                "after_prediction_t": None,
                "after_signed_error_pct": None,
                "after_abs_error_pct": None,
                "corrected_status_category": "reference_aggregation_mismatch",
                "match_status": "excluded_reference_aggregation_mismatch",
                "calibration_status": "holdout",
                "manifest_run": "case",
            }
        )
    # Fill to the required final package size so the count check is not what this test exercises.
    for idx in range(92 - len(rows)):
        rows.append(
            {
                "obs_id": f"X{idx:02d}",
                "case_study": "Case",
                "design_option": "Option",
                "component": "floor_slab",
                "edca_field": "floor_concrete_mass",
                "material_class": "concrete",
                "ref_mass_t": 100.0,
                "before_signed_error_pct": 0.0,
                "after_prediction_t": 100.0,
                "after_signed_error_pct": 0.0,
                "after_abs_error_pct": 0.0,
                "corrected_status_category": "in_band",
                "match_status": "ok(n=1)",
                "calibration_status": "validation_only",
                "manifest_run": "case",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(predictions_path, index=False)

    issues = audit_final_repair_table(df, predictions_path, manifest_dir)
    check_ids = {issue.check_id for issue in issues}

    assert "repaired_column_rebar_prediction" not in check_ids
    assert "steel_column_mapping" not in check_ids
    assert "clt_primary_beam_selfweight_repair" not in check_ids
    assert "reference_aggregation_status" not in check_ids


def test_final_repair_audit_requires_zeitz_rows_when_manifest_exists(tmp_path):
    manifest_dir = _manifest(tmp_path)
    zeitz_dir = manifest_dir / "zeitz"
    zeitz_dir.mkdir()
    pd.DataFrame([{"case_id": "zeitz"}]).to_csv(
        zeitz_dir / "summary_assemblies_ranked_mass.csv",
        index=False,
    )
    predictions_path = tmp_path / "final_corrected_observation_table.csv"
    rows = []
    for obs_id in ["W04", "W10", "W15", "W32", "W38", "W43", "W58", "W63"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Warneford",
                "design_option": "RC Flat Slab",
                "component": "column_rebar",
                "edca_field": "column_rebar_mass",
                "material_class": "rebar",
                "ref_mass_t": 23.0,
                "before_signed_error_pct": -33.0,
                "after_prediction_t": 24.6,
                "after_signed_error_pct": 7.1,
                "after_abs_error_pct": 7.1,
                "corrected_status_category": "in_band",
                "match_status": "ok(n=1)",
                "calibration_status": "validation_only",
                "manifest_run": "case",
            }
        )
    for obs_id in ["W20", "W23", "W48", "W51", "W68", "W71"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Warneford",
                "design_option": "Steel with CLT Slabs",
                "component": "column",
                "edca_field": "column_steel_mass",
                "material_class": "steel",
                "ref_mass_t": 30.0,
                "before_signed_error_pct": -100.0,
                "after_prediction_t": 20.0,
                "after_signed_error_pct": -33.0,
                "after_abs_error_pct": 33.0,
                "corrected_status_category": "corrected_mapping_fixed",
                "match_status": "ok(n=1)",
                "calibration_status": "calibration",
                "manifest_run": "case",
            }
        )
    for obs_id in ["W21", "W25"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Warneford",
                "design_option": "Steel with CLT Slabs",
                "component": "primary_beam",
                "edca_field": "beam_steel_mass",
                "material_class": "steel",
                "ref_mass_t": 151.0,
                "before_signed_error_pct": -35.0,
                "after_prediction_t": 112.0,
                "after_signed_error_pct": -26.0,
                "after_abs_error_pct": 26.0,
                "corrected_status_category": "out_of_band_open",
                "match_status": "ok(rematched_after_selfweight_fix)",
                "calibration_status": "validation_only",
                "manifest_run": "case",
            }
        )
    for obs_id in ["MK05", "KU01"]:
        rows.append(
            {
                "obs_id": obs_id,
                "case_study": "Holdout",
                "design_option": "Holdout",
                "component": "floor_slab",
                "edca_field": "floor_concrete_mass",
                "material_class": "concrete",
                "ref_mass_t": 100.0,
                "before_signed_error_pct": 700.0,
                "after_prediction_t": None,
                "after_signed_error_pct": None,
                "after_abs_error_pct": None,
                "corrected_status_category": "reference_aggregation_mismatch",
                "match_status": "excluded_reference_aggregation_mismatch",
                "calibration_status": "holdout",
                "manifest_run": "case",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(predictions_path, index=False)

    issues = audit_final_repair_table(df, predictions_path, manifest_dir)

    assert any(issue.check_id == "zeitz_observation_missing" for issue in issues)
    assert not any(issue.check_id == "dataset_status_count_mismatch" for issue in issues)
