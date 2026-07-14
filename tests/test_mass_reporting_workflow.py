from __future__ import annotations

import pandas as pd

from scripts.mass_reporting_workflow import (
    audit_aligned_comparisons,
    audit_mass_summary,
    normalize_boundary_mapping_for_run,
    run_mass_reporting_workflow,
)


def _summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": "edca_run_case",
                "assembly_id": 0,
                "rank": 1,
                "rank_carbon": 1,
                "structural_class": "Steel frame",
                "assembly_complete": True,
                "eligible_for_ranking": True,
                "floor_component_status": "selected",
                "primary_beam_component_status": "selected",
                "secondary_beam_component_status": "selected",
                "column_component_status": "selected",
                "lateral_component_status": "not_required",
                "floor_concrete_mass_kg": 1000.0,
                "primary_beam_concrete_mass_kg": 0.0,
                "secondary_beam_concrete_mass_kg": 0.0,
                "column_concrete_mass_kg": 0.0,
                "lateral_concrete_mass_kg": 0.0,
                "concrete_mass_kg": 1000.0,
                "floor_rebar_mass_kg": 100.0,
                "primary_beam_rebar_mass_kg": 0.0,
                "secondary_beam_rebar_mass_kg": 0.0,
                "column_rebar_mass_kg": 0.0,
                "lateral_rebar_mass_kg": 0.0,
                "rebar_mass_kg": 100.0,
                "floor_screed_mass_kg": 0.0,
                "primary_beam_screed_mass_kg": 0.0,
                "secondary_beam_screed_mass_kg": 0.0,
                "column_screed_mass_kg": 0.0,
                "lateral_screed_mass_kg": 0.0,
                "screed_mass_kg": 0.0,
                "floor_steel_mass_kg": 0.0,
                "primary_beam_steel_mass_kg": 300.0,
                "secondary_beam_steel_mass_kg": 200.0,
                "column_steel_mass_kg": 500.0,
                "lateral_steel_mass_kg": 0.0,
                "steel_mass_kg": 1000.0,
                "floor_timber_mass_kg": 0.0,
                "primary_beam_timber_mass_kg": 0.0,
                "secondary_beam_timber_mass_kg": 0.0,
                "column_timber_mass_kg": 0.0,
                "lateral_timber_mass_kg": 0.0,
                "timber_mass_kg": 0.0,
                "total_material_mass_kg": 2100.0,
                "floor_concrete_volume_m3": 0.4,
                "concrete_volume_m3": 0.4,
                "rebar_volume_m3": 0.0,
                "screed_volume_m3": 0.0,
                "steel_volume_m3": 0.1,
                "timber_volume_m3": 0.0,
                "total_material_volume_m3": 0.5,
            }
        ]
    )


def test_legacy_boundary_mapping_is_normalized_for_mass_summary() -> None:
    mapping = pd.DataFrame(
        [
            {
                "case_study": "Case",
                "ref_design_option": "Steel option",
                "ref_category": "Hot-rolled section (primary beams)",
                "ref_quantity": 10.0,
                "ref_unit": "t/level",
                "correct_normalization_area_m2": 100.0,
                "ref_area_scope": "single_floor",
                "components_explicitly_included": "primary_beam+secondary_beam",
                "tool_component_fields": "beam_structural_steel_mass_per_m2;sec_beam_structural_steel_mass_per_m2",
            }
        ]
    )
    design_map = pd.DataFrame(
        [{"case_study": "Case", "run": "edca_run_case", "design_option": "Steel option", "structural_class": "Steel frame"}]
    )

    normalized = normalize_boundary_mapping_for_run(
        mapping,
        run_id="edca_run_case",
        case_study="Case",
        design_map=design_map,
    )

    assert normalized.loc[0, "reference_quantity"] == 100.0
    assert normalized.loc[0, "reference_unit"] == "kg/m2"
    assert normalized.loc[0, "source_columns"] == (
        "primary_beam_steel_mass_kg;secondary_beam_steel_mass_kg"
    )
    assert normalized.loc[0, "structural_class"] == "Steel frame"


def test_mass_summary_audit_detects_total_mismatch() -> None:
    summary = _summary()
    summary.loc[0, "total_material_mass_kg"] = 999.0

    violations = audit_mass_summary(summary, run_id="edca_run_case", file=pd.io.common.stringify_path("summary.csv"))

    assert "total_mass_matches_material_sums" in set(violations["invariant"])


def test_aligned_audit_detects_normalized_without_area() -> None:
    aligned = pd.DataFrame(
        [
            {
                "run id": "run",
                "mapping ID": "m1",
                "reference category": "Columns",
                "reference unit": "kg/m2",
                "reference area": float("nan"),
                "comparison unit": "kg/m2",
                "calculation status": "CALCULATED",
                "source columns used": '["column_steel_mass_kg"]',
            }
        ]
    )

    violations = audit_aligned_comparisons(aligned)

    assert "normalized_comparison_requires_reference_area" in set(violations["invariant"])


def test_batch_workflow_writes_consolidated_outputs(tmp_path) -> None:
    run_dir = tmp_path / "runs" / "edca_run_case"
    run_dir.mkdir(parents=True)
    _summary().to_csv(run_dir / "summary_assemblies_ranked_mass.csv", index=False)
    mapping = pd.DataFrame(
        [
            {
                "case_study": "Case",
                "ref_design_option": "Steel option",
                "ref_category": "Frame steel",
                "ref_quantity": 10.0,
                "ref_unit": "t/level",
                "correct_normalization_area_m2": 100.0,
                "ref_area_scope": "single_floor",
                "components_explicitly_included": "primary_beam+secondary_beam+column",
                "tool_component_fields": (
                    "beam_structural_steel_mass_per_m2;"
                    "sec_beam_structural_steel_mass_per_m2;"
                    "column_structural_steel_mass_per_m2"
                ),
            }
        ]
    )
    mapping_path = tmp_path / "reference_boundary_mapping.csv"
    mapping.to_csv(mapping_path, index=False)
    design_map = pd.DataFrame(
        [{"case_study": "Case", "run": "edca_run_case", "design_option": "Steel option", "structural_class": "Steel frame"}]
    )
    design_map_path = tmp_path / "calibration_dataset.csv"
    design_map.to_csv(design_map_path, index=False)

    aligned, violations, regression = run_mass_reporting_workflow(
        current_roots=[tmp_path / "runs"],
        mapping_path=mapping_path,
        output_dir=tmp_path / "out",
        design_option_map_path=design_map_path,
    )

    assert (tmp_path / "out" / "mass_reference_aligned_all_cases.csv").exists()
    assert (tmp_path / "out" / "mass_invariant_violations.csv").exists()
    assert (tmp_path / "out" / "mass_before_after_regression.csv").exists()
    assert aligned.loc[0, "calculation status"] == "CALCULATED"
    assert aligned.loc[0, "tool normalized quantity"] == 10.0
    assert violations.empty
    assert set(regression["status"]) == {"NO_BASELINE"}
