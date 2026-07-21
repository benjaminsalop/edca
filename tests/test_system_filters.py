"""Tests for SYSTEM_FILTERS' two practical modes.

Mode A (no SYSTEM_FILTERS): unrestricted production/research mode. The full
canonical catalogs enter the normal pipeline unchanged -- no family
filtering occurs.

Mode B (SYSTEM_FILTERS present): fast diagnostic mode. Evaluation is
restricted to the requested family/families; unrequested systems (including
waffle slab) must never appear; a missing requested family aborts loudly;
a structurally infeasible requested family yields zero eligible assemblies
rather than a silent substitution. This mode is not required to be
exhaustive and is not formal validation evidence -- see
build_full_assembly_sweep's docstring.

Kept intentionally small, one test group per required guarantee:
  1. no-filter control preserves all catalog rows before engineering checks
  2. filtered family-only control evaluates only that family
  3. missing requested family raises ConfigurationError
  4. structurally infeasible requested families return zero eligible
     assemblies without substitution
  5. column-labeled rows cannot be selected as beams
  6. filtered and unfiltered evaluation of the same retained assembly gives
     the same engineering result

Plus a small, separate group for --no-plots/--summary-only (a different
subsystem, unrelated to family filtering).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from edca_code.scripts import run_edca
from edca_code.scripts.run_edca import (
    ConfigurationError,
    _apply_family_variant_filter,
    _narrow_beam_catalog_for_roles,
    _resolve_system_filters,
    build_criteria,
    evaluate_and_write_component_catalogs,
)
from edca_code.scripts.core import assembly_summary as assembly_summary_mod
from edca_code.scripts.core.assembly_summary import (
    _exclude_column_labeled_rows,
    build_assembly_rankings,
    build_full_assembly_sweep,
)
from edca_code.scripts.core.parse import ControlFile


def _make_args(**overrides: Any) -> "run_edca.argparse.Namespace":
    import argparse

    ns = argparse.Namespace(
        floor_family=[], floor_variant=[],
        primary_beam_family=[], primary_beam_variant=[],
        secondary_beam_family=[], secondary_beam_variant=[],
        column_family=[], column_variant=[],
        lateral_family=[], lateral_variant=[],
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def _catalog(families, variants) -> pd.DataFrame:
    return pd.DataFrame({"system_family": families, "system_variant": variants})


def _typed_catalog(rows: list[dict]) -> pd.DataFrame:
    """Rows with system_family/system_variant/material_family/category/type,
    the five normalized columns every component catalog carries after
    _load_component_catalog."""
    return pd.DataFrame(rows)


def _minimal_floors(**overrides) -> pd.DataFrame:
    defaults = dict(
        system_variant="floor_a1", system_family="floor_a",
        floor_category="rc", category="rc", floor_type="flat_slab", type="flat_slab",
        max_span=7.0, sdl=3.0, ll=2.5, beam_requirements="none", unit="metric",
        carbon_per_m2=50.0, overall_depth=0.25, pass_overall=True,
        needs_secondary_beam=False, material_family="concrete",
        demand_span_m=6.6, demand_factored_load_kpa=8.5, demand_trib_width_m=6.6, demand_storeys=5,
    )
    defaults.update(overrides)
    return pd.DataFrame([defaults])


def _minimal_columns(**overrides) -> pd.DataFrame:
    defaults = dict(
        system_variant="col_a1", system_family="col_a", unit="metric",
        material_family="concrete", carbon_per_m2=20.0, pass_overall=True,
        axial_capacity=99999.0, maximum_story_count=20,
        concrete_volume=0.16, rebar_volume=0.003,
    )
    defaults.update(overrides)
    return pd.DataFrame([defaults])


def _minimal_beams(**overrides) -> pd.DataFrame:
    defaults = dict(
        system_variant="beam_a1", system_family="beam_a", unit="metric",
        material_family="concrete", carbon_per_m2=15.0, pass_overall=True,
        pass_overall_secondary=True,
        max_span=9.0, moment_capacity=9999.0, shear_capacity=9999.0, beam_depth=0.6,
        steel_volume=0.0, concrete_volume=0.09, rebar_volume=0.003, timber_volume=0.0, pt_volume=0.0,
    )
    defaults.update(overrides)
    return pd.DataFrame([defaults])


# ---------------------------------------------------------------------------
# YAML/CLI resolution -- basic plumbing, kept because it's cheap and used by
# every other test in this file (CLI overriding YAML entirely, not merging).
# ---------------------------------------------------------------------------

class TestResolveSystemFilters:
    def test_yaml_only(self):
        cf = ControlFile({"SYSTEM_FILTERS": {"FLOOR_FAMILIES": ["fam_a", "fam_b"]}})
        resolved = _resolve_system_filters(cf, _make_args())
        assert resolved["floor_families"] == ["fam_a", "fam_b"]

    def test_cli_overrides_yaml_entirely(self):
        cf = ControlFile({"SYSTEM_FILTERS": {"FLOOR_FAMILIES": ["fam_a", "fam_b"]}})
        resolved = _resolve_system_filters(cf, _make_args(floor_family=["fam_c"]))
        assert resolved["floor_families"] == ["fam_c"]

    def test_absent_means_no_restriction(self):
        cf = ControlFile({})
        resolved = _resolve_system_filters(cf, _make_args())
        assert all(v == [] for v in resolved.values())


# ---------------------------------------------------------------------------
# 1. No-filter control preserves all catalog rows before engineering checks
# ---------------------------------------------------------------------------

class TestNoFilterPreservesFullCatalog:
    def test_absent_system_filters_all_components_pass_through_unchanged(self, tmp_path, monkeypatch):
        fixtures = {
            "floor": _catalog(["fam_a", "fam_b"], ["fam_a_1", "fam_b_1"]),
            "beam": _catalog(["beam_a", "beam_b"], ["beam_a_1", "beam_b_1"]),
            "column": _catalog(["col_a"], ["col_a_1"]),
            "lateral": _catalog(["lat_a"], ["lat_a_1"]),
        }

        def fake_load_component_catalog(*, canonical_dir, component, unit_filter):
            return fixtures[component]

        def fake_pass_flags(catalog, component, cf, comp_span_values, required_loads, **kwargs):
            return catalog

        def fake_evaluate_component_carbon(catalog, materials_df, **kwargs):
            out = catalog.copy()
            out["carbon_total_kgCO2"] = 1.0
            return out, pd.DataFrame()

        monkeypatch.setattr(run_edca, "_load_component_catalog", fake_load_component_catalog)
        monkeypatch.setattr(run_edca, "_component_pass_flags", fake_pass_flags)
        monkeypatch.setattr(run_edca, "_evaluate_component_carbon", fake_evaluate_component_carbon)

        cf = ControlFile({})  # no SYSTEM_FILTERS block at all -- Mode A
        evaluate_and_write_component_catalogs(
            canonical_dir=tmp_path, out_dir=tmp_path / "out", unit_filter=None, cf=cf,
            span_values=[6.0], required_loads={}, materials_df=pd.DataFrame(), logger=run_edca.logger,
            system_filters=None,
        )

        for component, fixture in fixtures.items():
            written = pd.read_csv(tmp_path / "out" / "components" / component / f"candidates_{component}.csv")
            assert len(written) == len(fixture), f"{component}: Mode A must preserve every catalog row"
            assert set(written["system_family"]) == set(fixture["system_family"]), (
                f"{component}: Mode A must not drop any family before engineering checks"
            )


# ---------------------------------------------------------------------------
# 2. Filtered family-only control evaluates only that family
# ---------------------------------------------------------------------------

class TestFilteredFamilyOnlyEvaluatesRequestedFamily:
    def test_pass_flags_only_see_the_requested_family(self, tmp_path, monkeypatch):
        """Filtering happens before candidate generation: code checks never
        see the unrequested family, and it never reaches the output."""
        fixtures = {
            "floor": pd.concat([
                _catalog(["fam_a"] * 3, [f"fam_a_{i}" for i in range(3)]),
                _catalog(["fam_b"] * 2, [f"fam_b_{i}" for i in range(2)]),
            ], ignore_index=True),
            "beam": _catalog(["beam_a"], ["beam_a_1"]),
            "column": _catalog(["col_a"], ["col_a_1"]),
            "lateral": _catalog(["lat_a"], ["lat_a_1"]),
        }
        seen_lengths: dict[str, int] = {}

        def fake_load_component_catalog(*, canonical_dir, component, unit_filter):
            return fixtures[component]

        def fake_pass_flags(catalog, component, cf, comp_span_values, required_loads, **kwargs):
            seen_lengths[component] = len(catalog)
            return catalog

        def fake_evaluate_component_carbon(catalog, materials_df, **kwargs):
            out = catalog.copy()
            out["carbon_total_kgCO2"] = 1.0
            return out, pd.DataFrame()

        monkeypatch.setattr(run_edca, "_load_component_catalog", fake_load_component_catalog)
        monkeypatch.setattr(run_edca, "_component_pass_flags", fake_pass_flags)
        monkeypatch.setattr(run_edca, "_evaluate_component_carbon", fake_evaluate_component_carbon)

        cf = ControlFile({})
        evaluate_and_write_component_catalogs(
            canonical_dir=tmp_path, out_dir=tmp_path / "out", unit_filter=None, cf=cf,
            span_values=[6.0], required_loads={}, materials_df=pd.DataFrame(), logger=run_edca.logger,
            system_filters={
                "floor_families": ["fam_a"], "floor_variants": [],
                "primary_beam_families": [], "primary_beam_variants": [],
                "secondary_beam_families": [], "secondary_beam_variants": [],
                "column_families": [], "column_variants": [],
                "lateral_families": [], "lateral_variants": [],
            },
        )

        assert seen_lengths["floor"] == 3, "only fam_a's rows must reach code checks"
        written = pd.read_csv(tmp_path / "out" / "components" / "floor" / "candidates_floor.csv")
        assert set(written["system_family"]) == {"fam_a"}, "fam_b must never appear in filtered output"

    def test_unrequested_cheaper_family_excluded_from_assembly_output(self):
        """Even when an unrequested family is objectively cheaper, it must
        never appear as a substitute winner in a filtered run."""
        floors = pd.concat([
            _minimal_floors(system_variant="a_1", system_family="fam_a", carbon_per_m2=50.0),
            _minimal_floors(system_variant="b_1", system_family="fam_b", carbon_per_m2=1.0,  # cheaper!
                             floor_category="timber", category="timber", material_family="timber"),
        ], ignore_index=True)
        filtered_floors = floors[floors["system_family"] == "fam_a"].copy()
        columns = _minimal_columns()
        result = build_assembly_rankings(
            filtered_floors, None, columns, None, total_gfa_m2=5000.0, passing_only=True,
        )
        assert not result.empty
        assert set(result["floor_family"].dropna()) == {"fam_a"}


# ---------------------------------------------------------------------------
# 2b. Higher-level material/category/type filters -- the normal
# quick-diagnostic interface. Same underlying mechanism as exact
# family/variant filtering (union within a field, AND across fields, no
# fallback), applied to material_family/category/type instead of exact IDs.
# ---------------------------------------------------------------------------

class TestHigherLevelMaterialCategoryTypeFilters:
    def _floor_catalog(self) -> pd.DataFrame:
        return _typed_catalog([
            {"system_family": "clt_fam", "system_variant": "clt_1",
             "material_family": "timber", "category": "timber", "type": "clt_floor"},
            {"system_family": "vlt_fam", "system_variant": "vlt_1",
             "material_family": "timber", "category": "timber", "type": "vlt_floor_panel"},
            {"system_family": "waffle_fam", "system_variant": "waffle_1",
             "material_family": "concrete", "category": "cast_in_place", "type": "waffle_slab"},
            {"system_family": "pt_fam", "system_variant": "pt_1",
             "material_family": "concrete", "category": "cast_in_place", "type": "pt_slab"},
        ])

    def test_material_family_matches_every_family_in_the_bucket(self, tmp_path):
        """--floor-material-family timber must include ALL timber families
        (clt_fam and vlt_fam), not one exact family ID, and exclude waffle/PT."""
        out = _apply_family_variant_filter(
            self._floor_catalog(), material_families=["timber"], role="floor", logger=run_edca.logger,
        )
        assert set(out["system_family"]) == {"clt_fam", "vlt_fam"}

    def test_category_and_type_combine_with_and(self):
        """material_family + type together must AND: concrete AND pt_slab
        excludes the concrete waffle slab and the timber families."""
        out = _apply_family_variant_filter(
            self._floor_catalog(), material_families=["concrete"], types=["pt_slab"],
            role="floor", logger=run_edca.logger,
        )
        assert set(out["system_family"]) == {"pt_fam"}

    def test_unknown_material_family_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="not found in catalog"):
            _apply_family_variant_filter(
                self._floor_catalog(), material_families=["masonry"], role="floor", logger=run_edca.logger,
            )

    def test_primary_and_secondary_beam_material_family_stay_independent(self):
        """A material_family restriction on primary beams must not leak into
        the secondary-beam pool, and vice versa -- same guarantee as exact
        family/variant filtering, extended to the higher-level fields."""
        beams = _typed_catalog([
            {"system_family": "steel_fam", "system_variant": "steel_1", "material_family": "steel", "category": "steel_section", "type": "w_shape"},
            {"system_family": "timber_fam", "system_variant": "timber_1", "material_family": "timber", "category": "engineered_timber", "type": "glulam"},
        ])
        out = _narrow_beam_catalog_for_roles(
            beams,
            primary_criteria=build_criteria({"primary_beam_material_families": ["steel"]}, "primary_beam"),
            secondary_criteria=build_criteria({"secondary_beam_material_families": ["timber"]}, "secondary_beam"),
            logger=run_edca.logger,
        )
        assert set(out["material_family"]) == {"steel", "timber"}, "union narrowing must keep both roles' rows"


# ---------------------------------------------------------------------------
# 3. Missing requested family raises ConfigurationError
# ---------------------------------------------------------------------------

class TestMissingFamilyRaisesConfigurationError:
    def test_family_not_in_catalog_raises(self):
        df = _catalog(["a", "b"], ["a_1", "b_1"])
        with pytest.raises(ConfigurationError, match="not found in catalog"):
            _apply_family_variant_filter(df, families=["nonexistent"], variants=[], role="floor", logger=run_edca.logger)

    def test_never_falls_back_to_another_family(self):
        df = _catalog(["a", "b"], ["a_1", "b_1"])
        with pytest.raises(ConfigurationError):
            _apply_family_variant_filter(df, families=["c"], variants=[], role="floor", logger=run_edca.logger)
        assert set(df["system_family"]) == {"a", "b"}, "the catalog itself must be untouched by the failed attempt"

    def test_family_and_variant_from_different_rows_raises(self):
        """Regression guard for a real production defect: a requested family
        and a requested variant that both individually exist in the catalog,
        but never co-occur on the same row, must raise -- not silently
        return 0 rows and let a beam-requiring floor fall through to an
        unrestricted, unrelated (e.g. waffle-slab) typology."""
        df = _catalog(["fam_a", "fam_a", "fam_b"], ["fam_a_1", "fam_a_2", "fam_b_1"])
        with pytest.raises(ConfigurationError, match="matched 0 rows once combined"):
            _apply_family_variant_filter(
                df, families=["fam_a"], variants=["fam_b_1"], role="floor", logger=run_edca.logger,
            )

    def test_main_does_not_swallow_configuration_error(self, tmp_path, monkeypatch):
        """The generic exception handler around component-catalog evaluation
        in main() must not hide a SYSTEM_FILTERS configuration error."""
        control = tmp_path / "control.yaml"
        control.write_text(
            "\n".join([
                "PROJECT_NAME: bad filter test",
                "UNIT: metric",
                "CODE_STANDARD: Eurocode",
                "NUM_FLOORS: 1",
                "FLOOR_PLATE:",
                "  area_per_floor: 100",
                "FLOOR_TO_FLOOR_HEIGHT: 3.0",
                "SPAN:",
                "  min: 6.0",
                "  max: 6.0",
                "  step: 1.0",
                "SYSTEM_FILTERS:",
                "  FLOOR_FAMILIES: [\"does_not_exist_anywhere\"]",
            ])
        )

        def fake_load_component_catalog(*, canonical_dir, component, unit_filter):
            return pd.DataFrame({"system_family": ["fam_a"], "system_variant": ["fam_a_1"]})

        monkeypatch.setattr(run_edca, "_load_component_catalog", fake_load_component_catalog)
        monkeypatch.setattr(run_edca.spans_mod, "run_span_sweep", lambda **kwargs: pd.DataFrame())

        with pytest.raises(ConfigurationError):
            run_edca.main([
                "--control", str(control),
                "--systems",
                "inputs/canonical/floor_variants.csv",
                "inputs/canonical/beam_variants.csv",
                "inputs/canonical/column_variants.csv",
                "inputs/canonical/lateral_variants.csv",
                "--materials", "inputs/canonical/materials.csv",
                "--occupancies", "inputs/canonical/occupancies.csv",
                "--out", str(tmp_path / "out"),
                "--no-sweep",
            ])


# ---------------------------------------------------------------------------
# 4. Structurally infeasible requested families -> zero eligible, no
#    substitution, no ConfigurationError (the family exists; it just can't
#    pass engineering checks for this project).
# ---------------------------------------------------------------------------

class TestStructurallyInfeasibleFamilyYieldsZeroEligibleWithoutSubstitution:
    def test_all_rows_fail_pass_overall_yields_zero_eligible_not_an_error(self):
        floors = _minimal_floors(pass_overall=False)  # family exists, fails code checks
        columns = _minimal_columns()
        result = build_assembly_rankings(
            floors, None, columns, None, total_gfa_m2=5000.0, passing_only=True,
        )
        # No exception raised getting here is itself part of the assertion.
        assert result.empty

    def test_beam_required_but_none_passes_marks_incomplete_not_substituted(self):
        floors = _minimal_floors(beam_requirements="primary", needs_secondary_beam=False)
        columns = _minimal_columns()
        beams = _minimal_beams(pass_overall=False)  # exists, fails code checks
        result = build_assembly_rankings(
            floors, beams, columns, None, total_gfa_m2=5000.0, passing_only=True,
        )
        if not result.empty:
            eligible = result[result.get("eligible_for_ranking", False) == True]  # noqa: E712
            assert eligible.empty
            incomplete = result[result.get("assembly_complete", True) == False]  # noqa: E712
            if not incomplete.empty:
                assert (incomplete["assembly_rejection_reason"] != "").all()


# ---------------------------------------------------------------------------
# 5. Column-labeled rows cannot be selected as beams
#
# Regression guard for a real production defect: the canonical beam catalog
# includes column-section products (e.g. manufacturer GLT/LVL column
# billets) alongside true beam products. Every single beam_role=="column"
# row in the catalog has can_be_primary=True AND can_be_secondary=True -- a
# uniform pattern found nowhere else (every other beam_role has a
# meaningful True/False split) -- and a real production run selected a
# literal "..._column_..." product as a "secondary beam" as a direct
# result. _exclude_column_labeled_rows overrides the (buggy) flags for
# beam_role=="column" rows.
# ---------------------------------------------------------------------------

class TestColumnLabeledRowsNeverSelectedAsBeams:
    def test_column_role_rows_excluded(self):
        df = pd.DataFrame({
            "system_family": ["col_billet", "real_beam"],
            "system_variant": ["col_billet_1", "real_beam_1"],
            "beam_role": ["column", "beam"],
        })
        out = _exclude_column_labeled_rows(df)
        assert out["system_variant"].tolist() == ["real_beam_1"]

    def test_no_beam_role_column_passthrough(self):
        df = pd.DataFrame({"system_family": ["a"], "system_variant": ["a_1"]})
        assert _exclude_column_labeled_rows(df) is df

    def test_case_insensitive_and_whitespace_tolerant(self):
        df = pd.DataFrame({
            "system_variant": ["x_1", "y_1"],
            "beam_role": [" Column ", "beam"],
        })
        out = _exclude_column_labeled_rows(df)
        assert out["system_variant"].tolist() == ["y_1"]

    def test_column_labeled_row_never_wins_secondary_beam_selection(self):
        """End-to-end guard: a column-section product with can_be_secondary=
        True but beam_role=="column" must never be selected as a secondary
        beam even though the catalog flag alone would allow it."""
        floors = _minimal_floors(
            beam_requirements="secondary", needs_secondary_beam=False,
            floor_type="clt_floor", floor_category="timber", category="timber",
            material_family="timber",
        )
        columns = _minimal_columns(material_family="timber")
        beams = pd.DataFrame([
            {
                "system_variant": "column_billet_masquerading_as_beam",
                "system_family": "column_billet_masquerading_as_beam_fam",
                "unit": "metric", "material_family": "timber",
                "carbon_per_m2": 1.0,  # artificially cheapest -- would win if not excluded
                "pass_overall": True, "pass_overall_secondary": True,
                "max_span": 20.0, "moment_capacity": 99999.0, "shear_capacity": 99999.0,
                "beam_depth": 0.5, "steel_volume": 0.0, "concrete_volume": 0.0,
                "rebar_volume": 0.0, "timber_volume": 0.02, "pt_volume": 0.0,
                "beam_role": "column", "can_be_primary": True, "can_be_secondary": True,
            },
            {
                "system_variant": "genuine_timber_beam",
                "system_family": "genuine_timber_beam_fam",
                "unit": "metric", "material_family": "timber",
                "carbon_per_m2": 15.0,
                "pass_overall": True, "pass_overall_secondary": True,
                "max_span": 20.0, "moment_capacity": 9999.0, "shear_capacity": 9999.0,
                "beam_depth": 0.4, "steel_volume": 0.0, "concrete_volume": 0.0,
                "rebar_volume": 0.0, "timber_volume": 0.01, "pt_volume": 0.0,
                "beam_role": "beam", "can_be_primary": True, "can_be_secondary": True,
            },
        ])
        result = build_assembly_rankings(
            floors, beams, columns, None, total_gfa_m2=5000.0, passing_only=True,
        )
        assert not result.empty
        row = result.iloc[0]
        assert row.get("secondary_beam_family") != "column_billet_masquerading_as_beam_fam"
        assert row.get("secondary_beam_family") == "genuine_timber_beam_fam"


# ---------------------------------------------------------------------------
# 6. Filtered and unfiltered evaluation of the same retained assembly give
#    the same engineering result -- filtering must only reduce computation,
#    never change a computed value.
# ---------------------------------------------------------------------------

class TestFilteredMatchesUnfilteredEngineeringResult:
    def test_surviving_family_quantities_identical(self):
        floors_unfiltered = pd.concat([
            _minimal_floors(system_variant="floor_a1", system_family="floor_a", carbon_per_m2=50.0),
            _minimal_floors(system_variant="floor_b1", system_family="floor_b", carbon_per_m2=30.0,
                             floor_category="timber", category="timber", material_family="timber"),
        ], ignore_index=True)
        columns = _minimal_columns()

        result_unfiltered = build_assembly_rankings(
            floors_unfiltered, None, columns, None, total_gfa_m2=5000.0, passing_only=False,
        )
        floors_filtered = floors_unfiltered[floors_unfiltered["system_family"] == "floor_a"].copy()
        result_filtered = build_assembly_rankings(
            floors_filtered, None, columns, None, total_gfa_m2=5000.0, passing_only=False,
        )

        row_unfiltered = result_unfiltered[result_unfiltered["floor_family"] == "floor_a"].iloc[0]
        row_filtered = result_filtered[result_filtered["floor_family"] == "floor_a"].iloc[0]

        for col in ["total_embodied_carbon_per_m2", "floor_overall_depth", "assembly_complete", "eligible_for_ranking"]:
            a, b = row_unfiltered[col], row_filtered[col]
            assert (a == b) or (pd.isna(a) and pd.isna(b)), (
                f"{col} differs between filtered and unfiltered runs for the surviving family"
            )

        assert "floor_b" not in set(result_filtered["floor_family"])
        assert "floor_b" in set(result_unfiltered["floor_family"])


# ---------------------------------------------------------------------------
# --no-plots / --summary-only -- a separate subsystem, unrelated to family
# filtering, kept because it's cheap and mocked (no real-catalog work).
# ---------------------------------------------------------------------------

def _fake_component_catalogs_factory(tmp_path: Path):
    def fake_evaluate_and_write_component_catalogs(**kwargs):
        out_dir = kwargs["out_dir"]
        comp_root = out_dir / "components"
        floors = _minimal_floors()
        columns = _minimal_columns()
        for name, df in {
            "floor": floors,
            "beam": _minimal_columns().iloc[0:0],
            "column": columns,
            "lateral": pd.DataFrame(columns=["system_variant", "system_family", "carbon_per_m2", "pass_overall"]),
        }.items():
            d = comp_root / name
            d.mkdir(parents=True, exist_ok=True)
            df.to_csv(d / "summary_ranked_all.csv", index=False)
        return pd.DataFrame()

    return fake_evaluate_and_write_component_catalogs


def _fake_build_assembly_rankings(*args, **kwargs):
    return pd.DataFrame([{
        "rank_carbon": 1,
        "structural_class": "Test Assembly",
        "assembly_family": "test_family",
        "floor_family": "floor_family", "floor_variant": "floor_variant",
        "beam_family": "", "beam_variant": "",
        "secondary_beam_family": "", "secondary_beam_variant": "",
        "column_family": "column_family", "column_variant": "column_variant",
        "assembly_complete": True, "eligible_for_ranking": True,
        "assembly_rejection_reason": "",
        "total_embodied_carbon_per_m2": 10.0,
        "floor_component_status": "selected", "beam_component_status": "not_required",
        "sec_beam_component_status": "not_required", "column_component_status": "selected",
        "lateral_component_status": "not_required",
        "floor_concrete_material_id": "C30", "floor_concrete_mass_per_m2": 100.0,
        "floor_concrete_volume_per_m2": 0.04,
        "column_concrete_material_id": "C40", "column_concrete_mass_per_m2": 25.0,
        "column_concrete_volume_per_m2": 0.01,
    }])


def _write_control(tmp_path: Path, extra_lines: list[str] | None = None) -> Path:
    control = tmp_path / "control.yaml"
    lines = [
        "PROJECT_NAME: no-plots test",
        "UNIT: metric",
        "CODE_STANDARD: Eurocode",
        "NUM_FLOORS: 1",
        "FLOOR_PLATE:",
        "  area_per_floor: 100",
        "FLOOR_TO_FLOOR_HEIGHT: 3.0",
        "SPAN:",
        "  min: 6.0",
        "  max: 6.0",
        "  step: 1.0",
    ]
    lines.extend(extra_lines or [])
    control.write_text("\n".join(lines))
    return control


def _run_main_with_mocks(tmp_path, monkeypatch, extra_cli: list[str]) -> Path:
    control = _write_control(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(run_edca, "evaluate_and_write_component_catalogs", _fake_component_catalogs_factory(tmp_path))
    monkeypatch.setattr(run_edca.spans_mod, "run_span_sweep", lambda **kwargs: pd.DataFrame())
    monkeypatch.setattr(assembly_summary_mod, "build_assembly_rankings", _fake_build_assembly_rankings)

    run_edca.main([
        "--control", str(control),
        "--systems",
        "inputs/canonical/floor_variants.csv",
        "inputs/canonical/beam_variants.csv",
        "inputs/canonical/column_variants.csv",
        "inputs/canonical/lateral_variants.csv",
        "--materials", "inputs/canonical/materials.csv",
        "--occupancies", "inputs/canonical/occupancies.csv",
        "--out", str(out_dir),
        "--no-sweep",
        *extra_cli,
    ])
    return out_dir


class TestNoPlotsAndSummaryOnly:
    def test_no_plots_creates_no_visualization_files(self, tmp_path, monkeypatch):
        out_dir = _run_main_with_mocks(tmp_path, monkeypatch, ["--no-plots"])
        viz_files = list(out_dir.rglob("*.png")) + list(out_dir.rglob("*.svg")) + list(out_dir.rglob("*.pdf")) + list(out_dir.rglob("*.html"))
        assert viz_files == [], f"--no-plots must create no figure files, found: {viz_files}"
        assert (out_dir / "summary_assemblies_ranked.csv").exists()
        assert (out_dir / "summary_assemblies_ranked_mass.csv").exists()

    def test_summary_only_preserves_both_ranked_summary_csvs(self, tmp_path, monkeypatch):
        out_dir = _run_main_with_mocks(tmp_path, monkeypatch, ["--summary-only"])
        assert (out_dir / "summary_assemblies_ranked.csv").exists()
        assert (out_dir / "summary_assemblies_ranked_mass.csv").exists()
        mass = pd.read_csv(out_dir / "summary_assemblies_ranked_mass.csv")
        assert len(mass) == 1

    def test_summary_only_skips_reporting(self, tmp_path, monkeypatch):
        called = {"n": 0}

        def fake_write_edca_reports(*args, **kwargs):
            called["n"] += 1
            raise AssertionError("write_edca_reports must not run under --summary-only")

        monkeypatch.setattr(run_edca.reporting_mod, "write_edca_reports", fake_write_edca_reports)
        _run_main_with_mocks(tmp_path, monkeypatch, ["--summary-only"])
        assert called["n"] == 0


# ---------------------------------------------------------------------------
# assembly_full_sweep.csv -- a diagnostic export, not canonical validation
# evidence. One smoke test only: it must run without error, tag rows with
# the variant identities it evaluated, and never crash the pipeline.
# ---------------------------------------------------------------------------

class TestFullAssemblySweepDiagnostic:
    def test_runs_and_tags_rows_with_evaluated_variants(self):
        floors = pd.concat([
            _minimal_floors(system_variant="floor_1", system_family="fam", beam_requirements="none"),
            _minimal_floors(system_variant="floor_2", system_family="fam", beam_requirements="none"),
        ], ignore_index=True)
        columns = _minimal_columns()
        sweep = build_full_assembly_sweep(
            floors, None, columns, None, total_gfa_m2=5000.0, passing_only=True,
        )
        assert not sweep.empty
        assert set(sweep["sweep_floor_variant"]) == {"floor_1", "floor_2"}

    def test_refuses_scope_larger_than_cap_instead_of_running_for_hours(self):
        """Regression guard for a real production incident: a broad, entirely
        reasonable "quick diagnostic" filter (e.g. --floor-material-family
        concrete, which matches 14,532 raw floor variants in the real
        catalog) combined with hundreds of passing beam variants turned one
        filtered run into hundreds of thousands of build_assembly_rankings
        calls and ran for hours. This must refuse loudly and immediately
        instead of silently grinding -- summary_assemblies_ranked.csv (the
        primary Mode B output) does not depend on this function at all."""
        floors = pd.concat([
            _minimal_floors(system_variant=f"floor_{i}", system_family="fam", beam_requirements="primary")
            for i in range(60)
        ], ignore_index=True)
        beams = pd.concat([
            _minimal_beams(system_variant=f"beam_{i}", system_family="beam_fam")
            for i in range(60)
        ], ignore_index=True)  # 60 x 60 = 3600 > cap
        columns = _minimal_columns()
        with pytest.raises(ValueError, match="too large to sweep exhaustively"):
            build_full_assembly_sweep(
                floors, beams, columns, None, total_gfa_m2=5000.0, passing_only=True,
            )

    def test_cli_never_runs_the_sweep_without_explicit_full_sweep_flag(self, tmp_path, monkeypatch):
        """The regression: main() must not invoke build_full_assembly_sweep
        merely because SYSTEM_FILTERS is active -- only when --full-sweep is
        explicitly passed."""
        called = {"n": 0}

        def fake_full_sweep(*args, **kwargs):
            called["n"] += 1
            return pd.DataFrame()

        monkeypatch.setattr(assembly_summary_mod, "build_full_assembly_sweep", fake_full_sweep)
        _run_main_with_mocks(tmp_path, monkeypatch, ["--floor-family", "floor_family"])
        assert called["n"] == 0, "the sweep must not run without --full-sweep, even with SYSTEM_FILTERS active"
