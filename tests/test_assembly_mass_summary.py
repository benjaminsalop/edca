from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from edca_code.scripts.core.assembly_mass_summary import (
    SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA,
    build_assembly_mass_summary,
    validate_ranked_mass_schema,
    write_assembly_mass_summary,
)


def _assembly_rows() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "rank_carbon": 1,
            "structural_class": "Complete Assembly",
            "assembly_family": "complete_family",
            "floor_family": "floor_fam",
            "floor_variant": "floor_v1",
            "beam_family": "beam_fam",
            "beam_variant": "beam_v1",
            "secondary_beam_family": "sec_fam",
            "secondary_beam_variant": "sec_v1",
            "column_family": "column_fam",
            "column_variant": "column_v1",
            "lateral_family": "lateral_fam",
            "lateral_variant": "lateral_v1",
            "requested_code": "EC",
            "selected_code": "EC2",
            "assembly_complete": True,
            "eligible_for_ranking": True,
            "assembly_rejection_reason": "",
            "total_embodied_carbon_per_m2": 42.0,
            "floor_component_status": "selected",
            "beam_component_status": "selected",
            "sec_beam_component_status": "selected",
            "column_component_status": "selected",
            "lateral_component_status": "not_required",
            "floor_concrete_material_id": "C30",
            "floor_rebar_material_id": "B500",
            "floor_screed_material_id": "screed",
            "beam_structural_steel_material_id": "S355",
            "sec_beam_timber_material_id": "glulam",
            "column_concrete_material_id": "C40",
            "floor_concrete_mass_per_m2": 100.0,
            "floor_concrete_volume_per_m2": 0.04,
            "floor_rebar_mass_per_m2": 5.0,
            "floor_rebar_volume_per_m2": 0.0006,
            "floor_screed_mass_per_m2": 10.0,
            "floor_screed_volume_per_m2": 0.005,
            "beam_structural_steel_mass_per_m2": 20.0,
            "beam_structural_steel_volume_per_m2": 0.0025,
            "sec_beam_timber_mass_per_m2": 7.0,
            "sec_beam_timber_volume_per_m2": 0.012,
            "column_concrete_mass_per_m2": 30.0,
            "column_concrete_volume_per_m2": 0.012,
        },
        {
            "rank_carbon": np.nan,
            "structural_class": "Incomplete Assembly",
            "assembly_family": "failed_family",
            "floor_family": "floor_fam",
            "floor_variant": "floor_v2",
            "beam_family": "beam_fam",
            "beam_variant": "beam_v2",
            "secondary_beam_family": "",
            "secondary_beam_variant": "",
            "column_family": "column_fam",
            "column_variant": "column_v2",
            "lateral_family": "",
            "lateral_variant": "",
            "requested_code": "EC",
            "selected_code": "",
            "assembly_complete": False,
            "eligible_for_ranking": False,
            "assembly_rejection_reason": "sec_beam:secondary_spacing_unverified",
            "total_embodied_carbon_per_m2": np.nan,
            "floor_component_status": "selected",
            "beam_component_status": "selected",
            "sec_beam_component_status": "secondary_spacing_unverified",
            "column_component_status": "selected",
            "lateral_component_status": "not_required",
            "floor_concrete_material_id": "C30",
            "beam_structural_steel_material_id": "S355",
            "sec_beam_structural_steel_material_id": "S355",
            "column_concrete_material_id": "C40",
            "floor_concrete_mass_per_m2": 100.0,
            "floor_concrete_volume_per_m2": 0.04,
            "beam_structural_steel_mass_per_m2": 20.0,
            "beam_structural_steel_volume_per_m2": 0.0025,
            "sec_beam_structural_steel_mass_per_m2": np.nan,
            "sec_beam_structural_steel_volume_per_m2": np.nan,
            "column_concrete_mass_per_m2": 30.0,
            "column_concrete_volume_per_m2": 0.012,
        },
    ])


def test_mass_summary_preserves_rows_and_identifiers() -> None:
    asm = _assembly_rows()
    mass = build_assembly_mass_summary(asm, total_gfa_m2=1000.0, case_id="case_a")

    assert len(mass) == len(asm)
    assert mass["assembly_id"].tolist() == asm.index.tolist()
    assert mass["structural_class"].tolist() == asm["structural_class"].tolist()
    assert mass["rank"].tolist()[0] == asm["rank_carbon"].tolist()[0]
    assert mass["rank_carbon"].tolist()[0] == asm["rank_carbon"].tolist()[0]
    assert mass["case_id"].tolist() == ["case_a", "case_a"]
    assert mass["normalization_area_m2"].tolist() == [1000.0, 1000.0]


def test_mass_summary_component_and_material_aggregates_match() -> None:
    mass = build_assembly_mass_summary(_assembly_rows(), total_gfa_m2=1000.0)
    row = mass.iloc[0]

    assert row["floor_concrete_mass_kg"] == 100000.0
    assert row["primary_beam_steel_mass_kg"] == 20000.0
    assert row["secondary_beam_timber_volume_m3"] == 12.0
    assert row["lateral_concrete_mass_kg"] == 0.0

    assert row["concrete_mass_kg"] == row["floor_concrete_mass_kg"] + row["column_concrete_mass_kg"]
    assert row["steel_mass_kg"] == row["primary_beam_steel_mass_kg"]
    assert row["rebar_mass_kg"] == row["floor_rebar_mass_kg"]
    assert row["screed_volume_m3"] == row["floor_screed_volume_m3"]
    assert row["timber_volume_m3"] == row["secondary_beam_timber_volume_m3"]

    material_mass = sum(row[f"{m}_mass_kg"] for m in ["concrete", "rebar", "screed", "steel", "timber", "pt"])
    material_volume = sum(row[f"{m}_volume_m3"] for m in ["concrete", "rebar", "screed", "steel", "timber", "pt"])
    assert row["total_material_mass_kg"] == material_mass
    assert row["total_material_volume_m3"] == material_volume


def test_mass_summary_absolute_units_are_named_consistently() -> None:
    """Absolute mass/volume columns (not the frozen schema's _per_m2 rate
    passthroughs, which are a different unit family by contract) always end
    in _kg / _m3."""
    mass = build_assembly_mass_summary(_assembly_rows(), total_gfa_m2=1000.0)
    mass_cols = [c for c in mass.columns if "_mass_" in c and "_per_m2" not in c]
    volume_cols = [c for c in mass.columns if "_volume_" in c and "_per_m2" not in c]

    assert mass_cols
    assert volume_cols
    assert all(c.endswith("_kg") for c in mass_cols)
    assert all(c.endswith("_m3") for c in volume_cols)


def test_mass_summary_schema_has_joinable_ids_and_component_statuses() -> None:
    mass = build_assembly_mass_summary(_assembly_rows(), total_gfa_m2=1000.0, case_id="case_a")

    for col in ["case_id", "assembly_id", "rank", "rank_carbon", "structural_class"]:
        assert col in mass.columns
    for col in [
        "floor_component_status",
        "primary_beam_component_status",
        "secondary_beam_component_status",
        "column_component_status",
        "lateral_component_status",
    ]:
        assert col in mass.columns

    assert mass.loc[0, "assembly_id"] == 0
    assert mass.loc[0, "case_id"] == "case_a"


def test_written_bom_excludes_incomplete_assemblies(tmp_path) -> None:
    path = tmp_path / "assembly_mass.csv"
    written = write_assembly_mass_summary(
        _assembly_rows(), path, total_gfa_m2=1000.0, case_id="case_a"
    )

    assert written["assembly_complete"].tolist() == [True]
    assert written["assembly_id"].tolist() == [0]
    assert len(pd.read_csv(path)) == 1


def test_rebar_is_not_double_counted_as_structural_steel() -> None:
    mass = build_assembly_mass_summary(_assembly_rows(), total_gfa_m2=1000.0)
    row = mass.iloc[0]

    assert row["steel_mass_kg"] == row["primary_beam_steel_mass_kg"]
    assert row["rebar_mass_kg"] == row["floor_rebar_mass_kg"]
    assert row["total_material_mass_kg"] == (
        row["concrete_mass_kg"]
        + row["rebar_mass_kg"]
        + row["screed_mass_kg"]
        + row["steel_mass_kg"]
        + row["timber_mass_kg"]
        + row["pt_mass_kg"]
    )


def test_component_status_precedes_its_own_quantity_block() -> None:
    """Frozen-schema contract: each component's *_component_status column
    sits immediately before that component's own mass/volume block (e.g.
    floor_component_status directly precedes floor_concrete_mass_kg) --
    not appended after the whole BOM. See SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA."""
    mass = build_assembly_mass_summary(_assembly_rows().iloc[[0]], total_gfa_m2=1000.0)

    assert mass.columns.get_loc("floor_component_status") + 1 == mass.columns.get_loc("floor_concrete_mass_kg")
    assert mass.columns.get_loc("primary_beam_component_status") + 1 == mass.columns.get_loc("primary_beam_concrete_mass_kg")
    assert mass.columns.get_loc("secondary_beam_component_status") + 1 == mass.columns.get_loc("secondary_beam_concrete_mass_kg")
    assert mass.columns.get_loc("column_component_status") + 1 == mass.columns.get_loc("column_concrete_mass_kg")
    assert mass.columns.get_loc("lateral_component_status") + 1 == mass.columns.get_loc("lateral_concrete_mass_kg")


def test_bom_quantity_block_is_numeric_and_complete_rows_have_no_nulls() -> None:
    """Within floor_concrete_mass_kg..total_material_volume_m3, every column
    is numeric and non-null for a complete assembly -- except the
    *_component_status columns, which the frozen schema interleaves inside
    that span by design (status immediately precedes its own component's
    quantities) and are strings, not quantities."""
    mass = build_assembly_mass_summary(_assembly_rows().iloc[[0]], total_gfa_m2=1000.0)
    first = mass.columns.get_loc("floor_concrete_mass_kg")
    last = mass.columns.get_loc("total_material_volume_m3")
    bom = mass.iloc[:, first : last + 1]
    quantities = bom[[c for c in bom.columns if not c.endswith("_component_status")]]

    assert all(pd.api.types.is_numeric_dtype(quantities[col]) for col in quantities.columns)
    assert not quantities.isna().any().any()


def test_mass_summary_incomplete_failed_quantities_remain_nan() -> None:
    mass = build_assembly_mass_summary(_assembly_rows(), total_gfa_m2=1000.0)
    row = mass.iloc[1]

    assert math.isnan(row["secondary_beam_steel_mass_kg"])
    assert math.isnan(row["secondary_beam_steel_volume_m3"])
    assert math.isnan(row["steel_mass_kg"])
    assert math.isnan(row["total_material_mass_kg"])
    assert row["lateral_component_status"] == "not_required"
    assert row["lateral_concrete_mass_kg"] == 0.0


def test_pt_tendon_mass_survives_to_final_summary() -> None:
    """Regression guard for the PT-tendon propagation defect: a nonzero
    upstream pt_volume_per_m2 must never be dropped/nulled by the final
    assembly mass summary, and must be included in the complete BOM total."""
    asm = _assembly_rows()
    asm.loc[0, "floor_pt_material_id"] = "pt_strand"
    asm.loc[0, "floor_pt_mass_per_m2"] = 12.0
    asm.loc[0, "floor_pt_volume_per_m2"] = 0.0015

    mass = build_assembly_mass_summary(asm, total_gfa_m2=1000.0)
    row = mass.iloc[0]

    assert row["floor_pt_mass_kg"] == 12000.0
    assert not math.isnan(row["pt_mass_kg"])
    assert row["pt_mass_kg"] == 12000.0
    assert row["total_material_mass_kg"] == (
        row["concrete_mass_kg"] + row["rebar_mass_kg"] + row["screed_mass_kg"]
        + row["steel_mass_kg"] + row["timber_mass_kg"] + row["pt_mass_kg"]
    )


def test_write_mass_summary_creates_csv(tmp_path) -> None:
    out = tmp_path / "summary_assemblies_ranked_mass.csv"
    written = write_assembly_mass_summary(
        _assembly_rows(),
        out,
        total_gfa_m2=1000.0,
        case_id="run_a",
    )

    assert out.exists()
    loaded = pd.read_csv(out)
    assert len(loaded) == len(written)
    assert "total_material_mass_kg" in loaded.columns


# ---------------------------------------------------------------------------
# summary_assemblies_ranked_mass.csv schema contract
#
# The header is a frozen public interface (downstream workbooks reference it
# by name AND position). SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA is the single
# source of truth; these tests exercise both the writer (does the file on
# disk actually match) and the standalone validator (does it correctly
# detect every category of drift), rather than hardcoding a second copy of
# the 200-column list here.
# ---------------------------------------------------------------------------


def test_golden_header_matches_frozen_contract(tmp_path) -> None:
    path = tmp_path / "summary_assemblies_ranked_mass.csv"
    write_assembly_mass_summary(_assembly_rows(), path, total_gfa_m2=1000.0, case_id="case_a")

    assert list(pd.read_csv(path, nrows=0).columns) == SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA


def test_all_manifests_share_the_same_schema(tmp_path) -> None:
    """Different case_id / total_gfa_m2 / row counts must not change the header."""
    asm = _assembly_rows()
    headers = []
    for case_id, gfa in [("ucsb", 1802.32), ("warneford_9.0", 17070.0), ("kumar", 12120.0)]:
        path = tmp_path / f"{case_id}.csv"
        write_assembly_mass_summary(asm, path, total_gfa_m2=gfa, case_id=case_id)
        headers.append(list(pd.read_csv(path, nrows=0).columns))

    assert headers[0] == headers[1] == headers[2] == SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA


def test_all_blank_required_column_is_present_not_omitted() -> None:
    """No PT material id is set anywhere in the fixture -- the column must
    still appear, entirely NaN, not be dropped for being empty."""
    mass = build_assembly_mass_summary(_assembly_rows(), total_gfa_m2=1000.0)

    assert "column_pt_material_id" in mass.columns
    assert mass["column_pt_material_id"].isna().all()


def test_merge_order_does_not_affect_output_column_order() -> None:
    """Shuffling the *input* column order must not change the output order --
    the writer must not depend on dict/merge insertion order."""
    asm = _assembly_rows()
    shuffled = asm[list(reversed(asm.columns))]

    mass = build_assembly_mass_summary(shuffled, total_gfa_m2=1000.0, case_id="case_a")

    assert list(mass.columns) == SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA


def test_diagnostic_column_does_not_leak_into_release_file() -> None:
    asm = _assembly_rows()
    asm["some_new_diagnostic_field"] = "debug info"

    mass = build_assembly_mass_summary(asm, total_gfa_m2=1000.0, case_id="case_a")

    assert "some_new_diagnostic_field" not in mass.columns
    assert list(mass.columns) == SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA


def test_validate_schema_accepts_exact_match() -> None:
    validate_ranked_mass_schema(list(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA))


def test_validate_schema_rejects_missing_column() -> None:
    actual = [c for c in SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA if c != "lateral_rebar_mass_kg"]

    with pytest.raises(RuntimeError, match=r"Missing: \['lateral_rebar_mass_kg'\]"):
        validate_ranked_mass_schema(actual)


def test_validate_schema_rejects_extra_column() -> None:
    actual = list(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA) + ["some_new_diagnostic_field"]

    with pytest.raises(RuntimeError, match=r"Extra: \['some_new_diagnostic_field'\]"):
        validate_ranked_mass_schema(actual)


def test_validate_schema_rejects_swapped_columns() -> None:
    actual = list(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA)
    i, j = actual.index("floor_family"), actual.index("floor_variant")
    actual[i], actual[j] = actual[j], actual[i]

    with pytest.raises(RuntimeError, match="Misplaced"):
        validate_ranked_mass_schema(actual)


def test_validate_schema_rejects_renamed_column() -> None:
    actual = list(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA)
    actual[actual.index("lateral_variant")] = "lateral_variant_id"

    with pytest.raises(RuntimeError) as excinfo:
        validate_ranked_mass_schema(actual)
    # A rename shows up as one missing (old name) and one extra (new name),
    # not as a same-length no-op.
    assert "lateral_variant" in str(excinfo.value)
    assert "lateral_variant_id" in str(excinfo.value)


def test_validate_schema_rejects_all_blank_column_omission() -> None:
    """A writer that drops a column because every value happens to be blank
    must still fail the contract check -- blank is not a license to omit."""
    actual = [c for c in SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA if c != "column_pt_material_id"]

    with pytest.raises(RuntimeError, match=r"Missing: \['column_pt_material_id'\]"):
        validate_ranked_mass_schema(actual)


def test_schema_constant_has_no_duplicate_or_empty_names() -> None:
    assert len(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA) == len(set(SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA))
    assert all(isinstance(c, str) and c for c in SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA)
