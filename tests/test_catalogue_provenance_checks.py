from __future__ import annotations

import pandas as pd

from scripts.catalogue_provenance_checks import (
    build_reference_catalogue_mapping_status,
    validate_catalogue_rows,
)


def _previous_catalogue() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "beam_variant_id": "existing_200x800",
                "material_timber_id": "hasslacher_gl30h",
                "beam_width": 0.2,
                "beam_depth": 0.8,
                "max_span": 9.0,
                "moment_capacity": 100.0,
                "shear_capacity": 50.0,
                "unit_system": "metric",
                "section_dim_unit": "m",
                "source": "source A",
            }
        ]
    )


def test_new_catalogue_rows_require_provenance_and_code_family() -> None:
    current = pd.concat(
        [
            _previous_catalogue(),
            pd.DataFrame(
                [
                    {
                        "beam_variant_id": "new_240x800",
                        "material_timber_id": "hasslacher_gl30h",
                        "beam_width": 0.24,
                        "beam_depth": 0.8,
                        "max_span": 9.0,
                        "moment_capacity": 120.0,
                        "shear_capacity": 60.0,
                        "unit_system": "metric",
                        "section_dim_unit": "m",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    violations = validate_catalogue_rows(current, previous_catalogue=_previous_catalogue())

    checks = set(violations["check"])
    assert "explicit_code_family" in checks
    assert "new_row_missing_provenance" in checks


def test_catalogue_validation_detects_duplicate_ids_bad_units_and_span_limits() -> None:
    current = pd.DataFrame(
        [
            {
                "beam_variant_id": "dup",
                "beam_width": 0.2,
                "beam_depth": 0.8,
                "max_span": 9.0,
                "span_min": 10.0,
                "span_max": 8.0,
                "section_dim_unit": "banana",
            },
            {
                "beam_variant_id": "dup",
                "beam_width": -0.2,
                "beam_depth": 0.8,
                "max_span": 9.0,
                "section_dim_unit": "m",
            },
        ]
    )

    violations = validate_catalogue_rows(current)

    checks = set(violations["check"])
    assert "duplicate_variant_id" in checks
    assert "positive_dimensions" in checks
    assert "valid_units" in checks
    assert "span_limits_noncontradictory" in checks


def test_existing_sourced_rows_are_not_silently_replaced() -> None:
    current = _previous_catalogue().copy()
    current.loc[0, "max_span"] = 10.0

    violations = validate_catalogue_rows(current, previous_catalogue=_previous_catalogue())

    assert "existing_sourced_row_changed" in set(violations["check"])


def test_duplicate_dimensions_with_conflicting_capacities_are_reported() -> None:
    current = pd.DataFrame(
        [
            {
                "beam_variant_id": "a",
                "material_timber_id": "hasslacher_gl30h",
                "beam_width": 0.2,
                "beam_depth": 0.8,
                "max_span": 9.0,
                "moment_capacity": 100.0,
            },
            {
                "beam_variant_id": "b",
                "material_timber_id": "hasslacher_gl30h",
                "beam_width": 0.2,
                "beam_depth": 0.8,
                "max_span": 9.0,
                "moment_capacity": 120.0,
            },
        ]
    )

    violations = validate_catalogue_rows(current)

    assert "duplicate_dimensions_conflicting_capacities" in set(violations["check"])


def test_reference_catalogue_mapping_status_reports_missing_and_excluded_rows() -> None:
    coverage = pd.DataFrame(
        [
            {
                "reference_id": "ref_1",
                "mapped_catalogue_variant": "existing_200x800",
                "mapping_type": "direct",
                "match_confidence": "high",
                "material": "glulam",
                "grade": "GL30h",
                "design_code": "EC5",
                "source": "source A",
                "source_reference": "table 1",
            },
            {
                "reference_id": "ref_2",
                "mapped_catalogue_variant": "missing_280x800",
                "mapping_type": "gap",
                "match_confidence": "low",
                "material": "glulam",
                "grade": "",
                "design_code": "EC5",
                "source": "source B",
                "source_reference": "",
                "excluded": "true",
            },
        ]
    )
    catalogue = pd.DataFrame([{"beam_variant_id": "existing_200x800"}])
    mappings = pd.DataFrame()

    status = build_reference_catalogue_mapping_status(coverage, catalogue, mappings)

    assert status.loc[0, "approved_catalogue_addition_exists"] == True
    assert status.loc[0, "row_remains_excluded"] == False
    assert status.loc[1, "approved_catalogue_addition_exists"] == False
    assert status.loc[1, "row_remains_excluded"] == True
    assert status.loc[1, "missing_attribute"] == "grade;source_reference"
