"""Regression guard: composite-deck secondary-beam spacing must resolve.

Context: composite-deck assemblies were disabled 2026-07-12 because
``_secondary_spacing_from_floor`` returned ``(None,
"composite_deck_secondary_spacing_unchecked")`` for every composite-deck row,
which made every composite assembly fail at the secondary-beam stage
(``sec_beam:secondary_spacing_unverified``). ``_secondary_spacing_from_floor``
now falls back to the catalogue's ``max_span`` for composite decks, the same
as every other deck-type floor system, restoring composite decking for all
40 catalogue families. This test guards against that sentinel value, or a
None/non-positive spacing, ever reappearing for a real composite-deck row.
"""

from __future__ import annotations

import pandas as pd

from edca_code.scripts.core.assembly_summary import _secondary_spacing_from_floor

FLOOR_SYSTEMS_CSV = "inputs/source/presets/systems/floor_systems.csv"


def _composite_deck_rows() -> pd.DataFrame:
    df = pd.read_csv(FLOOR_SYSTEMS_CSV, low_memory=False)
    mat_fam = df["material_family"].astype(str).str.strip().str.lower()
    floor_type = df["floor_type"].astype(str).str.strip().str.lower()
    return df[(mat_fam == "composite") | (floor_type == "composite_deck")]


def test_all_composite_deck_families_resolve_a_positive_spacing():
    rows = _composite_deck_rows()
    families = sorted(rows["floor_system_id"].unique())
    assert len(families) == 40, (
        f"expected 40 composite-deck families in the catalogue, found {len(families)}"
    )

    failures: list[tuple[str, object, object]] = []
    for family in families:
        family_rows = rows[rows["floor_system_id"] == family]
        for _, row in family_rows.iterrows():
            spacing, source = _secondary_spacing_from_floor(row, span_x_m=6.6)
            if spacing is None or spacing <= 0 or source == "composite_deck_secondary_spacing_unchecked":
                failures.append((family, spacing, source))

    assert not failures, (
        "composite-deck rows failed to resolve a structural secondary-beam "
        f"spacing: {failures[:10]} (showing up to 10 of {len(failures)})"
    )


def test_composite_deck_spacing_source_is_never_the_disabled_sentinel():
    rows = _composite_deck_rows()
    for _, row in rows.iterrows():
        _, source = _secondary_spacing_from_floor(row, span_x_m=6.6)
        assert source != "composite_deck_secondary_spacing_unchecked"


def test_composite_deck_falls_back_to_max_span_like_other_deck_types():
    row = pd.Series({
        "material_family": "composite",
        "floor_type": "composite_deck",
        "max_span": 3.5,
        "secondary_beam_spacing_m": 1.65,  # trough pitch, must be skipped
    })
    spacing, source = _secondary_spacing_from_floor(row, span_x_m=6.6)
    assert spacing == 3.5
    assert source == "max_span_structural"
