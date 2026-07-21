"""Regression guard for the Zeitz row-reference contamination fix.

Root cause: `Zeitz_Parking_Comparison!U13` (PT option's "Whole-building
reference area / parameters" row) contained a formula byte-identical to
`U11`/`U12` (Cellular-steel option's "cradle-to-gate carbon" rows),
including the cellular-steel building's own hardcoded 34.2x17.9m bay
dimensions -- a copy-paste artifact, not a live reference. Confirmed
directly against the live authoritative workbook (2026-07-21) before the
fix. This test operates on the regenerated workbook this session produced
(`outputs/resync_20260721/workbooks/Structural_BoM_Validation_Comparison_
Format_Final_REGEN.xlsx`) and fails if that specific contamination pattern
reappears, or if any two rows belonging to *different* Zeitz options ever
share an identical non-blank formula (the general form of the defect: no
result may be duplicated across unrelated observations without identical
provenance).
"""
from __future__ import annotations

from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")

WORKBOOK_PATH = Path(__file__).resolve().parent.parent / (
    "outputs/resync_20260721/workbooks/"
    "Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx"
)


@pytest.fixture(scope="module")
def zeitz_sheet():
    if not WORKBOOK_PATH.exists():
        pytest.skip(f"regenerated workbook not found at {WORKBOOK_PATH}")
    wb = openpyxl.load_workbook(WORKBOOK_PATH, data_only=False)
    return wb["Zeitz_Parking_Comparison"]


def _option_and_formula_rows(ws, col="U", option_col="A"):
    rows = []
    for r in range(1, ws.max_row + 1):
        option = ws[f"{option_col}{r}"].value
        formula = ws[f"{col}{r}"].value
        if option is not None and formula is not None:
            rows.append((r, str(option), str(formula)))
    return rows


def test_pt_reference_parameters_row_is_not_the_cellular_steel_formula(zeitz_sheet):
    u13 = zeitz_sheet["U13"].value
    assert u13 is None or "34.2*17.9" not in str(u13), (
        "U13 (Zeitz PT 'Whole-building reference area/parameters') still contains "
        "the Cellular-steel option's hardcoded 34.2x17.9m bay dimensions"
    )


def test_no_formula_is_duplicated_across_different_zeitz_options(zeitz_sheet):
    rows = _option_and_formula_rows(zeitz_sheet)
    by_formula: dict[str, set[str]] = {}
    for _r, option, formula in rows:
        by_formula.setdefault(formula, set()).add(option)
    violations = {f: opts for f, opts in by_formula.items() if len(opts) > 1}
    assert not violations, (
        "Formula(s) shared across DIFFERENT Zeitz options (no provenance link, "
        f"likely copy-paste contamination): {violations}"
    )


def test_pt_typical_bay_formula_has_no_double_density_multiplication(zeitz_sheet):
    u14 = str(zeitz_sheet["U14"].value or "")
    assert "*2400+zeitz_tool" not in u14.replace(" ", "") or u14.count("2400") <= 1, (
        f"U14 (PT typical structural bay weight) still applies concrete density "
        f"(2400) more than once: {u14!r}"
    )
