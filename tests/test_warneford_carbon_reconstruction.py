"""Regression guard for the Warneford_Comparison.xlsx tool-side carbon defect.

Root cause (found 2026-08-09, same audit pass as the Zeitz weight-1-level
fix): the tool-side "tCO2eq (1 level)" / "(3 levels)" cells on the
'6.6x6.6' / '6.6x7.5' / '6.6x9.0' sheets were built from a formula of the
shape `=summary_X_Y!<cell>*7850*5690/1000`, with the referenced cell and the
two multiplier constants (7850 = steel density, 5690 = unexplained) copied
down/across without being revisited per row or per material. In the large
majority of rows the referenced cell evaluates to 0 (silently reading as a
-100% carbon "error" for a nonzero reference); in a handful the reference
happened to be large and unrelated to the row's own component (e.g. rebar or
lateral-system volumes referenced for a "Secondary beam"/"Column" row),
producing errors up to +1,868,145% (worst case: 3,128,439 tCO2e against a
reference of 198).

Fix: for "Column"/"Columns"/"Column rebar" and "Secondary beam" rows -- the
only component types for which the pasted `summary_X_Y` export actually
contains a per-material `<component>_carbon_<material>_per_m2` breakdown --
the tool carbon cell was rebuilt as a live formula summing those columns
times the row's own `gfa_m2`, cross-validated against the row's own
already-trusted weight cell (reconstructed the same way from the matching
`*_mass_per_m2` columns) before being accepted. For "Slab"/floor and
"Beam"/primary-beam rows, and any row whose own weight formula referenced
more than one summary row, no such breakdown exists in the source data, so
the broken cell was blanked (not zeroed, not guessed) rather than presenting
a fabricated number.

These tests operate on the live pipeline workbook and check both specific
historical values and the general invariant that should hold from now on.
"""
from __future__ import annotations

from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKBOOK_PATH = REPO_ROOT / "inputs/reference_workbooks/Warneford_Comparison.xlsx"

# (sheet, row, ref-carbon-column-letter, tool-1-level-column-letter, max sane |value|)
# Column letters differ between '6.6x6.6' (shifted by one column) and the
# other two sheets -- discovered and documented in the audit report.
CHECKS = [
    ("6.6x9.0", 58, "J", "AC", 200.0),   # Secondary beam, Glulam+CLT 6.6x9.0 -- the worst offender (was 3,128,439)
    ("6.6x7.5", 13, "J", "AC", 200.0),   # Columns, 2Way RC Slab 6.6x7.5 (was 332,707)
    ("6.6x6.6", 13, "K", "AD", 200.0),   # Columns, 2Way RC Slab 6.6x6.6 (was 333,189) -- shifted layout
]


@pytest.fixture(scope="module")
def workbook_data():
    if not WORKBOOK_PATH.exists():
        pytest.skip(f"reference workbook not found at {WORKBOOK_PATH}")
    return openpyxl.load_workbook(WORKBOOK_PATH, data_only=True)


@pytest.mark.parametrize("sheet,row,ref_col,tool_col,max_sane", CHECKS)
def test_historical_carbon_outliers_are_bounded(sheet, row, ref_col, tool_col, max_sane, workbook_data):
    ws = workbook_data[sheet]
    ref = ws[f"{ref_col}{row}"].value
    tool = ws[f"{tool_col}{row}"].value
    assert ref is not None and ref > 0, f"{sheet}!{ref_col}{row} reference carbon missing/zero -- fixture stale?"
    assert tool is not None, f"{sheet}!{tool_col}{row} tool carbon is blank -- expected a reconstructed value"
    assert tool < max_sane, (
        f"{sheet}!{tool_col}{row} tool carbon regressed to an unbounded value ({tool}); "
        f"expected a physically plausible figure below {max_sane} tCO2e (reference is {ref})"
    )
    # a sane reconstruction should be the same order of magnitude as the
    # reference, not >5x away in either direction
    ratio = tool / ref
    assert 0.05 < ratio < 5, f"{sheet}!{tool_col}{row}: tool/ref ratio {ratio:.3f} outside a plausible band"


def test_no_tool_carbon_cell_has_a_five_or_six_figure_value():
    """General invariant: nothing on these three sheets' tool-carbon columns
    should ever again reach the hundreds-of-thousands / millions scale that
    broke combined_08_component_carbon_deviation_by_option.png."""
    wb = openpyxl.load_workbook(WORKBOOK_PATH, data_only=True)
    offenders = []
    for sheet in ["6.6x6.6", "6.6x7.5", "6.6x9.0"]:
        ws = wb[sheet]
        headers = [c.value for c in ws[1]]

        def find_col(tokens, start=0, end=None):
            end = end if end is not None else len(headers)
            for i in range(start, end):
                h = headers[i]
                if h and all(t in str(h).replace("\n", " ").lower() for t in tokens):
                    return i
            return None

        first_option = find_col(["option"])
        second_option = find_col(["option"], first_option + 1)
        tool_end = find_col(["warneford", "option"]) or len(headers)
        carbon_1level_col = find_col(["tco2", "1"], second_option, tool_end)
        for r in range(2, ws.max_row + 1):
            v = ws.cell(row=r, column=carbon_1level_col + 1).value
            if isinstance(v, (int, float)) and abs(v) >= 10_000:
                offenders.append((sheet, r, v))
    assert not offenders, f"Unbounded tool carbon value(s) reintroduced: {offenders}"


def test_reference_side_carbon_untouched():
    """The fix must only touch tool-side formulas; published/derived
    reference-side carbon figures must not have moved."""
    wb = openpyxl.load_workbook(WORKBOOK_PATH, data_only=True)
    ws = wb["6.6x9.0"]
    assert ws["J58"].value == 198       # Secondary beam, Glulam+CLT 6.6x9.0
    assert ws["J13"].value == pytest.approx(16.2675091534856)  # Columns, 2Way RC Slab
