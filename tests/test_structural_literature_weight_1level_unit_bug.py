"""Regression guard for the Zeitz "Mass timber" Weight-(1 level) unit bug.

Root cause (found 2026-08-09 during the forensic outlier audit for the Oxford
transfer report): `Structural_Literature_Comparison.xlsx!zeitz!U18` (the tool
side "Weight (1 level)" cell for the Zeitz Mass-timber-parking-garage option)
summed `zeitz_tool!AF32` -- `floor_screed_mass_kg`, already a mass in kg --
into a bracket of *volume* terms (`AK32/AX32/BK32/BX32`, all m3) that then
gets multiplied by a timber density (500 kg/m3). That is a unit-mismatch
double-scaling defect: an already-correct kg mass was treated as if it were
an m3 quantity and re-multiplied by a density, inflating the cell from a
sane ~34 t to 9,052 t (155.7% "error" instead of the true -41.0%). The
sibling "Weight (total)" cell (V18) never had this defect -- it correctly
used `AG32` (`floor_screed_volume_m3`) * 2400 (concrete/screed density) --
and every other row on this sheet (concrete, steel, PT-concrete Zeitz
options) computes its "Weight (1 level)" cell as the *same* bracket
expression as its own "Weight (total)" cell divided by the building's story
count. Only the wood/timber row deviated from that pattern, which is what
let one hand-authored formula distort the "Weight parity: colour = base
material category" figure's axis to ~9,000 t and compress every other
validation point into the corner.

Fix applied: `U18` now reads `=V18/4`, matching the established sibling
pattern and the reference side's own `D18 = C18/4` derivation.

These tests operate on the live pipeline workbook
(`inputs/reference_workbooks/Structural_Literature_Comparison.xlsx`) that
`figures/compare_edca_to_reference.py` actually reads, and are written to
catch the *general* defect class -- not just this one historical cell -- so
that if a future edit reintroduces a mass-into-volume-bracket unit error
anywhere on these literature-comparison sheets, it fails loudly instead of
silently distorting a validation figure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKBOOK_PATH = REPO_ROOT / "inputs/reference_workbooks/Structural_Literature_Comparison.xlsx"

# Sheets that share the "Option | Component | Weight (total) | Weight (1
# level) | ... | Weight (1 level) [tool, col U] | Weight (total) [tool, col
# V]" template audited in this pass.
TEMPLATE_SHEETS = ["hawkins", "kumar", "mka", "zeitz", "SEAOC", "Hafez"]

# A tool-side "Weight (1 level)" cell must be a fraction of its own
# "Weight (total)" cell -- it is, by construction, the same building's mass
# divided by its story count. No case study in this workbook has more than
# ~12 storeys, and every legitimate "1 level" cell divides its "total"
# sibling by an integer story count, so U/V must sit in (0, 1]. A generous
# upper bound (1.05, allowing for float noise) catches the reintroduction of
# an inflated numerator without false-triggering on a 1- or 2-storey option.
MAX_SANE_1LEVEL_TO_TOTAL_RATIO = 1.05


@pytest.fixture(scope="module")
def workbook_data():
    if not WORKBOOK_PATH.exists():
        pytest.skip(f"reference workbook not found at {WORKBOOK_PATH}")
    return openpyxl.load_workbook(WORKBOOK_PATH, data_only=True)


@pytest.fixture(scope="module")
def workbook_formulas():
    if not WORKBOOK_PATH.exists():
        pytest.skip(f"reference workbook not found at {WORKBOOK_PATH}")
    return openpyxl.load_workbook(WORKBOOK_PATH, data_only=False)


def test_zeitz_mass_timber_weight_1level_is_no_longer_9000_tonnes(workbook_data):
    """The specific historical defect: U18 must be a sane per-level figure,
    not a ~9,052 t outlier caused by the AF32-as-volume bug."""
    ws = workbook_data["zeitz"]
    u18 = ws["U18"].value
    assert u18 is not None
    assert u18 < 200, f"zeitz!U18 (tool 'Weight 1 level', Mass timber row) is {u18} t; expected O(10-100) t"
    # And it must now be consistent with the total-weight comparison already
    # in the same row (V18/4), not just "small by coincidence".
    v18 = ws["V18"].value
    assert v18 is not None
    assert abs(u18 - v18 / 4) < 1e-6, "U18 should equal V18/4, matching every sibling Zeitz option row"


def test_zeitz_mass_timber_formula_no_longer_references_screed_mass_in_kg(workbook_formulas):
    """Guards the mechanism, not just the value: U18's formula must not sum
    a *_mass_kg column into a bracket that gets multiplied by a density."""
    u18_formula = str(workbook_formulas["zeitz"]["U18"].value or "")
    assert "AF32" not in u18_formula, (
        f"zeitz!U18 formula reintroduces zeitz_tool!AF32 (floor_screed_mass_kg, "
        f"already in kg) into a density-multiplied bracket: {u18_formula!r}"
    )


@pytest.mark.parametrize("sheet_name", TEMPLATE_SHEETS)
def test_no_tool_weight_1level_cell_exceeds_its_own_total(sheet_name, workbook_data):
    """General-purpose guard for the whole defect class across every
    literature-comparison sheet sharing this template: a tool 'Weight (1
    level)' cell (col U) must never be larger than its own 'Weight (total)'
    sibling (col V) -- if it is, some formula is double-counting or has a
    unit mismatch, exactly as U18 did before the fix."""
    if sheet_name not in workbook_data.sheetnames:
        pytest.skip(f"sheet {sheet_name!r} not present in this workbook")
    ws = workbook_data[sheet_name]
    violations = []
    for r in range(1, ws.max_row + 1):
        option = ws[f"A{r}"].value
        u = ws[f"U{r}"].value
        v = ws[f"V{r}"].value
        if option is None or not isinstance(u, (int, float)) or not isinstance(v, (int, float)):
            continue
        if v == 0:
            continue
        ratio = u / v
        if ratio > MAX_SANE_1LEVEL_TO_TOTAL_RATIO:
            violations.append((r, option, u, v, ratio))
    assert not violations, (
        f"{sheet_name}: tool 'Weight (1 level)' exceeds 'Weight (total)' for row(s) "
        f"(row, option, U, V, U/V ratio): {violations}"
    )


def test_zeitz_reference_side_untouched(workbook_data):
    """The fix must only touch the tool-side formula; the published Zeitz
    et al. 2019 reference figures (columns C/D) are literal data and must
    not have moved."""
    ws = workbook_data["zeitz"]
    assert ws["C18"].value == 231
    assert ws["D18"].value == 57.75
