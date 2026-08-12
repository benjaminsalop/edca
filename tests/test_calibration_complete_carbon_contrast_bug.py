"""Regression guard for the Calibration_Complete.xlsx "Carbon Contrast" /
"Carbon Percent" defect (found 2026-08-09, third pass of the same audit as
the Zeitz weight-1-level and Warneford carbon-cell fixes).

Root cause: the "Carbon Contrast" (=tool carbon minus reference carbon) and
"Carbon Percent" columns on every material sheet of Calibration_Complete.xlsx
(Project Comparison, Concrete, Reinforcement, Steel, Timber, Screed, PT) were
originally LIVE formulas of the form

    Carbon Contrast = IF(OR(K="",AD=""), "", AD-K)
    Carbon Percent  = IF(OR(K="",AD=""), "", (AD-K)/K)

where AD is the tool-side "tCO2eq (1 level)" cell and K is the reference-side
cell on the same row. At some point an incomplete "paste special -> values"
operation froze nearly every row's formula into a static literal number,
disconnected from AD. When the tool-side AD bug (a separate, already-fixed
defect -- see test_warneford_carbon_reconstruction.py) was corrected, these
frozen cells did not recalculate, so `compare_edca_to_reference.py`'s
column-detection logic (which reads "Carbon Contrast" as a fallback
`raw_carbon_delta` whenever AD is blank/NaN) kept surfacing the old stale
numbers -- as large as -897,756 tCO2e on a single row -- in every combined
validation figure that includes Calibration_Complete.xlsx.

Fix: every row whose Carbon Contrast/Percent cell was a static literal (not
already a live formula, e.g. a `=SUM(...)` subtotal row, which was left
untouched) was rebuilt as the confirmed-correct live formula above -- proven
correct because ~11-16 rows across the workbook still carried this exact
formula, unmolested, and were used as the ground truth. "Updated Carbon
Contrast/Percent" (AU/AV) had no surviving live formula anywhere in the
workbook and no independent calibrated-carbon data source (unlike "Updated
Weight Contrast", which legitimately references the 'Materials with
Adjustment' sheet) -- these were blanked, not fabricated, and documented in
the audit report for the user's own methodological review.

These tests operate on the live pipeline workbook.
"""
from __future__ import annotations

from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKBOOK_PATH = REPO_ROOT / "inputs/reference_workbooks/Calibration_Complete.xlsx"

SHEETS = ["Project Comparison", "Concrete", "Reinforcement", "Steel", "Timber", "Screed", "PT"]
K_COL, AD_COL, AQ_COL, AR_COL, AU_COL, AV_COL = "K", "AD", "AQ", "AR", "AU", "AV"


@pytest.fixture(scope="module")
def workbook_formulas():
    if not WORKBOOK_PATH.exists():
        pytest.skip(f"reference workbook not found at {WORKBOOK_PATH}")
    return openpyxl.load_workbook(WORKBOOK_PATH, data_only=False)


@pytest.fixture(scope="module")
def workbook_values():
    if not WORKBOOK_PATH.exists():
        pytest.skip(f"reference workbook not found at {WORKBOOK_PATH}")
    return openpyxl.load_workbook(WORKBOOK_PATH, data_only=True)


def test_historical_worst_offenders_are_fixed(workbook_values):
    """Project Comparison rows 110 and 113 held static -897,188 / -897,756
    tCO2e literals in Carbon Contrast (AQ) that drove the reported
    ~-900,000 tCO2e outlier. Their tool carbon (AD) is legitimately blank
    (unreconstructable -- see test_warneford_carbon_reconstruction.py), so
    the correct Carbon Contrast for these rows is now also blank, not a
    fabricated number."""
    ws = workbook_values["Project Comparison"]
    for r in (110, 113):
        assert ws[f"{AD_COL}{r}"].value is None
        assert ws[f"{AQ_COL}{r}"].value is None
        assert ws[f"{AR_COL}{r}"].value is None


def test_no_carbon_contrast_cell_is_a_five_or_six_figure_value(workbook_values):
    """General invariant: nothing in Carbon Contrast (AQ) or Carbon Percent
    (AR) on any sheet should ever again reach the hundreds-of-thousands
    scale that broke the combined carbon-deviation/percentage-error charts
    and the Calibration_Complete Project Comparison chart."""
    offenders = []
    for sn in SHEETS:
        ws = workbook_values[sn]
        for r in range(2, ws.max_row + 1):
            for col in (AQ_COL, AU_COL):
                v = ws[f"{col}{r}"].value
                if isinstance(v, (int, float)) and abs(v) >= 10_000:
                    offenders.append((sn, r, col, v))
            for col in (AR_COL, AV_COL):
                v = ws[f"{col}{r}"].value
                if isinstance(v, (int, float)) and abs(v) >= 100:
                    offenders.append((sn, r, col, v))
    assert not offenders, f"Unbounded Carbon Contrast/Percent value(s) reintroduced: {offenders}"


def test_carbon_contrast_matches_ad_minus_k_wherever_both_present(workbook_formulas, workbook_values):
    """Every row whose own Carbon Contrast cell is a per-row (non-SUM)
    formula referencing K/AD -- i.e. every genuine per-row observation, as
    opposed to a `=SUM(...)` subtotal row -- should have Carbon Contrast ==
    AD - K and Carbon Percent == (AD-K)/K, matching the confirmed-correct
    formula recovered from the workbook's own surviving unmodified rows."""
    checked = 0
    for sn in SHEETS:
        wsf = workbook_formulas[sn]
        ws = workbook_values[sn]
        for r in range(2, wsf.max_row + 1):
            aq_formula = wsf[f"{AQ_COL}{r}"].value
            if not (isinstance(aq_formula, str) and aq_formula.startswith("=") and "SUM(" not in aq_formula.upper()):
                continue  # skip subtotal rows and any cell that isn't a per-row formula
            k = ws[f"{K_COL}{r}"].value
            ad = ws[f"{AD_COL}{r}"].value
            aq = ws[f"{AQ_COL}{r}"].value
            ar = ws[f"{AR_COL}{r}"].value
            if not (isinstance(k, (int, float)) and isinstance(ad, (int, float)) and isinstance(aq, (int, float))):
                continue
            assert aq == pytest.approx(ad - k, abs=1e-4), f"{sn}!{r}: Carbon Contrast != AD-K"
            if k != 0 and isinstance(ar, (int, float)):
                assert ar == pytest.approx((ad - k) / k, abs=1e-6), f"{sn}!{r}: Carbon Percent != (AD-K)/K"
            checked += 1
    assert checked > 50, "Expected to find a substantial number of reconstructable rows to check"


def test_updated_carbon_contrast_not_fabricated(workbook_formulas, workbook_values):
    """AU/AV (Updated Carbon Contrast/Percent) have no independent data
    source anywhere in this workbook (unlike Updated Weight Contrast, which
    legitimately references 'Materials with Adjustment'). Static garbage
    values must not have been silently mirrored or invented -- any
    remaining populated cell must be a genuine, pre-existing live formula,
    not a literal this audit pass introduced."""
    for sn in SHEETS:
        wsf = workbook_formulas[sn]
        for r in range(2, wsf.max_row + 1):
            v = wsf[f"{AU_COL}{r}"].value
            if v is None:
                continue
            assert isinstance(v, str) and v.startswith("="), (
                f"{sn}!AU{r}: expected either blank or a genuine pre-existing live formula, "
                f"found a literal {v!r}"
            )


def test_reference_side_carbon_untouched(workbook_values):
    """The fix must only touch tool-side Carbon Contrast/Percent formulas;
    reference-side figures must not have moved."""
    ws = workbook_values["Project Comparison"]
    assert ws["K110"].value == pytest.approx(728.52832551426)
    assert ws["K113"].value == pytest.approx(129.516781300527)
