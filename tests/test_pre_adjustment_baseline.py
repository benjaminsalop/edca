import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "diagnostics/pre_adjustment_baseline_20260728"


def test_formula_correction_record_has_verified_warneford_and_ucsb_values():
    d = pd.read_csv(BASE / "WORKBOOK_FORMULA_CORRECTIONS.csv")
    w = d[d.cell.eq("AN40")].iloc[0]
    assert "-T42" in w.new_formula
    assert abs(w.value_after + 449.40995448) < 1e-6
    assert set(d[d.workbook.eq("UCSB workbook")].new_formula) == {"=C11/2", "=C12/2"}


def test_invalid_zero_or_not_modeled_rows_are_visible_and_non_numeric():
    d = pd.read_csv(BASE / "INVALID_NUMERIC_OBSERVATIONS.csv")
    assert len(d) == 6
    assert d.numeric_error.isna().all()
    assert (~d.metric_eligible).all() and (~d.calibration_eligible).all()


def test_secondary_category_e_and_zeitz_are_not_calibration_inputs():
    d = pd.read_csv(BASE / "VALIDATION_SCOPE_MAPPING.csv")
    secondary = d.observation_id.astype(str).str.startswith("SECONDARY-E-")
    assert secondary.sum() == 9
    assert (~d.loc[secondary, "calibration_eligibility"]).all()
    zeitz = d.case.astype(str).str.contains("Zeitz", case=False, na=False)
    assert zeitz.any() and (~d.loc[zeitz, "calibration_eligibility"]).all()


def test_baseline_is_explicitly_neutral_and_blocked_not_fitted():
    m = json.loads((BASE / "BASELINE_METRICS.json").read_text())
    assert m["status"] == "BLOCKED_PENDING_FRESH_FULL_PIPELINE_RUN"
    assert m["factor_candidates"] == "unset; no fitting performed"
