import hashlib
from pathlib import Path

import pandas as pd

from scripts.run_mass_only_validation_calibration import main


def test_calibration_is_reporting_only_and_writes_required_outputs(tmp_path, monkeypatch):
    source = Path("outputs/calibration_v1/uncalibrated_row_results.csv")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr("sys.argv", ["calibrate", "--input", str(source), "--out", str(tmp_path)])
    assert main() == 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    required = {"calibration_scenario_summary.csv", "calibration_factors_selected.csv", "validation_row_results.csv", "validation_metrics_by_case_study.csv", "validation_metrics_by_author.csv", "remaining_out_of_band_rows.csv", "excluded_author_groups.csv", "validation_scope_audit.csv"}
    assert required <= {p.name for p in tmp_path.iterdir()}
    rows = pd.read_csv(tmp_path / "validation_row_results.csv")
    assert {"reference_mass_kg", "raw_tool_mass_kg", "calibrated_tool_mass_kg", "raw_error_pct", "calibrated_error_pct", "calibration_class", "factor_applied", "additive_allowance", "include_in_metrics", "exclusion_reason"} <= set(rows)
