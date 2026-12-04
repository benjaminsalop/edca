# Baseline V2 — corrected analytical model, pre-provision

## Result

The completed run is frozen here as an uncalibrated prediction evidence set. `industry_calibration.csv` was **not** created: no output record contains a stable observation ID and the only matching historical records are case-level quarantined records with no numeric reference/prediction crosswalk. Joining by output rank, spreadsheet row, or case name would violate the frozen comparison boundary.

- Frozen V2 commit: `fe259bc902037df0810db36fa8a1182a70f5a513`
- Frozen timestamp: `2026-08-25T21:52:58.595110+00:00`
- Completed run directories: 14
- Calibration check: every detail row has factor `1.0` and version `none`.
- Historical quarantined records inspected: 16.

The exact current predictions are retained in `unmapped_current_predictions.csv`; they are not validation observations. Metrics A–D, old-vs-V2 deltas, and residual rankings are therefore not statistically defined for this run.
