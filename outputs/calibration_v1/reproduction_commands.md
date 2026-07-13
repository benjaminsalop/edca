# Calibration Version 1 — Reproduction Commands

## Production commit

```
git checkout 20d09af840e53659fcf1dd281abf8cd869b2c692
```

## 1. Run all 8 case-study manifests (uncalibrated baseline)

```bash
cd /Users/benjaminsalop/Desktop/Oxford/Research/edca

for cs in warneford_6.6 warneford_7.5 warneford_9.0 ucsb hawkins mka kumar zeitz; do
  PYTHONPATH=. python3 edca_code/scripts/run_edca.py \
    --control setup/control_files/control_file_${cs}.yaml \
    --systems inputs/canonical/floor_variants.parquet inputs/canonical/beam_variants.parquet \
               inputs/canonical/column_variants.parquet inputs/canonical/lateral_variants.parquet \
    --materials inputs/canonical/materials.csv \
    --occupancies inputs/canonical/occupancies.csv \
    --no-sweep --out outputs/final_runs/${cs}
done
```

Expected exit status: 0 for all 8. Output hashes for this exact run are recorded in
`manifest_hashes.csv`; catalogue input hash in `provenance.txt`.

## 2. Run the full test suite

```bash
PYTHONPATH=. python3 -m pytest tests/ -q
```

Expected: 244 passed, 0 failed.

## 3. Regenerate the frozen observation status matrix (Phase 1)

Source data: `outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv`
(itself produced from the manifest outputs in step 1 via the extraction logic documented across
this session's commit history — see `outputs/calibration_prep/NEXT_ACTIONS.md` for the full
mapping evidence chain). Status classification logic (which rows are
`calibration_included`/`validation_only`/`included_after_boundary_transformation`/
`excluded_noncomparable`) is recorded in this release's build script output; see
`final_observation_status_matrix.csv` for the frozen result.

## 4. Recompute the uncalibrated baseline (Phase 2)

Row-level results with full provenance are in `uncalibrated_row_results.csv`. Aggregate metrics in
`uncalibrated_baseline_summary.csv`.

## 5. Apply the fitted calibration (Phase 5)

The two fitted parameters (`secondary_beam_steel_quantity_allowance = 3.40`,
`secondary_beam_timber_quantity_allowance = 1.40`) are pure post-processing multipliers on
`secondary_beam_*_mass_kg` for the matching material class. No manifest rerun is required to apply
them — they are computed directly from `uncalibrated_row_results.csv` into
`calibrated_row_results.csv`. The full search grid used to select these values (82 tested points)
is in `parameter_search_log.csv`.

## 6. Verify no leakage into validation-only rows

```python
import pandas as pd
df = pd.read_csv('outputs/calibration_v1/calibrated_row_results.csv')
val = df[df.final_status == 'validation_only']
assert (val.in_band == val.calibrated_in_band).all(), "validation-only in-band flags changed -- leakage"
```

Expected: assertion passes (39/58 in-band, identical before and after).

## File manifest (this release)

- `final_observation_status_matrix.csv` — Phase 1
- `boundary_transformations.csv` — Phase 1
- `uncalibrated_row_results.csv`, `uncalibrated_baseline_summary.csv` — Phase 2
- `residual_cluster_summary.csv` — Phase 3
- `calibration_parameter_registry.csv` — Phase 4
- `parameter_search_log.csv`, `calibrated_row_results.csv`, `validation_only_results.csv` — Phase 5
- `family_error_summary_before_after.csv`, `case_study_error_summary_before_after.csv` — Phase 6
- `calibration_v1_report.md`, `calibration_v1_limitations.md`, `reproduction_commands.md` (this file)
- `provenance.txt`, `manifest_hashes.csv` — commit/input/output hashes
