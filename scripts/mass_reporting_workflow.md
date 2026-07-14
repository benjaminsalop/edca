# Mass Reporting Workflow

This workflow is reporting-only. It reads physical quantity outputs and reviewed
reference-boundary mappings; it does not change model selection, quantities,
catalogues, calibration parameters, carbon factors, GWP calculations, rank-carbon
logic, or material EPD mappings.

## Inputs

- `summary_assemblies_ranked_mass.csv` from each completed pipeline run.
- A manually reviewed `reference_boundary_mapping.csv`.
- Optionally, `calibration_dataset.csv` to map reviewed design-option names to
  run-specific `structural_class` selectors.
- Optionally, a before/baseline output root for mass-only regression deltas.

## Command

```bash
python scripts/mass_reporting_workflow.py \
  --current-root outputs/calibration_2026_07_08/pass_a_runs_v2 \
  --before-root outputs/calibration_2026_07_08/pass_a_runs \
  --mapping outputs/calibration_2026_07_08/reference_boundary_mapping.csv \
  --design-option-map outputs/calibration_2026_07_08/calibration_dataset.csv \
  --output-dir outputs/calibration_2026_07_09/mass_reporting
```

`--current-root` and `--before-root` may be repeated. Each root is searched
recursively for `summary_assemblies_ranked_mass.csv`.

## Outputs

- `mass_reference_aligned_all_cases.csv`
- `mass_before_after_regression.csv`
- `mass_invariant_violations.csv`

## Refusal Rules

The workflow refuses unresolved comparisons rather than guessing. It does not
infer normalization area, does not default missing area to total GFA, does not
compare absolute quantities directly with normalized quantities, and does not
fill unknown quantities with zero.

Rows are refused when assembly selection, source columns, component scope,
reference area, units, or source quantities are unresolved.
