# Post-run validation commands — Corrected Analytical Baseline V2

The corrected output is not yet available. Do not point these commands at the July historical
population and describe the result as V2.

## Preferred: a definitive combined CSV

```zsh
PYTHONPATH=. python scripts/postprocess_corrected_baseline_v2.py \
  --current industry_calibration.csv \
  --out diagnostics/corrected_analytical_baseline_v2/validation_results \
  --min-reference-for-percent 1.0
```

## If reference mapping and corrected EDCA outputs are separate

Both files must contain unique, stable `observation_id` values.

```zsh
PYTHONPATH=. python scripts/postprocess_corrected_baseline_v2.py \
  --reference industry_calibration.csv \
  --predictions corrected_edca_observation_predictions.csv \
  --out diagnostics/corrected_analytical_baseline_v2/validation_results \
  --min-reference-for-percent 1.0
```

## Pre/post comparison

Pass the frozen earlier analytical observation table only when it has the same immutable
`observation_id` values and a clearly documented comparison boundary.

```zsh
PYTHONPATH=. python scripts/postprocess_corrected_baseline_v2.py \
  --current industry_calibration.csv \
  --previous diagnostics/pre_adjustment_baseline_20260728/FROZEN_BASELINE_OBSERVATIONS.csv \
  --out diagnostics/corrected_analytical_baseline_v2/validation_results \
  --min-reference-for-percent 1.0
```

## Required fields

Required after accepted aliases are resolved:

- `observation_id`
- reference quantity: `reference_quantity`, `raw_reference_mass`, or `reference_mass`
- corrected prediction: `edca_analytical_quantity`, `unadjusted_edca_quantity`,
  `mapped_comparison_mass`, or `edca_quantity`

The script preserves available source, project/case, system family, component, material, code,
span, storey-count, units, inclusion and boundary/exclusion fields. It stops rather than guesses
if a required field is absent. Percentage metrics are suppressed below the explicit reference
threshold; absolute physical-quantity metrics remain available.
