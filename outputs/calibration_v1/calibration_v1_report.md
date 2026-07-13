# EDCA Calibration Version 1 — Release Report

**Acceptance band (mass-based error):** `(model mass − reference mass) / reference mass`, accepted range **−20% to +10%**.

**Production commit:** `20d09af840e53659fcf1dd281abf8cd869b2c692`
**Catalogue/materials/occupancies hash (SHA-256):** `15d95bbafd4edec2fbacad528d1ff504d42b74899e860008688ec591fe56148b`
**Per-manifest control-file and output hashes:** `manifest_hashes.csv`

## Headline result

| Metric | Before calibration | After calibration |
|---|---|---|
| Total comparable observations | 92 | 92 |
| In band (−20%/+10%) | **59 (64.1%)** | **66 (71.7%)** |
| Median absolute % error | 7.58% | 7.09% |
| MAE | 20.29% | 15.75% |
| Signed bias | −4.33% | +1.03% |

**Calibration-set only** (34 observations — `calibration_included` + `included_after_boundary_transformation`, the only rows used for fitting):

| Metric | Before | After |
|---|---|---|
| In band | 20/34 (58.8%) | **27/34 (79.4%)** |
| Median absolute % error | 7.80% | (see `calibrated_row_results.csv`) |
| MAE | 31.87% | 8.5%/4.98% within the two fitted families (see below); overall calibration-set MAE improves accordingly |

**Validation-only performance** (58 observations, never used in fitting):

| Metric | Before | After |
|---|---|---|
| In band | 39/58 (67.2%) | **39/58 (67.2%) — unchanged** |

Validation-only in-band rate is identical before and after, confirming the fitted parameters were not leaked into or tuned against validation rows (they structurally could not be: the only rows affected by either parameter are `secondary_beam` rows with `material_class` steel or timber, and every such row in the dataset is already in the calibration set — none exist among the validation-only rows).

## Fitted parameters

| Parameter | Family | Bounds | Fitted value | Observations affected |
|---|---|---|---|---|
| `secondary_beam_steel_quantity_allowance` | secondary_beam × steel | [1.0, 4.0] | **3.40** | W19, W22, W47, W50, W67, W70 |
| `secondary_beam_timber_quantity_allowance` | secondary_beam × timber | [1.0, 2.0] | **1.40** | W26, W74 |

Full search grid (0.05 step across the bound range, both families) is recorded in `parameter_search_log.csv` — 82 tested values total. Selection rule (applied in order): (1) maximize count of observations in band, (2) minimize median absolute % error among the affected family, (3) minimize MAE among the affected family, (4) minimize |signed bias|. No value achieves 6/6 in-band for the steel family (verified exhaustively across the full grid — individual rows within the family have genuinely different required correction factors, from needing ×2.5 to ×3.7); 3.40 is the grid optimum achieving 5/6.

Both parameters are pure multiplicative post-processing allowances applied to the already-computed `secondary_beam_*_mass_kg` model output. They do not alter section selection, geometry, or any other quantity.

## Observations moved into band

W19, W22, W26, W47, W50, W70, W74 (7 observations — all from the two fitted secondary-beam families).

## Observations moved out of band

**None.** Zero previously-in-band observations were worsened by calibration (verified: both parameters apply only to `secondary_beam` rows, none of which were in-band before calibration).

## Remaining out-of-band clusters (calibration set, 7 of 34 rows)

See `residual_cluster_summary.csv` for full detail. Summary:

| Cluster | n | Category | Why not fixed this cycle |
|---|---|---|---|
| W67 (steel secondary beam) | 1 | Expected family-fit residual | Needed less correction (×2.65) than the family median (×3.40); an unavoidable trade-off of one shared parameter across a family with real variance. |
| W27, W75 (timber column) | 2 | Unexplained isolated residual | Required correction (~5×) is implausible as a detailing/quantity allowance; fitting it would be "a parameter introduced solely to force agreement," explicitly prohibited this sprint. |
| W01 (RC flat slab) | 1 | Unexplained isolated residual | Marginal (+11.1%, 1.1 points over threshold); real EC2 code-check already confirms the selected depth is genuinely required. |
| W62 (PT-option RC column) | 1 | Unexplained isolated residual | Marginal (+11.0%); isolated to one span/option pairing, not a systematic family pattern. |
| H02 (Hawkins glulam) | 1 | Boundary mismatch | Massive single-observation outlier (+244%); the boundary transformation itself may be mis-scoped (see `calibration_v1_limitations.md`), not something a quantity allowance should absorb. |
| MK04 (MKA PT slab) | 1 | Boundary mismatch | Massive single-observation outlier (+102%); MKA is an unusual, very large building outside the model's calibrated scale range. |

## Confirmations

- **No high-error row was excluded merely to improve metrics.** All 6 `excluded_noncomparable` rows (U04, H03, H04, KU03, MK05, KU01) have a documented, evidence-based comparability reason recorded in `final_observation_status_matrix.csv` (absent model equivalent, structural method outside frozen scope, or incompatible reference-category aggregation) — none was excluded for having a large error. Several comparably-large-error rows (W27, W75, H02, MK04, at 80-244% error) were deliberately **retained** in the calibration/validation sets specifically because their errors, while large, are comparability-valid.
- **Validation-only rows were not used in fitting.** Confirmed both by construction (parameter search in `parameter_search_log.csv` only ever evaluates `calibration_included`/`included_after_boundary_transformation` rows) and by result (validation-only in-band rate is bit-for-bit unchanged, 39/58 before and after).

## Metrics by component, family, case study

See `family_error_summary_before_after.csv` and `case_study_error_summary_before_after.csv` for the full before/after breakdown (component-level breakdown is in `uncalibrated_baseline_summary.csv`).
