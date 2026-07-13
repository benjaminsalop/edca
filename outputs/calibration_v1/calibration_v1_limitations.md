# Calibration Version 1 — Limitations

## Scope of this release

This calibration cycle fitted exactly two parameters (secondary-beam quantity allowances for
steel and timber) against 34 calibration-set observations, per the hard scope freeze in effect
for this sprint. It did not attempt: true two-way slab analysis, punching shear, new flat-plate or
PT design methods, general catalogue cleanup, catalogue expansion, or any structural-method
development. The beam-supported RC slab pathway (depth selection and two-direction rebar) fixed in
prior sessions is treated as closed and was not reopened.

## Known unresolved residuals (documented, not calibration targets)

1. **Timber columns (W27, W75), ~80% under-prediction.** Catalogue-gap theory disproved in a
   prior session (larger sections added to the catalogue were not selected — capacity was never
   the binding constraint). Cross-floor-option standardization (the mechanism that fixed steel
   columns) is structurally unavailable for timber — no heavier timber-family floor sibling exists
   at any Warneford span to borrow a worse-case demand from. The required correction (~5×) is too
   large to be a defensible quantity/detailing allowance. Real cause (member count, built-up/paired
   sections, or a different structural system entirely) remains unidentified.

2. **Hawkins glulam (H02), +244% over-prediction.** The boundary transformation applied (summing
   primary+secondary beam mass to match one combined reference "Glulam" line item) may itself be
   the wrong reading of the source data — an alternative interpretation is that the reference line
   item represents primary beams only. This was not re-investigated this cycle per the scope
   freeze (`boundary_transformations.csv` is frozen for this release); worth revisiting in a future
   cycle with the source workbook.

3. **MKA PT slab (MK04), +102% over-prediction.** MKA is a very large, unusual building (mat
   foundation alone is 16,408t) far outside the scale range of the Warneford/Zeitz calibration
   observations. Plausible the model's PT slab option selection does not generalize well to this
   scale; not investigated further this cycle.

4. **W01 and W62, marginal +11% over-predictions.** Both are 1.0-1.1 percentage points outside the
   +10% ceiling. W01's depth selection was independently verified correct by a real EC2 code-check
   in a prior session; this is very likely inherent model-vs-reference variation rather than a
   defect, but was not conclusively classified as such.

5. **Steel secondary beam family fit is imperfect by construction.** A single multiplier
   (×3.40) was fit to 6 observations whose individually-required corrections range from roughly
   ×2.5 to ×3.7 (a true per-row fit would put more than 5 of 6 in band, but would require either a
   family split finer than "steel vs timber" — for which no defensible sub-grouping evidence
   exists yet — or an observation-specific multiplier, which is explicitly prohibited this sprint).
   W67 is the one row this leaves outside the band.

## Validation coverage gap

No `secondary_beam` observations exist among the 58 validation-only rows, so the two fitted
parameters could not be tested for out-of-sample generalization within this dataset. Their
applicability to secondary-beam framing outside the Warneford geometry range (different spans,
occupancies, or floor systems) is unverified.

## Excluded observations — reasons on record

All 6 exclusions (`U04`, `H03`, `H04`, `KU03`, `MK05`, `KU01`) are documented in
`final_observation_status_matrix.csv` with a specific comparability reason (absent model
equivalent, structural method outside frozen scope, or incompatible reference-category
aggregation). None was excluded on the basis of error magnitude — see the confirmation in
`calibration_v1_report.md`.

## What was deliberately not attempted this cycle (per hard scope freeze)

True two-way slab analysis (direct design / equivalent frame / two-way moment coefficients),
punching shear implementation, new flat-plate or PT design methods, catalogue cleanup or
expansion, monotonic-envelope catalogue patches, and any fix for an isolated residual not tied to
a reusable defect or valid calibration parameter (this rules out ad hoc fixes for W01, W62, H02,
MK04, and W27/W75 in this release).
