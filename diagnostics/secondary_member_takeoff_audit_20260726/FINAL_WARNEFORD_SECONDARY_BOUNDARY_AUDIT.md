# Final Warneford secondary-steel validation-boundary audit

## Decision

No empirical quantity multiplier, arbitrary framing addition, reference-fitted
spacing, minimum section mass, or Warneford-specific production adjustment is
justified or retained. The apparent 2.5--4.5x secondary-steel deficit was
primarily a non-comparable validation boundary, not evidence that EDCA should
inflate its interior-secondary quantity.

This package preserves the workbook source labels and values. It changes no
released comparison workbook and no production control or catalog file.

## Source scope evidence

The workbook headers are `Option | Component | Weight (1 level) | t |
Concrete | Rebar | Steel | Wood`. The audited literals are the per-level C
cells, with the validation targets formed on the three-level basis:

| Family | 6.6m | 7.5m | 9.0m | Neighboring rows |
|---|---|---|---|---|
| Composite | `6.6x6.6!C36` | `6.6x7.5!C36` | `6.6x9.0!C36` | Primary steel beam above; Columns below |
| Hollowcore | `6.6x6.6!C45` | `6.6x7.5!C45` | `6.6x9.0!C45` | Primary steel beam above; Columns below |
| CLT + steel | `6.6x6.6!C51` | `6.6x7.5!C51` | `6.6x9.0!C51` | Primary steel beam above; Columns below |

The literal rows have no quantity formula precedents that disclose member
count, length, floor/block normalization, procurement allowance, or package
boundary. The surrounding layout distinguishes primary, secondary and columns,
but does not establish that its `Secondary steel beam` quantity is EDCA's
narrow interior-secondary takeoff.

## Package definitions

* **A** — released EDCA normalized secondary-beam steel only.
* **A-S** — explicit physical interior-secondary members, dense S6 mechanics.
* **C** — released EDCA primary + secondary beam steel; no columns.
* **D** — C plus separately reported composite floor-deck steel. This is not
  relabelled as a secondary beam.

No selected released Warneford row has lateral steel. Package D differs from C
only for composite deck, where existing floor deck steel is separately reported.

## Three-level errors versus unchanged literals

| Family / grid | A | A-S | C | D | Adopted boundary |
|---|---:|---:|---:|---:|---|
| Composite 6.6 | -67.8% | -52.2% | -24.0% | **-3.6%** | D, provisional |
| Composite 7.5 | -77.7% | -67.1% | -38.0% | **-22.0%** | D, provisional |
| Composite 9.0 | -68.9% | -73.4% | -34.9% | **-22.4%** | D, provisional |
| Hollowcore 6.6 | -73.2% | -59.7% | **-36.6%** | -36.6% | C, provisional |
| Hollowcore 7.5 | -76.5% | -59.3% | **-31.1%** | -31.1% | C, provisional |
| Hollowcore 9.0 | -63.9% | -63.6% | **-24.6%** | -24.6% | C, provisional |
| CLT 6.6 | -70.6% | -75.4% | -46.3% | -46.3% | irreconcilable |
| CLT 7.5 | -76.5% | -85.2% | -58.1% | -58.1% | irreconcilable |
| CLT 9.0 | -75.1% | -89.1% | -58.7% | -58.7% | irreconcilable |

The numerical comparison data and component columns are in
`warneford_package_scope_comparison.csv`; the review-only row-by-row proposal
is in `warneford_validation_boundary_proposal.csv`.

## Comparability classification

* **Composite:** provisionally comparable to Package D, i.e. primary beams +
  secondary beams + separately reported steel deck. The 6.6m comparison is
  -3.6%; 7.5m and 9.0m remain approximately -22%. The source boundary is not
  sufficiently explicit to relabel the source component or overwrite the
  released validation workbook.
* **Hollowcore:** provisionally comparable to Package C, primary + secondary
  beams, with residual material/scope uncertainty of approximately -25% to
  -37%.
* **CLT + steel:** irreconcilable from disclosed source at component level;
  excluded from secondary-quantity calibration.

These results also reject a primary/secondary naming reversal as the sole
explanation: primary-only and secondary-only are both less close than the
combined package, and the combined package still does not resolve CLT.

## Independent physical-model candidates

| Candidate | Status | Expected effect | Regression / evidence needed | Opt-in? |
|---|---|---|---|---|
| SCI-enriched UB properties | production-ready ingestion candidate | authoritative section properties; may correct selected UB properties | source-export reproducibility; canonical comparison; catalogue tests | yes until canonical catalogue replacement is separately approved |
| Explicit member takeoff | opt-in candidate | physically traceable member lengths/counts instead of normalized quantity | 189-case member-to-aggregate equivalence; geometry ownership tests | yes |
| Actual tributary-width loading | experimental mechanics candidate | can alter section selection for each physical member | independent load-path and floor-layout validation | yes |
| Explicit serviceability | experimental mechanics candidate | detects final-stage undersizing; modest mass increase in this study | limit-basis, composite action and independent dataset tests | yes |
| EC3 section classification | production-ready check primitive | prevents Class 3 plastic resistance / excludes Class 4 without effective widths | SCI geometry provenance; EC3 classification unit tests | yes until wired into a separately approved production selector |
| Construction-stage LTB | experimental only | corrected wet-stage effect is generally small; restraint-dependent | product-specific deck direction, fixing, restraint stiffness/strength and force path | yes; do not promote |

## Remaining uncertainty

The source literals remain static values with no reconstructable quantity
precedents. Package C/D is a validation-boundary interpretation, not a model
calibration. A future comparison must disclose component ownership, floor/block
basis, area, member takeoff and whether deck/purchased steel is included before
it can validate an interior-secondary quantity directly.
