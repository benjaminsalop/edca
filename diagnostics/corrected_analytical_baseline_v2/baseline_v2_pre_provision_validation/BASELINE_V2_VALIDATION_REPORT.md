# Baseline V2 — corrected analytical model, pre-provision

## Decision

`industry_calibration.csv` has **not** been created.  This is the only
defensible outcome from the completed run artifacts.  The fourteen completed
run summaries contain EDCA line items and rank-1 assemblies, but no immutable
observation ID, no raw reference quantity, and no observation-level reference
to-output crosswalk.  The historical records for these newer cases are
explicitly quarantined case-level records, not mappable component observations.

Using a ranked assembly, output row number, or case-name match as a proxy would
create a new, undocumented comparison boundary and would violate the V2 freeze
rules.  No historical prediction was substituted.

## Completed-run provenance

| Check | Result |
|---|---|
| Frozen commit | `fe259bc902037df0810db36fa8a1182a70f5a513` |
| Frozen timestamp | `2026-08-25T21:52:58.595110+00:00` |
| Completed summaries | 14, written 2026-08-25 22:39–22:58 BST |
| Fitted calibration | Disabled in the production entry point; every completed-run detail row has factor 1.0 and version `none` |
| Current predictions | Preserved with file-level SHA-256s in `completed_run_file_inventory.csv` |

## A–D validation metrics

All four metric populations are **not defined (n=0)**, rather than zero-error
or missing-error results:

| Population | n | Status |
|---|---:|---|
| A. Primary validation | 0 | No safe current observation-level crosswalk |
| B. Primary + valid scope adjustment | 0 | No safe current observation-level crosswalk |
| C. Diagnostic only | 0 | No numeric, observation-level diagnostic crosswalk |
| D. All technically mapped | 0 | No technically mapped current observations |

Consequently MAE, bias, RMSE, weighted error, percentage-in-band statistics,
subgroup tables, old-versus-V2 deltas, and residual rankings are not calculated.
They would imply a comparison that the completed run does not support.

## Remaining boundary blockers

All fourteen run cases remain unmapped pending a source-backed observation
crosswalk.  The existing historical review identifies the reason: newer cases
were retained as case-level, provisional/quarantined evidence, with unresolved
tool-side rank selection, duplicate whole-assembly formulas, missing
component-level reference values, or non-reproducible published geometry.

The completed current predictions are retained in
`unmapped_current_predictions.csv` strictly as model evidence.  The next
permitted step is to create a reviewed source-to-current-output mapping with
stable IDs and explicit unit/scope transformation; only then may the
postprocessor produce A–D metrics.
