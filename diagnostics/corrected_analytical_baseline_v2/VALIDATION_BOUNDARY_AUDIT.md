# Validation boundary audit — preparation only

`historical_population_boundary_only/validation_boundary_audit.csv` preserves every historical
row and assigns a classification plus an explanation. It is a preparation artifact, not the V2
metric population and it does not calculate headline performance.

| Classification | Rule used | Treatment when definitive V2 CSV arrives |
|---|---|---|
| Primary validation | Numeric positive reference/prediction, included flag, and no recorded scope conflict | Eligible for headline metrics after manual review of any new pipeline scope flags |
| Valid with stated scope adjustment | Included flag plus a declared boundary adjustment | Retain, disclose adjustment, and report separately as well as in a sensitivity view |
| Diagnostic only | Derived totals, duplicated/correlated rows, out-of-band entries, or rows deliberately excluded from headline metrics | Retain for residual diagnosis; never silently delete or score as independent headline evidence |
| Not comparable | Missing/non-positive quantity or recorded incompatible/outside-model boundary | Retain with the reason; do not calculate error metrics |

The automated audit scans recorded boundary fields for these comparison risks:

- component versus frame/assembly-total scope;
- foundations/below-grade, walls/lateral, roof, secondary framing and connections;
- topping/screed and gross/net quantity treatment;
- incompatible level/storey normalization;
- no EDCA counterpart, source-method uncertainty, and unresolved reference normalization.

Existing historical mapping produces 75 Primary, 111 Diagnostic-only and 130 Not-comparable rows.
Those counts are deliberately not reported as V2 validation performance, because the corrected
pipeline output and definitive input CSV are not yet available.
