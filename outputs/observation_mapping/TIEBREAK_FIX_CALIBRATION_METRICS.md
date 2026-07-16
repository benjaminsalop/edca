# Calibration-set metrics after the floor tie-break determinism fix (correction 05)

Per this task's restriction, only calibration-set metrics are reported (`calibration_included` + `included_after_boundary_transformation`, n=34). Mapping rules unchanged (`scripts/observation_mapping/design_option_rules.csv`), rebuilt against the fixed candidate's fresh manifest output (`outputs/candidate_floor_tiebreak_fix_20260715/`).

| population | n | in-band | in-band % | MAE (%) | median abs error (%) | bias (mean signed, %) |
|---|---|---|---|---|---|---|
| Calibration-set, before this fix (`dca5420`) | 34 | 15 | 44.1% | 30.46 | 19.89 | -18.42 |
| Calibration-set, after this fix (correction 05) | 34 | 15 | 44.1% | 30.07 | 19.89 | -18.03 |

**Exactly one calibration-set row changed: W67** (the triggering observation) — `model_mass_t` 103.229t → 154.844t. **Both values remain out-of-band** (-73.7% before, -60.6% after): the fix does not newly bring W67 in-band, consistent with "do not choose the variant that best matches the reference" — the tie-break (ascending canonical variant ID) was fixed before checking its effect on W67, and its result (`lynx_hc_L100_10`) is a coincidence of string ordering, not a selection made to improve this metric.

**Candidate SHA for Codex:** see accompanying commit — stacked on `dca54200d3554021cd906fb4d6ada44434baea36`, which remains frozen and unmodified.
