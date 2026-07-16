# Calibration-set metrics after the RC slab load-pass rescue unit fix (correction 04)

Per this task's restriction, only calibration-set metrics are reported here (`calibration_included` + `included_after_boundary_transformation`, n=34). No validation-only residuals are inspected or disclosed. Mapping rules unchanged (`scripts/observation_mapping/design_option_rules.csv`, byte-identical), rebuilt against the fixed candidate's fresh manifest output (`outputs/candidate_slab_rescue_unit_fix_20260715/`).

| population | n | in-band | in-band % | MAE (%) | median abs error (%) | bias (mean signed, %) |
|---|---|---|---|---|---|---|
| Calibration-set, before this fix (`096074f`) | 34 | 15 | 44.1% | 30.46 | 19.89 | -18.42 |
| Calibration-set, after this fix (correction 04) | 34 | 15 | 44.1% | 30.46 | 19.89 | -18.42 |

**Byte-identical.** Zero of the 34 calibration-set observations' `model_mass_t` changed at all. This is expected and was verified independently before committing: the fix corrects the floor-feasibility candidate pool broadly (warneford_9.0 alone: `pass_total_load` 4652→4250, `pass_overall` 2072→1996 out of 9256 evaluated rows — hundreds of physically-invalid false passes removed), but the carbon-optimal winning depth for every floor family in every one of the 8 manifests was already among the genuinely-passing rows both before and after, so no assembly ranking outcome changed. The fix's value is candidate-pool correctness and out-of-sample robustness, not movement on this specific 34-row calibration set.

**Candidate SHA for Codex:** see commit hash in the accompanying summary — stacked on `096074f84aec63fd4510347f7110db3dad0b9fc6`, which remains frozen and unmodified.
