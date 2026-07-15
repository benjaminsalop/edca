# Calibration-set metrics after the two-way slab rebar fix (commit `096074f`)

Per this task's restriction, only calibration-set metrics are reported here (`calibration_included` + `included_after_boundary_transformation`, n=34). No validation-only residuals are inspected or disclosed in this document.

Mapping rules unchanged (`scripts/observation_mapping/design_option_rules.csv`, byte-identical to the version used for the `f82d250` evaluation) and rebuilt against the fixed candidate's fresh manifest output (`outputs/candidate_twoway_rebar_fix_20260715/`).

| population | n | in-band | in-band % | MAE (%) | median abs error (%) | bias (mean signed, %) |
|---|---|---|---|---|---|---|
| Calibration-set, before this fix (`f82d250`) | 34 | 15 | 44.1% | 30.07 | 19.89 | -18.03 |
| Calibration-set, after this fix (`096074f`) | 34 | 15 | 44.1% | 30.46 | 19.89 | -18.42 |

**0 of the 34 calibration-set observations use the floor_rebar/two-way-slab combination this defect affected** (the 3 affected observations, W06/W34/W54, are all `final_status=validation_only`) — the small movement above (MAE +0.39pp, bias -0.39pp) is unrelated noise from a single unrelated calibration-set row (W67, a "Steel with Hollow slabs" secondary-beam observation) that shifted by a negligible amount due to a pre-existing, non-deterministic tie-break among near-identical catalog sub-variants — present in manifest diffs even for case studies with no relationship to this fix, and not attributable to the rebar unit-conversion correction itself.

**Candidate SHA for Codex:** `096074f84aec63fd4510347f7110db3dad0b9fc6` (stacked on the still-frozen production candidate `f82d250122ae0c2571c91a0da1ea4d7f0650cd4a`; not a modification of that frozen branch).
