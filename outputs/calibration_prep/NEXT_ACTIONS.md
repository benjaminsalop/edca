# Continuation checkpoint

**Resume from commit:** `4c0e0b2` plus this checkpoint commit. All 8 manifests fresh, 244 tests
pass, no regressions. Two-way slab rebar fix is real, verified, and committed.

## Two-way slab rebar fix — COMPLETE (commit `4c0e0b2`)

Root cause: catalogue `rebar_volume` represents (at most) one design-strip direction; beam-
supported two-way slabs genuinely need reinforcement in both span directions. Implemented by
extending the existing beam/column code-check-override pattern to floors: sum `check_rc_beam`'s
`rebar_volume_m3_per_m` from both span directions (correctly threading the true governing/longer
bay dimension through a new `governing_bay_span_m` parameter -- span_x_m/span_y_m are both pinned
to the floor's own one-way panel-span override in this call context, a real bug found and fixed
while wiring this in), keep `max(catalogue, computed)`, no extra detailing multiplier. Also fixed a
NaN-comparison bug in the PT exclusion (`X or 0.0` doesn't catch NaN the way it catches falsy
zero -- caught only because the fix's numeric effect was verified end-to-end via rerun, not
assumed from the code diff).

**Verified:** W06 (2-way, 6.6m) +2.3% (was -22.6%, now in-band). W54 (2-way, 9.0m) -11.8% (was
-31.5%, now in-band). W34 (2-way, 7.5m) -7.9% (was -12.6%, already in-band, improved). W02 (RC flat
plate) and W60 (PT) confirmed unchanged -- correctly excluded by scope.

## Current metrics (92 comparable, all 8 manifests fresh, 244 tests pass)

| Metric | Session start | Now |
|---|---|---|
| In-band (-20%/+10%) | 39.8% | **64.1% (59/92)** |
| MAE | 24.2% | 20.3% |
| Median abs. error | 20.0% | **7.6%** |

By case study: Warneford 76 obs, 15.5% MAE, 52/76 in-band (68%). Zeitz 4/4 (100%). Hawkins 1/2,
UCSB 1/3, MKA 1/6, Kumar 0/1 -- these four case studies remain untouched beyond the earlier
Hawkins-decomposition and MK04-remapping fixes (commit `86b9a89`).

## Remaining Warneford out-of-band rows (re-triage after this fix; counts have shifted again)

Run this before picking the next item -- do not assume the prior triage still applies:
```
python3 -c "
import pandas as pd
df = pd.read_csv('outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv')
sub = df[(df.case_study=='Warneford') & (df.corrected_status_category=='out_of_band_open')]
print(sub['edca_field'].value_counts())
print(sub[['obs_id','design_option','edca_field','after_signed_error_pct']].to_string(index=False))
"
```

## Priority order for next continuation (per explicit instruction from the user, unchanged
where not superseded by this session's fixes)

1. **W02 (RC Flat Slab, +16.9%, only remaining flat-plate rebar outlier)** -- now the lone
   flat-plate rebar row left out of band. Since two-way's fix (both-direction reinforcement) does
   not apply to flat plates (genuinely different EC2 design method -- flat plates use column/middle
   strip moment distribution across the full plate, not two independent orthogonal one-way
   strips), do not naively reuse the two-way approach here. Worth checking whether flat-plate's
   catalogue rebar_volume has its own separate calibration issue, or whether +16.9% is within
   normal rebar-detailing uncertainty and should be documented as Category B rather than chased
   further -- this is the last floor_rebar_mass row and may not be worth a bespoke fix for one row.
2. **beam_steel_mass** (W18, W21, W49 -- 6.6/7.5m under-predictions) -- point-load-vs-UDL moment
   coefficient hypothesis still untested (see checkpoint `f6913e9`).
3. **Secondary-beam residual** (8 rows) -- deflection ruled out, root cause still open, full
   reconstruction table per the original detailed spec not assembled.
4. **Timber columns** (W27, W75) -- confirmed evidence-exhausted, no further lever found.
5. **Hawkins glulam over-prediction** (+244%, H02) -- surfaced but not investigated.
6. **MKA/UCSB/Kumar deeper reconciliation** -- only MK04 and the Hawkins decomposition have been
   fixed; the bulk of these case studies (MKA 45% MAE, Kumar 29%, UCSB 39%) remains open.

## Reproduction

```
PYTHONPATH=. python3 -m pytest tests/ -q   # 244 passed

for cs in warneford_6.6 warneford_7.5 warneford_9.0 ucsb hawkins mka kumar zeitz; do
  PYTHONPATH=. python3 edca_code/scripts/run_edca.py \
    --control setup/control_files/control_file_${cs}.yaml \
    --systems inputs/canonical/floor_variants.parquet inputs/canonical/beam_variants.parquet \
               inputs/canonical/column_variants.parquet inputs/canonical/lateral_variants.parquet \
    --materials inputs/canonical/materials.csv \
    --occupancies inputs/canonical/occupancies.csv \
    --no-sweep --out outputs/final_runs/${cs}
done
```

## Reminder: do not merge any catalogue-level monotone-envelope patch for floor ll/sdl/rebar
fields. The production-path EC2 checks are the authoritative remedy per explicit instruction.
`inputs/canonical/floor_variants.csv` and `inputs/source/presets/systems/floor_systems.csv` still
have large uncommitted changes in the working tree from a parallel process -- still not from any
commit in this session, still not staged or touched by any commit above. Do not `git add` them.
