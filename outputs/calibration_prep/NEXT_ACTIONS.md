# Continuation checkpoint

**Resume from commit:** `c2e58c7` plus this checkpoint commit. All 8 manifests fresh, 238 tests
pass, RC slab catalogue-capacity defect resolved via production-path EC2 check (not a catalogue
patch). This was the highest-leverage item identified this session; it delivered real, verified
improvement.

## RC slab catalogue-capacity fix — COMPLETE, see commit `c2e58c7` for full detail

Implemented `_rc_slab_code_check_rows()` in `edca_code/scripts/run_edca.py`: a real EC2 flexural
check on a 1m design strip, reusing the existing validated `check_rc_beam` continuous-beam function,
OR'd into `pass_total_load` so it only ever rescues rows the corrupted static catalogue rating
wrongly disqualified. Chosen over hand-patching the catalogue per the explicit instruction that a
production-path check is more defensible than patching individual rows with unverifiable numbers.

**Verified effect (fresh reruns of all 3 Warneford spans):**
- W33 (2-Way RC Slab, 7.5m): exact match (was +25.0%) — now selects `ec_cip_twoway_200` (rated
  exactly 7.5m) instead of always `ec_cip_twoway_250`.
- W53 (2-Way RC Slab, 9.0m): exact match (was +11.1%) — now selects `ec_cip_twoway_225`.
- W57 (column, same design option): -8.3% (was +11.0%) — now in-band.
- W58 (column_rebar, same design option): +0.6% (was -31.2%) — now in-band.
- W01 (RC Flat Slab, 6.6m): unchanged — the real check confirms 250mm is genuinely required at
  this span/load, so the prior +11.1% was never a selection defect for this row.
- W54 (floor_rebar) and W56 (beam_rebar), same design option: did not improve (-31.5%, +38.5%) —
  a separate rebar-intensity issue, unrelated to depth selection. Still open.
- W59-W63 (PT flat slab, 9.0m): unchanged (not RC-material-family two-way, different code path;
  W59 was already in-band at -9.1%, W60/W62/W63 remain open, unrelated rebar-intensity issue).

**Net: 4 observations moved out_of_band_open -> in_band this pass** (W33, W53, W57, W58), 2 of
them now exact matches. Added `tests/test_rc_slab_code_check.py` (6 tests, all passing) guarding
the rescue mechanism.

## Updated overall metrics (92 comparable observations, all 8 manifests fresh, 238 tests pass)

| Metric | Before this session | After this checkpoint |
|---|---|---|
| In-band (-20%/+10%) | 39.8% (34/87, at closeout) | **62.0% (57/92)** |
| MAE | 24.2% | 20.8% |
| Median abs. error | 20.0% | **8.19%** (now below the +/-10 threshold) |

By case study: Warneford 76 obs, 16.0% MAE, 50/76 in-band (66%). Zeitz 4/4 in-band (100%). Hawkins
1/2, UCSB 1/3, MKA 1/6, Kumar 0/1 — these four remain the weakest and have NOT been touched this
session beyond the Hawkins decomposition and MKA MK04 mapping fix already committed earlier
(commit `86b9a89`).

## Remaining open items, in priority order for whoever resumes

1. **floor_rebar_mass / beam_rebar_mass family** (W02, W06, W54, W56, W60 and others) — rebar
   intensity doesn't scale correctly even where slab/beam depth selection is now correct. Signs
   disagree (some over, some under), ruling out a single multiplier. Not investigated this session
   beyond the initial triage (see checkpoint `f6913e9`). Given the RC-slab fix pattern that just
   worked (real code-check vs static catalogue field), check whether floor/beam rebar mass also
   comes from a static catalogue `rebar_volume` field that might have the same class of defect,
   before assuming this needs a different kind of fix.
2. **beam_steel_mass** (W18, W21, W49) — deflection ruled out (checkpoint `f6913e9`). Untested
   lead: point-load-vs-UDL moment coefficient (`_BEAM_SIMPLE_MOMENT_COEFF` in assembly_summary.py).
3. **Secondary-beam residual** (8 rows, W19/W22/W26/W47/W50/W67/W70/W74) — deflection ruled out,
   layout bug fixed (commit `1c2699d`), residual gap (13%-104% depending on row) still unexplained.
   Full reconstruction table per the original detailed spec not yet assembled.
4. **Timber columns** (W27, W75) — confirmed evidence-exhausted (checkpoint `8c69fb9`), ~5x gap,
   no further lever identified this session.
5. **MKA/Kumar/UCSB/Hawkins** — only the items explicitly fixed in commit `86b9a89` (Hawkins
   decomposition, MK04 remapping) have been done. The bulk of these case studies' poor performance
   (MKA 45% MAE, Kumar 29%, UCSB 39%) has not been further investigated this session.

## Reproduction

```
PYTHONPATH=. python3 -m pytest tests/ -q   # 238 passed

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
