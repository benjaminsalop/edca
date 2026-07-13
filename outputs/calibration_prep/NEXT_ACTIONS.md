# Continuation checkpoint

**Resume from commit:** (pending — see bottom of this file for the exact commit hash once this
checkpoint is committed). Working tree is clean; the last code state on disk matches commit
`235ee03` (steel-column per-assembly standardization from `5256fba` is live; the cross-floor-option
attempt described below was implemented, found to regress results, and reverted via `git checkout --`
before commit, so it does NOT appear in the diff).

## This sub-pass: two real findings, one implemented+reverted, one implemented+working

### 1. Primary-beam deflection — CONCLUSIVELY RULED OUT (resolves the ambiguity from the last checkpoint)

Recomputed the 5-row `beam_steel_mass` deflection table (W18, W21, W49, W66, W69) under both
missing conventions:
- **Live-load-only, L/360**: all 5 pass comfortably (33%-53% utilization).
- **Total-load, L/240**: all 5 pass comfortably (69%-85% utilization).

Only the non-standard "total-load, L/360" convention tried at the last checkpoint showed failures,
and that isn't a real code combination (L/360 is paired with live-load-only; total-load uses
L/240-L/250). **Deflection is not the cause for primary beams, matching the earlier secondary-beam
finding.** Do not revisit this specific hypothesis again without new evidence.

**9.0m over-predictions (W66, W69) remain explained by genuine catalogue-step discretization**
(confirmed last sub-pass: the next-lighter UB fails moment demand by a small margin, forcing the
jump to the next size, which then has only ~1.6% spare capacity) — Category B, no further action.

**6.6/7.5m under-predictions (W18 -24.7%, W21 -26.0%, W49 -39.5%) remain UNEXPLAINED.** Deflection
ruled out. Next hypothesis to test (not yet started): primary beams supporting several secondary-
beam reactions experience point loads, not a uniform line load; the model's UDL-equivalent moment
coefficient (`_BEAM_SIMPLE_MOMENT_COEFF = 1/8`, see `edca_code/scripts/core/assembly_summary.py`
line ~36) may understate demand relative to a point-load treatment. Quantify: for W18, recompute
`M_dem` using a point-load formula (secondary beams reacting at their actual spacing onto the
primary beam) instead of `w×L²/8`, and check whether the resulting demand forces the same
catalogue-step jump needed to reach the reference mass (163t needed vs 122.73t predicted → need a
demand increase of roughly 33%). Do this by hand for 2-3 rows before touching code.

### 2. Steel-column cross-floor-option standardization — REAL HYPOTHESIS, IMPLEMENTED, REGRESSED, REVERTED

Hand-verified (correctly) that if the Steel-with-CLT column design reused the SAME section as
Steel-with-Hollowcore's (already-standardized) column at the same span, all three remaining
out-of-band steel-column rows (W23, W51, W71) would land in-band (-18.8%, -7.3%, -5.1%).

**Implementation attempt (now reverted) was too broadly scoped.** Added a pre-pass in
`build_assembly_rankings()` (before the main `floors.groupby(...)` loop) computing the max
SW-adjusted ULS load across every floor group in the whole span, then using
`max(this_floor's_load, that_max)` for any `col_mat == "steel"` selection. This picked up self-
weight from floor systems that are NOT part of the named "Steel with X" comparison set (e.g. "2Way
RC Slab" is also technically explored with `beam_mat == "steel"` in the code's full cross-product,
per `iter_beam_mats = beam_materials if needs_primary else [None]` and the nested `for beam_mat ...
for col_mat ...` loop at line ~1172) — its much heavier RC-slab self-weight became the new "worst
case," pushing ALL steel columns (including the previously-correct W20/W48/W68) up to
+35%/+47%/+52% overshoot. **Reverted via `git checkout -- edca_code/scripts/core/assembly_summary.py`
before this commit** (confirmed clean diff, 232 tests pass, Warneford reruns in progress at
checkpoint time — see below for whether they confirm restoration to the pre-attempt state).

**Correct fix, not yet implemented:** scope the cross-floor-option max to ONLY the floor
systems that are meant to be compared as steel-frame options for this case study — i.e., the
floor types actually named in Warneford's "Steel with X" design options (hollowcore, CLT), not
every floor system the code's exploratory cross-product happens to also try with steel beams.
The cleanest way to do this without hardcoding floor names: restrict the pre-pass to floor groups
whose `floor_category`/`floor_type` matches a lightweight/composite-deck-compatible classification
(there is likely already a `floor_support_mode` or similar tag distinguishing "steel-compatible
infill" floors from "RC gravity slab" floors — check `_floor_support_mode()` and how
`_PT_FLOOR_TYPES` is used nearby at line ~1172 for a precedent). Verify the restricted max, applied
only to hollowcore+CLT floor groups, reproduces the hand-calculated -18.8%/-7.3%/-5.1% results
before rerunning the full pipeline again.

## Items 4-5, floor_rebar_mass family — unchanged from last checkpoint, not started.

## Current metrics

Unchanged from commit `235ee03` since the attempted fix was reverted: 92 comparable observations,
MAE 21.8%, in-band 54.3% (50/92). 232 tests pass. Warneford reruns to confirm reversion were
launched at checkpoint time; if `outputs/final_runs/warneford_*.log` timestamps are newer than this
file, check they reproduce the known-good W20=-5.3%/W48=+7.0%/W68=-5.1% before trusting the table.
