# Continuation checkpoint

**Resume from commit:** `8f7bfbd`. Slab code-check item is now genuinely closed (engineering
scope documented, PT/punching-shear gaps fixed defensively, hand-verified comparison tests added).
Do not reopen it without new evidence. Next: floor/beam rebar-intensity family (started, one
hypothesis ruled out this sub-pass, no code change yet).

## Slab code-check item — CLOSED

All 6 review items addressed and tested (commit `8f7bfbd`):
1. Slab-specific b_m/cover/bar-diameter confirmed (not beam defaults).
2. Two-way action representation documented explicitly as a conservative one-way design-strip
   method against the governing span, NOT direct-design/equivalent-frame/coefficient method.
3. Punching shear confirmed absent; flat-plate/drop-panel (beamless) systems now explicitly
   EXCLUDED from the rescue rather than mislabeling a flexure-only check as complete.
4. As_min/As_max and EC2 7.4.2 deflection confirmed inherited from `check_rc_beam`.
5. **Found and fixed a real correctness bug**: PT slabs were not excluded (material_family alone
   doesn't distinguish them from ordinary RC). Now gated on `pt_volume > 0` directly.
6. Added 3 hand-calculated moment-demand comparison tests at 6.6/7.5/9.0m (independently re-derives
   CCIP coefficients from the EC2 load combination and checks `check_rc_beam`'s output against
   them) plus 9 more targeted tests. 12 tests total in `tests/test_rc_slab_code_check.py`, all
   passing. 244 total tests pass. Verified via fresh Warneford reruns: W33/W53 unchanged (still
   exact matches), W01/W59-W63 unchanged (confirms the new exclusions don't regress anything in
   this dataset while closing a real validity gap for future case studies).

**Do not merge any catalogue-level "monotone envelope" patch for the ll/sdl fields.** The
production-path check is the authoritative remedy per explicit instruction. `inputs/canonical/
floor_variants.csv` and `inputs/source/presets/systems/floor_systems.csv` currently have large
uncommitted changes in the working tree from a parallel process (confirmed not from any commit in
this session's history) -- do not `git add` or commit these files. Spot-checked the live disk
values for `ec_cip_twoway` and confirmed they are still the original (uncorrected) non-monotonic
data, so the production check is still doing the real work, not a patched catalogue underneath it.

## Rebar-intensity family — investigation started, one hypothesis ruled out, no fix yet

**Current out-of-band Warneford rows by field** (re-triaged post slab-fix; counts have shifted
from the last checkpoint): `beam_steel_mass` (5), `floor_rebar_mass` (4: W02 +16.9%, W06 -22.6%,
W54 -31.5%, W60 -28.7%), `beam_rebar_mass` (2), `floor_concrete_mass` (1, likely W01, already
explained as genuinely-correct-at-250mm), `beam_concrete_mass` (1), `column_concrete_mass` (1),
`column_rebar_mass` (1), `beam_timber_mass` (1).

**Hypothesis tested and RULED OUT**: reuse `check_rc_beam`'s real `rebar_volume_m3_per_m` output
(the same production-path-check-replaces-static-catalog-field pattern that fixed slab depth
selection) for floor rebar mass. Checked for W54 (2-way, 9.0m, now-correct 225mm depth): the real
check's rebar volume (0.001334 m3/m2) is LOWER than the catalogue's static value (0.001571 m3/m2)
that's already being used -- using the real-check value would make W54 WORSE (currently -31.5%,
needs +46% more rebar, not less). This rules out "the static catalogue rebar_volume under-states
what a basic EC2 flexural calc requires" as the explanation. The catalogue is already more
conservative than a bare-bones EC2 calc here.

**Signs still disagree** (W02 +16.9% over, W06/W54/W60 negative/under), ruling out a single
multiplier fix -- same conclusion as before the slab fix, re-confirmed with the post-fix row set.

**Untested next hypotheses, in order of plausibility:**
1. **Detailing uplift, like the column rebar fix** (commit `4d8d5b9`, 1.60x multiplier for
   anchor tails/lap zones/practical bar rounding) -- but that fix worked because ALL affected
   column rows were consistently under-predicted; floor rebar's mixed signs mean a blanket uplift
   would fix the negative rows while making W02 (+16.9%, already over) worse. Check whether W02 is
   a fundamentally different case (different design_option/material) that could be excluded from a
   targeted uplift, or whether the "over" direction for W02 has its own separate, unrelated cause
   worth understanding before applying any multiplier to the rest.
2. **Minimum reinforcement / distribution steel not counted**: EC2 slabs need secondary
   (distribution) reinforcement perpendicular to the main span direction, typically ~20% of main
   steel (EC2 9.3.1.1(2)). Check whether the catalogue's rebar_volume already includes this or
   only counts main-direction steel -- if only main-direction, that's a real, globally-applicable,
   quantifiable ~20% uplift candidate for slabs specifically (not beams/columns), worth checking
   against W54/W60's required +46%/+40% gap before assuming it's insufficient on its own.
3. **Check whether the SAME kind of static-field defect (non-monotonic/scrambled) that corrupted
   ll/sdl also affected rebar_volume for OTHER families** (ec_cip_flatplate, ec_pt_flatplate,
   ec_cip_dropflat) even though ec_cip_twoway's rebar_volume itself looked internally consistent
   (monotonically increasing with depth, checked this sub-pass) -- do not assume the other three
   families are clean without checking them directly, the way the ll/sdl check was extended across
   families last session.

## Other remaining items, unchanged priority order from last checkpoint

`beam_steel_mass` (5 rows, point-load-vs-UDL hypothesis untested), secondary-beam residual (8 rows,
deflection ruled out), timber columns (evidence-exhausted), Hawkins glulam over-prediction (+244%,
not yet investigated beyond being surfaced), MKA/UCSB/Kumar deeper reconciliation (not started
beyond the MK04/Hawkins fixes already committed).

## Metrics (unchanged since commit `90b864a` -- the PT/beamless scoping fix this sub-pass changed
no currently-tracked observation's value, confirmed via rerun)

92 comparable observations, MAE 20.8%, in-band 62.0% (57/92). 244 tests pass. All 8 manifests
fresh as of the Warneford rerun at commit `8f7bfbd` (non-Warneford 5 case studies fresh as of
commit `c2e58c7`/`90b864a` -- no code touching them changed since, so still valid).
