# Continuation checkpoint

**Resume from commit:** `718bf94` plus this checkpoint commit. No code changes this sub-pass —
scoped the blast radius of the catalogue capacity defect found last sub-pass; it is much larger
than originally flagged and is now the single highest-leverage remaining item.

## HIGHEST PRIORITY: EC concrete floor catalogue LL/SDL rating cap — affects a 6-row cluster plus
## 4 more scattered rows, not just the 3 originally flagged

Ran the requested cross-family check. Result: `ec_cip_flatplate`, `ec_cip_dropflat`, and
`ec_pt_flatplate` do NOT show the same non-monotonic/scrambled pattern as `ec_cip_twoway` (their
`ll`/`sdl` are internally consistent — constant across all depths within each family, a plausible
rating-class convention). But **all of them are capped at a maximum rated LL of 3.0-4.0 kPa**
(`ll` = 305.91 or 407.89 kg/m² = 3.0/4.0 kPa), while the Assembly_EC/Laboratory_EC occupancy used
throughout Warneford demands **5.0 kPa**. So `pass_total_load` fails for every EC poured-concrete
floor candidate regardless of depth, across ALL of: `ec_cip_flatplate`, `ec_cip_dropflat`,
`ec_cip_twoway`, `ec_pt_flatplate`. `ec_cip_twoway` additionally has genuinely scrambled/duplicated
values, but that's a secondary issue on top of the shared rating-cap problem.

**Scoped the real impact**: grouped Warneford observations by `design_option` for the RC/PT slab
family. Found `design_option == "2Way RC Slab 6.6x9.0"` is now **entirely out-of-band across all 6
of its components** (W53 floor_slab +11.1%, W54 floor_rebar -23.3%, W55 primary_beam +20.0%, W56
beam_rebar +36.4%, W57 column +11.0%, W58 column_rebar +10.0%) — the floor depth/capacity selection
cascades into every downstream quantity for that design option since floor self-weight and
tributary demand feed beam/column sizing. Plus W33 (2-way, 7.5m, floor_slab +25.0%), W60 (PT, 9.0m,
floor_rebar -28.7%), W62/W63 (PT, 9.0m, column/column_rebar +11.0%/+10.0%) elsewhere. **That's 10
observations potentially explained by one root cause** — by far the highest-leverage item
remaining in this whole exercise, well above `beam_steel_mass`'s 5 rows.

Note: W57, W58, W62, W63 are only marginally outside the band (10.0%-11.0%, i.e. within
0.005-1.0 percentage points of passing) — these may resolve automatically as a side effect of
fixing the floor capacity issue without needing separate attention.

**Still not fixed, and should not be fixed without real source data**: this needs either (a)
authoritative EC2 two-way/flat-slab span-depth-capacity tables to correct the catalogue `ll`/`sdl`
values (attempted no websearch yet this sub-pass — unlike the UK UB steel Ixx values sourced
earlier this session, RC slab capacity depends on reinforcement ratio/concrete grade/EC2 partial
factors, not a single universal published number, so a naive websearch is less likely to produce a
directly-usable, verifiable number — evaluate carefully before trusting any source found), or (b)
implementing an actual EC2 two-way/flat-slab moment-capacity code-check analogous to the existing
`_rc_beam_code_check_rows` for beams (searched for an equivalent RC slab code-check function this
sub-pass — none exists; floor slab selection relies entirely on the static catalogue `ll`/`sdl`
fields with no dynamic calculation). Option (b) is more defensible (a real code check beats
corrected-but-still-static catalogue numbers) but is a substantially larger implementation than
anything attempted so far this session.

**Recommendation for whoever resumes this:** given the leverage (10 rows) versus the effort (a
real engineering feature, not a quick fix), this is worth dedicating a full focused pass to rather
than treating as one more item in the family sweep. Do not attempt a partial/rushed version.

## Items 1, 2 — unchanged, complete/evidence-exhausted.

## Item 3 (family sweep) — floor_concrete_mass fully root-caused and scope-quantified (see above,
not fixed). `beam_steel_mass` point-load-vs-UDL hypothesis still untested. `floor_rebar_mass`,
`beam_rebar_mass`, `column_concrete_mass`, `column_rebar_mass`, `beam_concrete_mass`,
`beam_timber_mass` not triaged in detail (note several of these families' remaining out-of-band
rows, e.g. W54/W56/W58/W60/W62/W63, ARE the same 2Way-9.0m / PT-9.0m cluster just identified above
-- re-run the triage query after any floor-capacity fix lands, since fixing that one thing will
likely clear most of these other "families" too without separate work).

## Item 4 (secondary-beam residual) — unchanged, deflection ruled out, full reconstruction table
not assembled.

## Item 5 — all 8 manifests fresh as of commit `84c8be5`. 232 tests pass. No changes this sub-pass.

## Metrics (unchanged since commit `8c69fb9`)

92 comparable observations, MAE 21.2%, in-band 57.6% (53/92).
