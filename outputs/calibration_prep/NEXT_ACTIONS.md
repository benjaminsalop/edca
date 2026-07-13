# Continuation checkpoint

**Resume from commit:** `084e29e` (no new code commits this sub-pass — diagnosis only, see below).

## Item 3 (Warneford family sweep) — in progress

Ran the triage command from the previous checkpoint. `out_of_band_open` Warneford rows by
`edca_field`: `beam_steel_mass` (5), `floor_rebar_mass` (4), `floor_concrete_mass` (3),
`column_steel_mass` (3, now resolved/improved by the item-1 standardization fix — table not
yet re-synced, see below), `beam_rebar_mass` (2), `column_concrete_mass` (2), `column_rebar_mass`
(2), `beam_concrete_mass` (1), `beam_timber_mass` (1).

### beam_steel_mass (5 rows: W18, W21, W49, W66, W69) — real lead found, NOT implemented, do not skip re-testing it

Pattern: under-predicted at 6.6/7.5m spans (-24.7%, -26.0%, -39.5%), over-predicted at 9.0m
(+24.2%, +18.7%).

**9.0m over-prediction (W66, W69) — explained, no fix needed.** Hand-checked: the next-lighter
catalogue UB below the selected one (uk_ub_610x178x92 for W66) fails the moment demand by name
(M_dem ≈ 974.7 kNm vs capacity 891.2 kNm), forcing the jump to the next available size, which
passes with only ~1.6% spare capacity. This is genuine catalogue-step discretization, not a bug —
document as Category B (residual, no further defensible repair) and move on. Do not re-litigate.

**6.6/7.5m under-prediction (W18, W21, W49) — real quantified deflection failure, but UNRESOLVED
due to load-combination ambiguity.** Hand-computed real deflection (δ = 5wL⁴/384EI) using verified
UK Blue Book Ixx values (457x152x60=25500cm⁴, 457x152x52=21400, 533x165x66=35000, 610x178x82=55900,
610x178x100=72500 — all confirmed via cad-steel.co.uk in this session) against an L/360 total-load
SLS check: **all 5 rows fail, at 137%-170% utilization**, including the two 9.0m rows that are
already over-predicted under the current ULS-only check. This is the problem: if primary beams
really are deflection-governed and a deflection check is added, it would make W66/W69 (already too
heavy) even heavier, while correctly fixing W18/W21/W49. That is inconsistent unless my SLS load
assumption is wrong.

**What was NOT resolved: which load-combination convention is correct.** I used
`demand_total_unfactored_kpa` (total unfactored G+Q) with an L/360 limit. Two other conventions
would give materially different (probably passing, not failing) results and need to be tried before
touching code:
  1. Live-load-only L/360 (the more common convention — total-load deflection is usually checked
     against L/240 or L/250, not L/360). Live load fraction ≈ total/3 per the g:q≈2:1 split already
     used elsewhere in this codebase (see loads.py) — recompute with `w_LL = (demand_total_unfactored_kpa/3) × trib_width` and limit L/360.
  2. Total-load L/240 (twice the L/360 limit used above) — recompute utilization at half the values
     reported here (69%-85%) and check if that's consistent across all 5 rows including W66/W69.

**Exact next step:** recompute the 5-row deflection table under both conventions above before
deciding whether to implement anything. If either convention makes W66/W69 pass (or nearly pass)
while W18/W21/W49 still fail, that's the right basis for a real code change (add an actual I-based
deflection check to `_filter_beams_sw` in `edca_code/scripts/core/assembly_summary.py`, scoped only
to the ~15 unique UB variants actually selected across Warneford — do NOT bulk-populate the full
5362-row catalogue; that was already correctly rejected once this session for lack of justification,
and now IS justified but only for primary beams, only for the variants in play).

### floor_rebar_mass (4 rows: W02, W06, W54, W60) — no clean single-cause hypothesis found yet

Signs don't agree (W02 RC-flat +16.9%, W06 2-way -22.6%, W54 2-way -23.3%, W60 PT -28.7%), so a
single multiplier (like the column-rebar detailing-uplift fix in commit `4d8d5b9`) cannot fix all
four without making W02 worse. Not investigated further — each may need its own slab-system-specific
tracing of catalog `rebar_volume` provenance. Not started.

### Not yet even triaged: floor_concrete_mass (3), beam_rebar_mass (2), column_concrete_mass (2),
column_rebar_mass (2), beam_concrete_mass (1), beam_timber_mass (1)

Note: `column_rebar_mass`/`column_concrete_mass` here are the RC frame rows already noted as small
(<11%) in earlier audit cycles — verify they're genuinely still `out_of_band_open` (borderline, e.g.
W58/W63 at 25-31% for `column_rebar_mass`) before spending time on them; some may already be
addressed by other fixes and just need the observation table re-synced.

## Item 1 status update

Steel-column standardization (commit `5256fba`) is live and verified; the observation table
(`final_corrected_observation_table.csv`) already reflects it (W20/W48/W68 in_band, W23/W51/W71
out_of_band_open at -41.1%/-26.5%/-25.0%). The open sub-question from the last checkpoint (why does
Steel-with-CLT lag Steel-with-Hollowcore after standardization) is STILL open — not investigated
this sub-pass. Hypothesis to test next: compare axial demand (`uls_area_load_kpa` × bay_area ×
storeys) between the two floor-type pairings at the same span to see if CLT's lighter self-weight
is feeding a lower column demand than hollowcore's, independent of the schedule-standardization fix.

## Item 2 (timber columns) — unchanged from last checkpoint, still open, not touched this sub-pass.

## Items 4-5 — unchanged from last checkpoint, not started.

## Current metrics (unchanged since last checkpoint, commit 01d3e96/084e29e)

92 comparable observations, MAE 21.8%, in-band 54.3% (50/92). 232 tests pass.
