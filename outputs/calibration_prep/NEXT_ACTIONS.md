# Continuation checkpoint

**Resume from commit:** `8c69fb9` plus this checkpoint commit (working tree has no code changes
pending — this sub-pass was diagnosis-only on a new lead, nothing implemented yet).

## New lead found this sub-pass: floor slab depth selection stuck at 250mm regardless of span

Triaged `floor_concrete_mass` (3 Warneford rows: W01, W33, W53). All three predict **exactly
3414.0t**, regardless of floor system (RC flat slab vs 2-way) or span (6.6m, 7.5m, 9.0m):
- W01 (RC Flat Slab, 6.6m): ref 3073.0t, pred 3414.0t, +11.1%
- W33 (2-Way RC Slab, 7.5m): ref 2731.2t, pred 3414.0t, +25.0%
- W53 (2-Way RC Slab, 9.0m): ref 3072.6t, pred 3414.0t, +11.1%

This matches the **P04 "two-way slab span dimension"** item flagged in the very first audit of this
whole engagement (original `final_calibration_report.md`, before any of this session's fixes) —
apparently never actually resolved despite being identified early on.

**Root cause candidate identified but NOT fixed — traces into a large, shared span-check function.**
Checked `outputs/final_runs/warneford_7.5/components/floor/candidates_floor.csv`: the catalogue
genuinely HAS thinner options that should fit (`ec_cip_twoway_200_*` rated `max_span=7.5`,
`ec_cip_twoway_225_*` rated `max_span=9.0` — see `inputs/canonical/floor_variants.csv`, filter
`floor_variant_id` starting `ec_cip_twoway`). All candidate depths (200/225/250/275/300mm) ARE
present in the candidate pool at 7.5m, but `demand_span_m` / `eval_span_x_m` / `eval_span_y_m` on
EVERY one of them reads **6.6**, not 7.5 — i.e. the same class of bug already fixed twice this
session (secondary-beam layout in `assembly_summary.py`, commit `1c2699d`) is present a third time,
in a different module, for floor candidate generation itself.

`pass_overall` is `False` for all three depths at this span (200/225/250mm all fail — checked via
`pass_total_load=False` for all), which is why the selection falls back to something else (250mm)
rather than correctly picking 200mm. Need to determine why `pass_total_load` fails even at the
(wrong) 6.6m span before fixing the span-sourcing bug, since fixing span alone might not restore a
passing candidate if load capacity is a separate, also-broken check.

**Exact code location traced so far:** `edca_code/scripts/run_edca.py`, the big per-component
candidate-filtering function (search for `d["demand_span_m"] = bay_span_x_m if (component ==
"column" ...` around line 1611 — this correctly reads `span_req`, computed at line 1283 as
`max([float(s) for s in span_values], default=0.0)`). `span_req` SHOULD be 7.5 for this run (control
file `setup/control_files/control_file_warneford_7.5.yaml` has `SPANS: range: [7.5]`, confirmed by
the run log showing `[INFO] [span] Evaluating spans: [7.5]`), but the observed `demand_span_m=6.6`
on floor candidates says otherwise. **Not yet determined:** whether this function is called once per
span value from a caller that's iterating a STALE/wrong span list specifically for the floor
component, or whether `span_values`/`span_req` is being overwritten somewhere between
computation and use, or whether there's a *different* code path entirely for two-way/flat-slab
floor candidate generation that doesn't go through this shared function at all (there is a separate,
older `edca_code/scripts/core/gravity_systems.py::filter_systems` with its own `max_span` handling
and a "panel-span bypass" for `beam_requirements=="secondary"` rows at line ~296-307 that fully
skips the span check for two-way slabs — this may be the ACTUAL path taken, not the run_edca.py one
traced above; check which one candidates_floor.csv actually reflects by adding a temporary debug
print / checking call order in run_edca.py before assuming either one is "the" bug).

**Exact next step:** before writing any code, add a one-line debug print (or use an existing debug
flag) in both `run_edca.py`'s span-check block (~line 1297) and
`gravity_systems.py::filter_systems`'s span-check block (~line 290) to determine which one actually
executes for `ec_cip_twoway_*` / `ec_cip_flatplate_*` rows during a `warneford_7.5` run, and what
`span_req`/`min_span_required` value each one sees at that point. Do not guess; the two candidate
call sites disagree in this file's analysis and only one can be authoritative.

## Item 1 (steel columns) — COMPLETE, unchanged from last checkpoint.

## Item 2 (timber columns) — confirmed evidence-exhausted, unchanged from last checkpoint.

## Item 3 (family sweep) — floor_concrete_mass now actively being traced (see above, not yet fixed).
`beam_steel_mass` (5 rows) still has the untested point-load-vs-UDL hypothesis for W18/W21/W49 (see
checkpoint `f6913e9`). `floor_rebar_mass` (4 rows, mixed signs, no single fix) not investigated
further.

## Item 4 (secondary-beam residual) — unchanged, deflection ruled out, full reconstruction table not
assembled.

## Item 5 (final regeneration) — all 8 manifests are fresh as of commit `84c8be5`
(no code changes since then to invalidate freshness). 232 tests pass.

## Current metrics (unchanged since commit `8c69fb9`, no code changes this sub-pass)

92 comparable observations, MAE 21.2%, in-band 57.6% (53/92). Warneford: 76 obs, 16.5% MAE, 61%
in-band.
