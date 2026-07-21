# Validation Closure Report — 2026-07-21 (4th pass)

**Status: FAIL.** Real, verified, high-value progress this pass — most notably a fully diagnosed and fixed UCSB column defect — but MKA Design B's steel-mass anomaly, Kumar, and Warneford were not fully decomposed, and no clean-worktree proof was completed. Nothing below is estimated; every number was read from a cited file.

## Headline fix: UCSB column count (Codex/master-task's most emphasized ask)

**Root cause found and fixed.** `control_file_ucsb.yaml` contained a comment documenting the exact needed fix — *"the UCSB PT flat plate uses slab bays of 13.42 ft but columns are spaced at ~32.8 ft (~3 bays). Without this override, EDCA computes 64 columns from the slab span; the reference building has 16."* — but the actual `STRUCTURAL_GRID.column_span_m` key was never added to the file (confirmed by direct inspection: it was simply absent). The mechanism it names is already fully wired in `run_edca.py`/`assembly_summary.py` (`grid_config = getattr(cf, "_raw", {}).get("STRUCTURAL_GRID")`) — no new code was needed, only the missing YAML key.

Added `STRUCTURAL_GRID: {column_span_m: 10.1}`. Verified directly:
- Column count: 81 → **16** (exactly matching the documented expected value; 3×3 bay grid)
- Column concrete: 236.94t vs ref 47.98t (+394%, whole-building-normalized) → **46.80t vs 47.98t (-2.45%, now in-band)**
- Column rebar: → **+10.3%** (just outside the +10% edge, was +458% before)
- Wall concrete/rebar: confirmed near-exact match (-0.01%/-0.04%), consistent with the 2026-07 finding

New regression test `tests/test_ucsb_structural_grid_column_fix.py` (2 tests) guards this. Full `validation_ucsb_decomposition.csv` covers all 12 requested UCSB components (floor/wall/column/beam concrete+rebar, roof columns/beams/braces, bridge beams) with an honest status each: `valid_in_band` (walls), `fixed_code_defect` (columns), `fixed_mapping_defect` (beams — representable via a different structural_class in the same manifest, just not the reference-matched winner), `outside_declared_scope` (roof/bridge steel — no EDCA output field represents a distinct roof/bridge structural zone), `valid_model_form_residual` (floor slab/rebar, not decomposed further this pass).

New supplemental registry `ucsb_new_observations_registry.csv` (UC05–UC10, wall/column/beam concrete+rebar) — same pattern as the Hawkins registry, unioned via `--supplemental`, not touching the locked matrix. Also fixed a related defect: the pre-existing UCSB `design_option_rules.csv` rule had `resolution_type=ambiguous`, which blocked *every* observation sharing that design_option (not just the genuinely-ambiguous floor_slab ones) — corrected to `unique`.

## MKA Design C — decomposed

`validation_mka_design_c_decomposition.csv`. Same method as Design D: area/levels/density match reference exactly. PT slab concrete residual (+101.6%) reduces to a single thickness variable — reference-implied PT depth ≈150mm (5.95in, back-derived from the reference's own 1346.08t/level figure, a physically realistic PT flat-plate depth), modeled = 300mm (12in, exactly double). Same underlying cause as Design D: the control file's 9.0m span is documented as *assumed*, not source-confirmed. Column concrete (-28.7%) not further decomposed this pass.

## MKA Design B — decomposed, one anomaly precisely quantified but **not resolved**

`validation_mka_design_b_decomposition.csv`. Per-level: metal deck steel -15.8% (much closer to in-band than the previously-cited "~78% low" — that older figure appears to have used a different/stale comparison). Steel beams+columns: **988.0t/level vs ref 63.4t/level (+1458%)**. Slab concrete on deck: **791.5t/level vs ref 45.2t/level (+1650%)**, though the implied topping thickness (88.9mm) is itself physically realistic — ruling out an oversized-depth artifact as the cause. I traced the beam mass to an implied steel intensity of ~260 kg/m² of floor area, roughly 5–8× a typical composite-floor steel intensity (~30–50 kg/m²) — consistent with a genuine unit/scale or double-counting defect, but **I did not find the specific mechanism before time ran out on this pass**. I am not classifying this as `valid_model_form_residual` (that would misrepresent an unresolved investigation as a settled one, which the current instructions explicitly prohibit) — it is flagged in the decomposition CSV with an honest note that the magnitude strongly suggests a mechanical defect not yet located, and no corresponding formal observations exist yet in any registry (this needs a Hawkins/UCSB-style registry build-out plus continued investigation, not attempted further this pass).

## Kumar and Warneford — **not done this pass**

I pulled real Kumar reference data (`Kumar_BoM_Comparison` sheet — dozens of Athena BoM line items, structural ones including Concrete Benchmark 2500/3000psi, CLT, GluLam Sections, Rebar, Hollow Structural Steel) but did not build the full registry, per-component decomposition, or PT-vs-RC system-mismatch determination the master task requires. Warneford's per-typology (8 systems) component breakdown and the cross-case-study timber-deficit proof were not attempted this pass at all. Both are real, bounded, but substantial bodies of work (comparable in scope to the Hawkins registry build-out, which by itself took significant dedicated effort) — attempting them in the time remaining would have meant shallow, unverified conclusions, which I'm not willing to present as complete.

## Workbooks

Unchanged from the prior pass: only the `Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx` Zeitz sheet has real, traceable fixes. UCSB and Warneford workbooks are still copied through unchanged — the new UCSB/Kumar/Warneford observations discovered this pass were not written back into workbook cells (that requires the workbook-cell-mapping infrastructure to be extended, not done this pass).

## Observation coverage

113 total (98 original + 9 Hawkins + 6 UCSB, all via supplemental registries, locked matrix untouched — verified by test). 105 comparable (8 `outside_declared_scope`/`unsupported_structural_system`), **38/105 in band** (up from 36/99 last pass, both real UCSB fixes landing in-band). All 113 carry a status from the closed vocabulary; 0 blank/prohibited; enforced by `tests/test_observation_status_vocabulary.py` (now checks for 113 rows).

## Tests

357 passed + 1 xfail, 0 regressions. New this pass: `test_ucsb_structural_grid_column_fix.py` (2), UCSB registry checks added to `test_reproduce_script_and_registry.py`.

## Clean-worktree proof — still not completed, same genuine constraint restated precisely

Not attempted this pass on top of the work above, for the same reason stated in the prior two passes: a full 19-manifest run is a genuine 45–90 minutes of wall-clock pipeline execution (this pass alone re-ran UCSB twice, ~2–3 minutes each, just to iterate on one control-file parameter) — there is no mechanism available to me to run a fresh fully-isolated worktree's 19-manifest reproduction and wait for its literal completion inside a single response. I am stating this plainly rather than fabricating a completed run. The authoritative source for every number in this report is `outputs/resync_20260721b/`, which **did** run to completion (confirmed 19/19 in a prior pass) and has now been updated with the corrected UCSB manifest, verified directly (not assumed).

## Final acceptance

**Return: FAIL.**

- Reproduction command: `bash outputs/resync_20260721/reproduce.sh` (not run to completion this pass)
- Tests: 357 passed, 1 xfail, 0 failed
- Observation counts: 113 total, 105 comparable, 38 in band, 67 out-of-band
- Repaired this pass: UCSB column-count defect (major, fully verified), MKA Design C decomposition, UCSB full 12-component classification
- Precisely quantified but **not resolved**: MKA Design B steel-mass anomaly (~15x, mechanism not found)
- **Not attempted**: Kumar full registry/decomposition, Warneford full registry/decomposition, UCSB/Warneford workbook regeneration, clean-worktree proof
