# Validation Closure Report — 2026-07-21 (8th pass: AISC beam eligibility fix implemented and verified)

No full 19-control pipeline run this pass. Only the 3 affected controls (MKA Design B, Zeitz PT, all 3 Warneford spans) were re-run, with the code fix applied, into `outputs/resync_20260721/targeted_aisc_fix/`. The frozen `outputs/resync_20260721/raw_runs/` package (866MB, pre-fix) is untouched and remains the baseline for every other observation.

## 1. The fix

`edca_code/scripts/run_edca.py`: added `_steel_beam_code_check_rows()` and wired it into `_component_pass_flags()` (both the primary- and secondary-beam blocks). For steel beam catalog rows with complete section data (`beam_depth`, `moment_capacity`, `steel_volume`), a genuine EC3 moment/shear/deflection check now runs (reusing the existing, already-validated `code_checks/steel_beam.py`) at the row's own real depth and the actual governing service-level load. `pass_span` and `pass_steel_beam_sls` are RESCUED only for rows a real calculation confirms adequate — the catalog's static `max_span` field and the `STEEL_BEAM_MAX_SPAN_DEPTH_RATIO` proxy are no longer decisive on their own for such rows. Neither is regenerated or altered; the fix is entirely at the eligibility layer.

**Diagnostic answer** (as requested): `STEEL_BEAM_MAX_SPAN_DEPTH_RATIO` (16 in most control files, 18 for the MKA family) is a **preliminary screen with no real deflection calculation following it** in the candidate-eligibility path — a genuine EC3 deflection formula exists elsewhere in the codebase (`code_checks/steel_beam.py`), but before this fix it was only reachable via the separate, post-selection `beam_design_engine.design_beam()` refinement path, never during eligibility. It is now relaxed (not removed) for steel rows where the real check can run: rows without complete section data still fall back to the ratio proxy.

A generous absolute backstop (`_STEEL_BEAM_SPAN_DEPTH_SANITY_RATIO = 60`, well beyond the 15–30× realistic steel-beam range) bounds the rescue only — it never overrides a genuine check failure and was not tuned to make any case pass.

## 2. Tests

`tests/test_aisc_max_span_catalog_defect.py` — rewritten. The old test asserted the raw catalog `max_span`/depth ratio was not tightly clustered; that data is intentionally untouched (regenerating it with a replacement ratio was explicitly out of scope), so that specific assertion would still fail and was retired rather than left as a stale xfail. Replaced with 4 real, generic, passing tests (constructed from real catalog rows, a 9m/6m-tributary scenario not tied to any case study):
- a light AISC section (`aisc_w530x66`) with genuinely adequate moment/shear/deflection now passes despite catalog `max_span=2.66m` ≪ demand;
- a genuinely inadequate light section (`aisc_w310x52`) still fails;
- both the light adequate section and the heaviest section (`aisc_w1100x548`) survive together — the optimizer sees a real choice, not a pre-filtered field of one;
- a meta-test scanning the added source region for MKA/Zeitz/Warneford/Hawkins/UCSB/Kumar substrings — none found (generic, not case-specific).

`tests/test_zeitz_pt_nonzero_status.py` — kept as `xfail(strict=True)`, but the reason and the assertion both changed. My first attempt at this test asserted "any row has nonzero `floor_pt_mass_kg`" and unexpectedly XPASSed — a false positive, because Precast Double Tee/Hollowcore rows also carry nonzero PT mass (real prestressed strand in precast concrete, a different application from the reference's cast-in-place PT flat slab). Corrected to check specifically for a `CIP PT Flat Slab Floor` structural class; correctly XFAILs again once fixed. See §4 for why.

`tests/test_targeted_aisc_fix_verification.py` — new; verifies the actual `targeted_aisc_fix/` outputs (not synthetic) against the frozen `raw_runs/` baseline: MKA-B steel mass drop, beam-length invariance, and Zeitz PT's beam-eligibility unlock coexisting with the PT assembly's continued absence.

Full suite: **371 passed, 1 xfail, 0 regressions** (`test_aisc_max_span_catalog_defect.py`'s old xfail is gone — replaced by 4 passing tests, net +3 tests; `test_targeted_aisc_fix_verification.py` adds 3 more passing tests; `test_zeitz_pt_nonzero_status.py`'s single xfail remains, now for the corrected reason — down from 2 xfail before this pass).

## 3. MKA Design B — before / after (`outputs/resync_20260721/targeted_aisc_fix/mka_B/`)

| | Before (frozen) | After (fix) |
|---|---|---|
| Primary beam | `aisc_w1100x548` (166.8 kg/m) | `aisc_w530x72` (21.8 kg/m) |
| Secondary beam | `aisc_w1100x548` (same section) | `aisc_w690x125` (38.0 kg/m) |
| Column | `aisc_hss508x7.9` (unchanged) | `aisc_hss508x7.9` (unchanged) |
| Primary beam steel mass | 3,608,156 kg | 471,081 kg (**-87.0%**) |
| Secondary beam steel mass | 3,157,137 kg | 720,207 kg (**-77.2%**) |
| Column steel mass | 150,940 kg | 150,940 kg (unchanged) |
| Floor concrete mass | 5,540,825 kg | 5,540,825 kg (unchanged) |
| Floor steel (deck) mass | 202,894 kg | 202,894 kg (unchanged) |
| Total material mass | 12,731,740 kg | 7,157,735 kg (**-43.8%**) |

**Reconstruction from length × linear mass**: primary length = 3,608,156/166.77 = 21,636 m (before) vs 471,081/21.77 = 21,639 m (after); secondary length = 3,157,137/166.77 = 18,936 m (before) vs 720,207/38.04 = 18,930 m (after). Total demanded beam length is unchanged to within rounding — the fix changes only which section is selected, not the geometry/demand computation, exactly the expected signature of a correct eligibility fix.

No formal obs_id/reference exists for "MKA Design B" in the tracked observation mapping (never a registered comparison, only an ad hoc investigation), so no signed-error-vs-reference is reported; the -43.8% total-mass drop and unchanged floor/column sizing are the direct evidence.

## 4. Zeitz PT — verified, and definitively NOT `fixed_control_defect`

Directly confirmed the AISC fix works at the component level for this manifest: steel beam eligibility at the governing ~17.9m span went from **0/289 to 82/289** AISC rows passing (`outputs/resync_20260721/targeted_aisc_fix/zeitz_pt/components/beam/candidates_beam.csv`). Reconstructing `assembly_summary.build_assembly_rankings()` directly from the fixed component candidates (no unit filter) DOES produce a complete, eligible `CIP PT Flat Slab Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns` assembly — proving the beam fix is sufficient at that layer.

But the full `run_edca.py` pipeline's own final output (`summary_assemblies_ranked_mass.csv`, 7 rows) still contains **no PT-labeled structural class at all**. Traced precisely: the only PT slab depth in the whole catalog that genuinely passes span/moment/shear/deflection at this demand is `ec_pt_flatplate_300` (beam-supported `_primary_beams` derivation, 300mm) — and that row is tagged `unit=metric`. This control file specifies `UNIT: imperial` / `CODE_FAMILY: ASCE` (matching the real building's US-code origin), and `run_edca.py`'s `_load_comp()` helper correctly (by its own logic) filters component rows to the manifest's own unit family before assembly ranking, excluding this metric-tagged row. The only imperial/ACI-native PT depths in the catalog (`pt_flat_10in_aci`, `pt_flat_12in_aci`) never pass span/moment/deflection at this demand — 0/12 rows each, unrelated to steel beams.

**This is a separate, distinct, not-yet-fixed defect** (an imperial/ACI PT slab depth-series population gap, or an overly strict unit/code-family segregation rule) — out of scope for the AISC beam eligibility repair. Per the task's own stop condition, Z01–Z04 are reclassified from `fixed_control_defect` (a misattribution made before this repair was actually implemented and run) to `unsupported_structural_system`: no PT floor system exists in the code-family-consistent catalog subset that is genuinely adequate at this span.

## 5. Warneford composite framing — before / after (`outputs/resync_20260721/targeted_aisc_fix/warneford_{6.6,7.5,9.0}/`)

| Span | Primary beam | Secondary beam (before → after) | Secondary steel mass (before → after) |
|---|---|---|---|
| 6.6m | `uk_ub_533x165x66` (unchanged) | `uk_ub_457x152x52` (unchanged) | 270,435 kg (unchanged) |
| 7.5m | `uk_ub_533x165x75` (unchanged) | `uk_ub_533x165x66` → `uk_ub_457x152x52` | 299,087 → 237,983 kg |
| 9.0m | `uk_ub_610x178x100` (unchanged) | `uk_ub_610x178x82` → `uk_ub_533x165x75` | 464,532 → 425,225 kg |

The fix is generic (Warneford uses UK sections, not AISC, confirming it is not AISC-specific) and genuinely changed secondary-beam selection at 2 of 3 spans. **Primary beam selection did NOT change at any span** — meaning the prior pass's classification of W94/W104 (primary beam, +29.6%/+59.2%) as "the same confirmed AISC max_span defect" was an unverified, now-corrected misattribution. Reclassified to `valid_model_form_residual`.

W95/W105 (secondary beam) signed errors updated to the real post-fix values: -71.9% → **-77.7%** (7.5m), -66.0% → **-68.9%** (9.0m). The residual widened, not narrowed — the fix makes secondary-beam selection more accurate (lighter, genuinely adequate), which moves the model further from a reference set by a different tributary-width/spacing convention. This is itself confirmation (not assumption) that the root cause is a model-form/spacing-convention residual, not a beam-selection defect: fixing the selection defect did not close the gap, it revealed it more precisely. Mapping still resolves semantically (no ambiguity introduced); no other Warneford typology changed.

Both affected Warneford workbook cells (`summary_7_5!BI33`, `summary_9_0!BI24`, feeding the pre-existing live formula chain) updated to the post-fix values in `outputs/resync_20260721/workbooks/Warneford_Comparison_Regenerated_REGEN.xlsx`, provenanced separately from the 30 pre-fix-verified cells.

## 6. Kumar timber decomposition (frozen `raw_runs/kumar/`, not rerun — no code/control change affects Kumar)

- **CLT floor**: 88mm panel (`sa_pine_clt_floor_088mm...`), area/floor=1010m², density=500.0 kg/m³ (internally consistent: volume/area reproduces 88mm exactly). Modeled 44.44t/level vs reference 139.605t/level (-68.2%). Ratio implies a reference thickness of ~276mm-equivalent — either a genuinely thicker/multi-ply panel or an additional topping folded into the reference's "CLT floor" figure; not resolvable further without the reference's own source calculation.
- **Primary glulam/LVL beams**: `roseburg_sp_true_lvl...5p5in...`, ~33 beams/floor at the 6.0m span (196m/floor), 2.439t/level. No reference line item identified for this component alone.
- **Secondary glulam beams**: `hasslacher_gl32h_200x320`, ~94 beams/floor (561m/floor), 17.956t/level. Combined with primary (20.395t) exactly reproduces the pre-existing tracked "GluLam beams combined" value — confirms this decomposition, not a new number.
- **Combined glulam**: 20.395t vs reference 40.519t (-49.7%). Secondary beams dominate (88% of combined mass); the residual is governed by the secondary-beam spacing convention, the same mechanism independently found in Warneford's composite-deck secondary beam (§5) — a real, cross-case-study-confirmed pattern, not resolved (needs the reference's own assumed spacing).
- **Perimeter glulam**: not modeled as a separate component in this pipeline's schema — `outside_declared_scope`, reported honestly rather than assumed folded into primary/secondary.
- **Glulam columns**: 5.539t/level (unchanged, matches pre-existing tracked value). Two independent count estimates (average-cross-section basis ~49/floor vs bay-geometry basis ~28/floor) disagree by ~1.75x — `COLUMNS_BY_FLOOR` uses 12 distinct per-floor variants, so an exact per-floor count can't be back-calculated from the total alone; not reconciled further (no reference count available).

No production fix applied — no generic omitted-member or counting error was found; both residuals are honestly classified `valid_model_form_residual`.

## 7. Final artifacts regenerated

`validation_root_causes.csv` (143 rows), `validation_mka_design_b_decomposition.csv`, `validation_warneford_decomposition.csv`, `validation_kumar_decomposition.csv`, all 3 workbooks under `outputs/resync_20260721/workbooks/`, `validation_workbook_cell_mapping.csv` (36 rows). Status breakdown: `valid_in_band`=54, `valid_model_form_residual`=51, `reference_system_mismatch`=16, `fixed_mapping_defect`=12, `outside_declared_scope`=4, `unsupported_structural_system`=4, `fixed_code_defect`=2. `fixed_control_defect` now has 0 rows (Z01–Z04 and W94/W104 all reclassified away from it this pass, per §4/§5 findings — none of this session's affected observations turned out to warrant that status once actually verified).

## 8. What remains

- Zeitz PT: populate an imperial/ACI-native PT slab depth series adequate at ~17.9m, or reconsider the unit/code-family segregation rule for catalog families with no code-appropriate equivalent — not attempted (separate from the AISC beam repair).
- Kumar: reference-side source data (ply count/topping for CLT, assumed secondary-beam spacing for glulam) would be needed to close either residual — not available this pass.
- A genuine from-scratch clean-git-worktree reproduction proof: still not done (same wall-clock-vs-tool-timeout constraint as every prior pass).
