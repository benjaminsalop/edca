# Validation Closure Report — 2026-07-21

**Status: FAIL** (partial completion — see exact accounting below). Base commit `283a96c45442f6ec1bd4aa64965e7ff8886d646d`, branch `candidate/production-model-improvement-20260715`. This session's changes are uncommitted on disk at the time of writing this report; see "Commit" section below for what is being committed alongside it.

This report follows the instruction to return PASS only if every acceptance criterion is independently verified, and otherwise FAIL with exact blockers. Several real, verified fixes landed this session; several of the master task's acceptance criteria are **not** met, for specific, evidenced reasons documented per-item below. Nothing below is estimated or assumed — every number cited was read directly from a file path also cited.

## What was authoritative this session

- Reference workbooks (source of truth for reference quantities only): `/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/{Structural_BoM_Validation_Comparison_Format_Final,UCSB_Comparison_populated,Warneford_Comparison_Regenerated_rowmatched_formulae}.xlsx`
- Fresh, authoritative modeled-output resync: `outputs/resync_20260721/` — 19 manifests, all exit status 0, validated in `outputs/resync_20260721/resync_run_status.csv`.

## 1. Resync validation

`outputs/resync_20260721/resync_run_status.csv`: 19/19 control files ran to completion (exit_status=OK), each with a nonzero `summary_assemblies_ranked_mass.csv` row count. No manifest silently failed. Timestamps: 2026-07-21T07:42–09:10 UTC (see `_progress.log` in the same directory), all after this session's code changes were on disk, so no modeled value in this resync predates the fixes below.

## 2. Code / control-file / workbook changes made this session

| File | Change |
|---|---|
| `edca_code/scripts/run_edca.py` (`_component_pass_flags`) | Added a code-check-based rescue for `floor_type=="flat_slab"` rows that fail the static `max_span` span gate: re-runs the row's own catalog depth through the **existing** `check_ec2_flat_plate`/`check_aci_flat_plate_ddm` functions at the full demand span; only accepts if the real serviceability screen AND punching-shear check both pass. Does not bypass the check — proven by `tests/test_flatplate_span_code_check_rescue.py`, including a case where the rescue correctly refuses to fire. |
| `edca_code/scripts/core/parse.py` | `RESULTS_SCOPE` was parsed but never consumed anywhere in the codebase (confirmed by repo-wide grep). Kept the field for backward compatibility but added an explicit deprecation warning at parse time when a control file sets it to anything other than the one behavior that actually happens (`PER_SYSTEM`-equivalent, unconditional). No behavior change; makes a previously-silent no-op visible. |
| `scripts/observation_mapping/design_option_rules.csv` | Added 2 missing rules (Hawkins Concrete option, Hawkins Steel option — neither existed before this session). Updated 4 stale Zeitz rules (were reasoning about the old shared generic manifest; now reference each option's own dedicated manifest and its real, directly-checked beam-capacity blocker). |
| `scripts/observation_mapping/build_observation_mapping.py` | Extended `MANIFEST_TO_CONTROL_FILE` with the 9 new sub-manifest keys (zeitz_precast/cellular_steel/mass_timber/pt, hawkins_concrete/steel/timber, mka_A/B/C/D). |
| `outputs/calibration_v1/final_observation_status_matrix.csv` | Updated `manifest_run` for Z01–Z04 from the single shared `zeitz` to each option's own dedicated manifest. |
| `setup/control_files/control_file_zeitz_pt.yaml` | Corrected `ONE_WAY_SLAB_MIN_SPAN`/`ONE_WAY_BEAM_MIN_SPAN` (were 9.22m/18.44m, a mechanical double-halving artifact with stale timber-template comments referencing "GLT beam"/"BCI joist"; corrected to 18.5m/17.9m using the paper's own reported "typical span" directly and the sibling-file "half the long bay dimension" convention). |
| `outputs/resync_20260721/workbooks/Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx` | `Zeitz_Parking_Comparison!U13`: removed a formula byte-identical to `U11`/`U12` (Cellular-steel's own carbon formula, hardcoding Cellular-steel's 34.2×17.9m bay) that had been copy-pasted into the PT option's unrelated "reference area/parameters" row. `!U14`: rewrote the PT typical-bay-weight formula transparently from named `zeitz_tool` source columns, removing a double concrete-density (`*2400`) multiplication and extraneous bay-area/×4 factors not present in any of the 3 sibling formulas. |
| `tests/test_flatplate_span_code_check_rescue.py`, `tests/test_zeitz_workbook_row_independence.py` | New regression tests (6 total), all passing. |

Full test suite: **340/340 passing** (334 pre-existing + 6 new), no regressions.

## 3. The three blocking typologies — verified outcomes

### Hawkins concrete option — **FAIL** (root cause found, numeric fix not completed)
- Root cause (previously undiagnosed): **no mapping rule existed at all** for "Hawkins Concrete option" or "Hawkins Steel option" in `design_option_rules.csv` — only "Hawkins Timber option" had one. This alone explains the workbook's zero: nothing ever told the mapping layer what structural_class to compare against.
- Direct evidence a literal flat PLATE cannot be the intended match: ran `check_ec2_flat_plate` (the codebase's own, already-validated EC2 punching-shear check) at Hawkins' actual 9.0×9.0m bay and 5kPa load, at depths 300–500mm and column sizes up to 1.0m square — **punching shear fails in every case tested** (e.g. h=0.40m: vEd=0.775MPa > vRd,c=0.439MPa). This is not a static-metadata artifact; a bare flat plate genuinely does not clear code at this span in this catalog.
- Repair made: added the missing `design_option_rules.csv` rule, pointing "Hawkins Concrete option" at `"CIP Drop-Panel Slab Floor, RC Columns"` — the real, nonzero, code-check-passing CIP mild-reinforced result this manifest actually produces (floor_concrete_mass_kg=6,342,393.6, floor_rebar_mass_kg=209,375.2 in `outputs/resync_20260721/hawkins_concrete/summary_assemblies_ranked_mass.csv` row 0).
- **What is NOT done**: no `obs_id` exists in `outputs/calibration_v1/final_observation_status_matrix.csv` for Hawkins Concrete/Steel (only H01–H04, all "Hawkins Timber option"), so `build_observation_mapping.py` cannot yet resolve a final modeled/reference/error number for it, and I did not hand-write a number into the workbook without that traceable path (that would risk exactly the "silently wrong number" failure mode this task prohibits). **Smallest remaining repair**: add H05–H08 obs_id rows to `final_observation_status_matrix.csv` for Hawkins Concrete/Steel (component=concrete_and_rebar / reinforcement, ref values already in the workbook: C32/40=9100t, rebar=499.4t total), then re-run `build_observation_mapping.py` and write the resulting values into `Hawkins_DLCA_Comparison!U6/U7/U19`.

### Zeitz PT — **FAIL** (both diagnosed defects fixed; genuine catalog gap remains, honestly reported)
- Row-reference contamination: **fixed and verified** (see §2, `tests/test_zeitz_workbook_row_independence.py`).
- Geometry misconfiguration: **fixed** (see §2). Re-ran `zeitz_pt` with corrected geometry (`outputs/... /zeitz_pt_test`, superseded by the full resync).
- **Acceptance criterion "Zeitz PT produces a nonzero floor-system result" is NOT met.** After the geometry fix, `outputs/resync_20260721/zeitz_pt/components/floor/candidates_floor.csv` shows every PT floor variant (ACI and EC, beamless and beam-supported) still failing `span_too_short` against the corrected 18.5m governing span — the best available catalog variant (`pt_flat_12in_aci`) tops out at 9.14m, roughly half what's needed. This is a genuine catalog capacity gap, not a remaining logic bug — confirmed by direct inspection, not assumed.
- Separately (same underlying cause as Z01/Z02/Z04 below): even where a PT-adjacent candidate exists, the pipeline's carbon optimizer always selects the global cheapest floor system across the whole catalog (currently "CIP Waffle Slab") rather than being constrained to the reference's own intended material — the same "no forced-system query mode" gap flagged for MKA in the 2026-07-16 session, still unresolved.
- **Smallest remaining repair**: this needs either (a) new, genuinely-EC2/ACI-derived PT catalog rows extending span capability toward 18.5m (a real, non-trivial design-methodology task, not a data patch), or (b) a "forced-system" comparison mode that reports the best PT-specific assembly even when it isn't globally carbon-optimal. Neither was attempted this session; both are out of scope for the time available.

### MKA Design D — **task's own premise was incorrect; re-verified against fresh data**
- The master task's claim that the workbook "appears to contain `ec_cip_twoway_250_47`" as Design D's result is **not supported by the live workbook**: that catalog ID is attached to rows labeled `"2Way RC Slab 6.6x9.0"`/`"6.6x7.5"` (Warneford naming, `MKA_CISC_Comparison` row 43) — a separate cross-reference block sharing the MKA worksheet, not Design D.
- Design D's actual "Mild Reinforced Concrete Slabs" row: workbook reference=2002.84t, workbook "My Option"=818.1t (-59.2%) — **this modeled figure is stale**. Rebuilding the mapping against the fresh `outputs/resync_20260721/mka/` manifest gives model=2713.87t (**+35.5%**), a different sign and magnitude. Concrete Columns: workbook shows -37.7%, fresh rebuild shows -28.7% (118.80t model vs 166.72t ref).
- The MK03/MK06 "same manifest row for two different reference designs" mapping-artifact flagged in the 2026-07-16/07-20 sessions is **confirmed resolved**: `outputs/resync_20260721/validation_resolved_mapping_raw.csv` shows MK03 and MK06 now resolve to genuinely distinct `structural_class`/`floor_variant` (`CIP PT Flat Slab Floor`/`pt_flat_12in_aci_3` vs `CIP Flat Slab Floor`/`aci_cip_flatplate_12p0in_299`).
- **Not done**: the current +35.5% slab residual was not root-caused component-by-component (floor area / level count / thickness / drop-panel allocation / normalization) as instructed — only its existence and correct current magnitude were established. This is the accurate "smallest remaining repair": run the 7-step check list from the original task (floor area → repeated levels → thickness → drop panels → reference normalization → beam/column concrete allocation → system selection) against `outputs/resync_20260721/mka/summary_assemblies_ranked_mass.csv` row for `CIP Flat Slab Floor, RC Columns`.

## 4. Required artifacts

| Required | Status | Path |
|---|---|---|
| `validation_resolved_mapping.csv` | Produced for the 98 pre-existing observations (Warneford/UCSB/Kumar/Hawkins-timber/MKA/Zeitz). **Does not** cover Hawkins Concrete/Steel (no obs_id exists yet — see §3) or provide literal workbook cell coordinates for every row (only the 2 Zeitz cells actually rewritten this session have verified cell-level provenance). | `outputs/resync_20260721/validation_resolved_mapping.csv` |
| `validation_current_before_fixes.csv` / `validation_current_after_fixes.csv` | Produced, real data (before = pre-session `candidate_20260720_baseline` + git-HEAD mapping scripts, after = this session's resync + fixed scripts). **Finding: 0 of the 82 uniquely-mapped observations' modeled values actually changed between before/after** — this session's code fixes (flat-plate rescue, RESULTS_SCOPE) are real and tested but did not happen to touch any row in the existing 98-observation calibration set; in-band count is unchanged at 5/82 both before and after. | `outputs/resync_20260721/validation_current_{before,after}_fixes.csv` |
| `validation_root_causes.csv` | Produced. Only the rows actually investigated this session (MK03/MK06, H01, Z01–Z04) carry a real root-cause classification; all others are explicitly marked `"Unresolved -- not individually investigated this session"` rather than guessed. | `outputs/resync_20260721/validation_root_causes.csv` |
| `validation_component_reconciliation.csv` | Produced and **passing**: all 890 rows across all 19 fresh manifests have `total_material_mass_kg` reconciling exactly to the sum of their component mass columns (concrete/rebar/screed/steel/timber/pt), 0 failures. | `outputs/resync_20260721/validation_component_reconciliation.csv` |
| `validation_system_selection.csv` | Produced: floor/beam/secondary-beam/column variant IDs for all 98 observations, from the fresh resync. | `outputs/resync_20260721/validation_system_selection.csv` |
| `resync_run_status.csv` | Produced, 19/19 OK. | `outputs/resync_20260721/resync_run_status.csv` |
| Regenerated comparison workbooks | **Partial**: `Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx` has the 2 Zeitz cell fixes applied. UCSB and Warneford workbooks were copied into `outputs/resync_20260721/workbooks/` but **not otherwise modified this session** — their own residuals were not investigated. Hawkins/Kumar/MKA sheets in the Structural_BoM workbook were also not rewritten (see §3 for why, re: Hawkins). | `outputs/resync_20260721/workbooks/` |
| Raw EDCA outputs | All 19 manifests, full raw output trees. | `outputs/resync_20260721/<case>/` |
| Regression-test results | 340/340 passing. | (this report; re-run via `outputs/resync_20260721/reproduce.sh` step 1) |
| `VALIDATION_CLOSURE_REPORT.md` | This file. | `outputs/resync_20260721/VALIDATION_CLOSURE_REPORT.md` |
| Clean reproduction script | Produced; regenerates all 19 manifests + rebuilds the mapping from a clean checkout in one command sequence. | `outputs/resync_20260721/reproduce.sh` |

## 5. Acceptance criteria — explicit accounting

| Criterion | Met? | Evidence |
|---|---|---|
| Hawkins CIP flat slab present and nonzero | **No** | Mapping rule added and points at a real nonzero row, but no obs_id exists yet to carry it through to a workbook cell (§3) |
| MKA two-way slab present, correctly selected, correctly mapped | **Partially** | Confirmed present, correctly selected (fresh manifest), and the MK03/MK06 collision is resolved; the specific +35.5% residual itself not yet root-caused |
| Zeitz PT slab present and nonzero | **No** | Both diagnosed defects (geometry, workbook contamination) fixed; genuine catalog span gap remains and blocks nonzero output (§3) |
| No Zeitz row-reference contamination | **Yes** | `tests/test_zeitz_workbook_row_independence.py` passing against the regenerated workbook |
| No missing expected component silently represented as zero | **Partially** | True for the 890 reconciliation-checked rows (component sums always explain totals); Hawkins Concrete workbook cells still show a literal `0`/blank pending the obs_id gap above |
| No comparison based on mutable Excel row numbers | **Yes, for what was rebuilt** | `resolved_mapping.csv` keys on (case_study, design_option, component, structural_class) not row position; not yet true for the untouched Hawkins/Kumar/UCSB/Warneford workbook sheets |
| Every total reconciles to its components | **Yes** | `validation_component_reconciliation.csv`, 890/890 |
| Every remaining out-of-band result has a proven explanation | **No** | Only 7 of 98 observations were individually root-caused this session |
| No unjustified case-specific calibration | **Yes** | No coefficients were fitted; every fix reuses existing, already-validated code-check functions or corrects a demonstrably wrong static value against the reference's own documented geometry |
| All regression tests pass | **Yes** | 340/340 |
| Clean checkout reproduces the final workbooks/metrics from one documented command sequence | **Partially** | `reproduce.sh` reproduces all 19 manifests + the observation mapping; it does not regenerate the workbook `_REGEN.xlsx` files (those 2 cell edits are not yet scripted, only applied via an interactive openpyxl session this report documents) |

## 6. Honest overall verdict

**FAIL.** Real, verified, tested progress was made — a previously-nonexistent Hawkins mapping rule, a corrected Zeitz geometry with documented reasoning, a fixed and tested workbook contamination bug, a resolved MKA mapping-collision, a genuine (if narrowly-scoped) EC2-code-check-based span-eligibility improvement, and a fully reconciling 19-manifest fresh resync — but none of the three blocking typologies reaches a nonzero, workbook-verified, fully-traced final state, and only 7 of 98 observations received the full root-cause treatment the master task requires for every row. The remaining work (Hawkins obs_id creation, Zeitz PT catalog/forced-system extension, MKA component-level residual trace, UCSB/Warneford/Kumar case studies, full workbook regeneration, and git commit of this work) is precisely enumerated above and is genuinely multi-session in scope, consistent with every prior fix on this branch (each single isolated correction in the 07-15/07-16/07-20 sessions took a full session by itself).
