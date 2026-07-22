# Validation Closure Report — 2026-07-21 (9th pass: final integration — Zeitz PT unit fix, MKA-B formalized, Kumar closed)

No full 19-control pipeline run this pass. Targeted control runs only: `control_file_zeitz_pt.yaml` re-run once (unit-segregation fix, superseding this pass's own earlier `targeted_aisc_fix/zeitz_pt/` run from the AISC-beam-only pass). MKA-B, Warneford, and Kumar use the already-existing `targeted_aisc_fix/` and `raw_runs/` outputs — not rerun.

## 1. Zeitz PT — genuinely fixed, not merely reclassified

The AISC beam eligibility fix (previous pass, commit `4c6b468`) was necessary but not sufficient: it unlocked steel beam eligibility (0/289 → 82/289 AISC rows pass at the 17.9m span) but Zeitz PT still produced zero PT output. Root cause, precisely traced: the only genuinely code-adequate PT floor at this span (`ec_pt_flatplate_300_primary_beams`, 300mm) is catalog-tagged `unit=metric`; `run_edca.py`'s assembly-ranking-stage `_load_comp()` filters component rows to the manifest's own declared unit family (`UNIT: imperial` for Zeitz PT), excluding it.

**Confirmed this is safe to relax**: `assembly_summary.py`'s own unit-conversion helpers read only each row's OWN `unit`/`unit_system` field, never the project's declared `cf.unit` — so admitting a foreign-catalog row cannot double-convert. Also confirmed the earlier, more authoritative code-family filter (in `_component_pass_flags`) is asymmetric BY DESIGN: an EC-coded run drops ACI rows, but an ASCE-coded run does NOT drop EC rows — meaning EC/metric rows already survive into `summary_ranked_all.csv` for every ASCE-coded manifest today (verified directly: MKA-B's own floor candidate pool already has 3,804 metric rows passing `pass_overall=True`). `_load_comp`'s separate unit filter was the only remaining, more restrictive gate.

**The fix**: an explicit, opt-in control-file flag, `ALLOW_CROSS_UNIT_CATALOG` (default `False` — zero behavior change for every existing manifest), parsed in `parse.py` and consumed only in `_load_comp()`. Set to `true` only in `control_file_zeitz_pt.yaml`. This was chosen over a blanket removal of `_load_comp`'s filter specifically because MKA-B's own frozen floor pool has thousands of metric rows that could otherwise change ALREADY-VERIFIED MKA results, and re-running MKA/UCSB/other Zeitz variants to confirm zero impact is out of scope for this pass ("do not run the other controls").

Re-ran `control_file_zeitz_pt.yaml` only. Result: a complete, structurally coherent assembly forms —

| Component | Selection | Quantity |
|---|---|---|
| Structural class | `CIP PT Flat Slab Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns` | — |
| Floor | `ec_pt_flatplate_300_primary_beams` | floor_pt_mass_kg=527,168.8 kg, floor_concrete_mass_kg=16,761,600 kg, floor_rebar_mass_kg=208,017.5 kg |
| Primary beam | `aisc_w1100x548` | primary_beam_steel_mass_kg=2,065,149.7 kg |
| Secondary beam | `aisc_w1100x390` | secondary_beam_steel_mass_kg=635,426.8 kg |
| Column | `aisc_hss558.8x558.8x25.4` | column_steel_mass_kg=186,469.1 kg |
| Total | — | total_material_mass_kg=20,383,831.9 kg |

Every required nonzero condition is met; floor and beam checks pass (rank 8 of 11 eligible assemblies).

**Normalization** (corrected in this same pass — a first attempt divided by `NUM_FLOORS` alone and produced a spurious +1277% gap): the reference workbook's own `Zeitz_Parking_Comparison` sheet row 14 labels 370.0t explicitly as "Typical structural bay total weight" — one representative bay (35.8m × 18.5m = 662.3m², per the same row's own source note, Zeitz/Griffin/Dusicka 2019), not the whole 29,100m² building. Correct comparison: (total_material_mass_kg/1000)/normalization_area_m2 × bay_area = 0.70048 t/m² × 662.3m² = **463.92t vs reference 370.0t (+25.4%)** — close to in-band, a physically sensible result for an independently-selected assembly against a real published building.

Z03 reclassified from `unsupported_structural_system` to `fixed_control_defect`. Z01/Z02/Z04 (other Zeitz sub-manifests: cellular steel, mass timber, precast) were **not** re-verified this pass — they use different manifests and `ALLOW_CROSS_UNIT_CATALOG` was not set for them; left as previously classified.

Workbook: `Zeitz_Parking_Comparison!U14` written as a literal value (463.925), replacing a formula that referenced `zeitz_tool!AC32/BP32/AM32` — confirmed this pass that row 32 of that cached dump (a pre-split-manifest artifact) now resolves to `case_id='zeitz_mass_timber'`, not a PT option at all. Rebuilding that whole cached dump is out of scope ("do not create another provenance framework"); documented, not silently left stale.

## 2. MKA Design B — recalculated, concrete boundary resolved, no longer an orphan

Using `targeted_aisc_fix/mka_B/` (unchanged from the previous pass). Added two formal, tracked observations (MK08, MK09) plus a resolved boundary observation (MK10), via `design_option_rules.csv` + `outputs/resync_20260721/mka_new_observations_registry.csv`:

| ID | Component | Modeled | Reference | Signed error | Status |
|---|---|---|---|---|---|
| MK08 | Steel beams+columns (primary+secondary+column) | 191.747 t/level | 63.397 t/level | +202.5% | `valid_model_form_residual` |
| MK09 | Metal deck | 28.985 t/level | 34.415 t/level | -15.8% | `valid_in_band` |
| MK10 | Concrete (slab on metal deck) | 791.546 t/level (full slab) | 45.231 t/level (topping only) | not comparable | `reference_system_mismatch` |

**Concrete boundary, decisively resolved**: located the reference's own derivation note (`MKA_CISC_Comparison` sheet, row 27): `"f'c = 4 KSI; 0.04 ft3/ft2 × 279,532 ft2 × 1.000 t/m3"` — a 0.04 ft (12.2mm) topping-thickness allowance, i.e. the reference's 45.231t is a THIN TOPPING ABOVE THE METAL DECK RIBS ONLY, not the full slab (topping + deck-flute fill) that EDCA's `floor_concrete_mass_kg` represents. Confirmed the reference source is a whole-building Appendix A takeoff, not a single-typology comparison, by reading the same row block's neighbors: Concrete Basement Walls (99.6t), Concrete Shear Walls (358.6t), Slab on Grade (95.0t), Mat Foundation (2,344.0t), Spread Footings (3,559.2t) — all outside this project's declared gravity-floor-system scope. EDCA does not separately parametrize topping-only vs full-slab concrete for composite deck, so a like-for-like comparison cannot be constructed without fabricating a decomposition the catalog doesn't carry. Not reported as a 1,650%-looking residual.

**Steel mass reconstruction** (unchanged from the previous pass, re-confirmed): primary+secondary+column steel = 471,081+720,207+150,940 = 1,342,228kg / 1000/7 (NUM_FLOORS) = 191.747t. Length reconstruction (mass ÷ linear mass) confirmed unchanged before/after the AISC fix (~21,637m primary, ~18,933m secondary) — only section selection changed.

## 3. Kumar — decompositions quantitatively closed (not rerun; no Kumar-affecting change made)

Using frozen `raw_runs/kumar/` only. Full component decomposition (area, thickness, density, mass, count, length, section) already reported in the previous pass. This pass added:
- **A real, quantified cross-check** from the reference's own workbook (`Kumar_BoM_Comparison`, "Weight (total)" vs "Weight (1 level)" columns): GluLam Sections total/1-level ratio = 11.22×; Cross Laminated Timber total/1-level ratio = 14.13×. These two core structural components imply DIFFERENT effective floor counts in the reference's own convention — not the uniform `NUM_FLOORS=12` EDCA applies to every component — consistent with the reference building's roof (or another level) not sharing the same CLT+glulam framing as typical floors. A real, additional, quantified explanation for part of both residuals, not fully isolable without the reference's own floor-by-floor breakdown (not available).
- No generic EDCA-side counting defect was found (EDCA applies `NUM_FLOORS` correctly and uniformly per its own control file); both residuals remain `valid_model_form_residual`, now with the complete quantitative chain (area→thickness→density→mass, count→length→section→mass) attached rather than an unexplained percentage.
- Kumar's tracked concrete/steel observations (KU01–KU03) were checked: none have a blank comparable value without a scope-exempt status; no change needed.

## 4. Warneford — all 8 typologies re-verified

106 observations across 8 typologies (Flat slab, Two-way slab, PT slab, Hollowcore, CLT+steel, CLT+glulam, Composite Deck, Waffle slab), all tied to raw manifest rows (confirmed via the existing row-shuffle-invariance test). Composite Deck's 2 changed observations (W95, W105, secondary beam) carry the real post-AISC-fix values from the previous pass; primary beam observations (W94, W104) remain `valid_model_form_residual` (confirmed this pass: primary beam selection did NOT change with the fix, so the prior "same AISC defect" attribution was correctly retired last pass). Timber typologies (CLT+steel, CLT+glulam): perimeter beams are not modeled as a separate component in this pipeline's schema — stated explicitly, consistent with the same disclosure made for Kumar.

## 5. Workbooks — all 3 regenerated, PT row populated, provenance complete

`Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx` (Zeitz PT row U14 now a real, nonzero literal value — see §1), `UCSB_Comparison_populated_REGEN.xlsx`, `Warneford_Comparison_Regenerated_REGEN.xlsx` (36 cell-mapping rows, every modeled cell provenanced — verified by test). All 3 open correctly and contain their expected sheets. Not touched further this pass: Z01/Z02/Z04's own workbook rows (out of scope, those manifests weren't re-verified — see §1).

## 6. Final result tables — regenerated

`validation_resolved_mapping.csv` (143 rows, rebuilt from `raw_runs/` + Hawkins/UCSB/Warneford supplemental registries — MK08-10/Z03 are NOT in this automated file, since they're computed against `targeted_aisc_fix/` data which the automated script's `--root` doesn't point at; they live directly in `validation_root_causes.csv` with their own explicit provenance, consistent with how every other targeted-fix observation has been handled since the previous pass), `validation_current_after_fixes.csv` and `validation_system_selection.csv` (derived directly from the rebuilt resolved mapping), `validation_component_reconciliation.csv` (913/913 rows reconcile, rebuilt scanning `targeted_aisc_fix/` for the 5 affected manifests and `raw_runs/` for everything else), `validation_root_causes.csv` (146 rows), `validation_workbook_cell_mapping.csv` (36 rows).

## 7. Observation-status cleanup

| Status | Count |
|---|---|
| `valid_in_band` | 55 |
| `valid_model_form_residual` | 52 |
| `reference_system_mismatch` | 17 |
| `fixed_mapping_defect` | 12 |
| `outside_declared_scope` | 4 |
| `unsupported_structural_system` | 3 |
| `fixed_code_defect` | 2 |
| `fixed_control_defect` | 1 |

146 total observations, all in the closed 10-value vocabulary, zero blank-mass violations. Zeitz PT (Z03) is no longer `unsupported_structural_system`. MKA-B's concrete comparison is `reference_system_mismatch`, not a fabricated model-form residual against non-equivalent quantities.

## 8. Tests

New/updated: `tests/test_zeitz_pt_unit_interop_fix.py` (5 tests — flag defaults False everywhere except Zeitz PT, no double unit conversion, other manifests unaffected), `tests/test_final_integration_pass.py` (5 tests — all 3 workbooks, PT row populated, cell provenance, no stale pre-fix values, Z03 status), `tests/test_zeitz_pt_nonzero_status.py` (rewritten from `xfail` to 2 real passing tests — the defect is fixed), `tests/test_targeted_aisc_fix_verification.py` (+3 tests — PT assembly now present, MKA-B formal observations, MKA-B component arithmetic), `tests/test_observation_status_vocabulary.py` (row count 143 → 146).

## 9. Comparable denominator and in-band summary

- Total observations: 146
- Formally comparable denominator: 141
- In-band (`valid_in_band` status): 55 / 141 = **39.0%**
- Remaining `valid_model_form_residual`: 52
- Remaining `unsupported_structural_system` + `outside_declared_scope`: 7 (3 + 4)

## What remains (as of the 9th pass, before release-integration)

- Z01/Z02/Z04 (Zeitz cellular steel / mass timber / precast): not re-verified this pass; still whatever status they carried entering this pass.
- Kumar's exact reference floor-count breakdown (would fully resolve the 11.2×/14.1× ratio inconsistency) is not available in the reference workbook.
- A genuine from-scratch clean-git-worktree reproduction proof: still not done (same wall-clock-vs-tool-timeout constraint as every prior pass).

---

# 10th pass (2026-07-21): release-integration fix — no engineering changes

Everything in this pass is table-integration/workbook-mechanics only. No structural calculation, selection logic, control file, catalog, or calibration parameter was touched — the Zeitz PT and MKA-B calculations from the 9th pass stand as independently audited.

**`outputs/resync_20260721/validation_final_results.csv`** — new, sole canonical table for headline metrics (146 rows: `observation_id, dataset, design, component, reference_value, modeled_value, signed_error_pct, final_status, comparable, in_band, raw_source_path, raw_source_key, system_id, explanation`). `comparable=true` only when `final_status` is one of the 7 genuinely-comparable vocabulary values AND both reference and modeled values exist; `reference_system_mismatch`/`outside_declared_scope`/`unsupported_structural_system` are always `comparable=false`, with `in_band` left blank. This is stricter than the 9th pass's own `in_formal_comparable_denominator` field (which had left some `reference_system_mismatch` rows marked comparable) — **the corrected canonical denominator is 122, not 141.**

**KU01/KU02 resolved** (were carrying a placeholder 545.4t despite Kumar's own `design_option_rules.csv` rule being `resolution_type=ambiguous` — no unique RC sub-family discriminator exists for the bare reference label, confirmed repeatedly across sessions): both blanked (`modeled_value`, `signed_error_pct` → NaN), `comparable=false`, concise explanation attached. No longer ambiguous; not in the denominator.

**Z03 fully integrated** (was still `resolution=unavailable` in `validation_resolved_mapping.csv`, `validation_current_after_fixes.csv`, and `validation_system_selection.csv` — those are built by the automated `build_observation_mapping.py`, which has no mechanism to point at `targeted_aisc_fix/` per-manifest, so the 9th pass's hand-verified Z03 value never propagated past `validation_root_causes.csv`): all three files patched directly with the same real numbers (463.9248060581056t modeled, 370.0t reference, +25.4% signed error, `zeitz_pt` manifest, `ec_pt_flatplate_300_37_primary_beams`/`aisc_w1100x548_1`/`aisc_w1100x390_1`/`aisc_hss558.8x558.8x25.4` selection). MK08/MK09/MK10 added to the same three files (they never existed there at all before this pass).

**MKA_CISC_Comparison workbook cells populated**: `U20` (steel, MK08), `U23` (deck, MK09), `U27` (concrete, MK10) already existed as formulas into `mka_tool!AV23+BI23+BV23`/`AI23`/`AC23` (row 23 confirmed genuinely `case_id='mka_B'`, not stale). That cached formula result (863.00t) used this sheet's own `/8` divisor, which differs from `control_file_mka_B.yaml`'s `NUM_FLOORS=7` used everywhere else this session — re-deriving which is correct would be reopening engineering diagnosis, explicitly out of scope. Written as literal values from the canonical (`/7`) result instead, with the divisor discrepancy disclosed in the cell-mapping row, not silently resolved either way.

**Root cause of "formulas with missing cached values" found and fixed**: `generate_workbooks.py` always loads workbooks with `data_only=False` (needed to edit specific cells without destroying the rest of the file's formulas) and then calls `wb.save()` — openpyxl does not evaluate formulas, and saving a workbook loaded this way drops the cached `<v>` result for **every** formula cell in the file, not just the ones touched. This affected all 3 workbooks' regenerated output, confirmed by reopening with `data_only=True` and finding `None` even on cells never edited this session. Fixed per the preferred method (literal values, not an external recalc engine): `regenerate_warneford()` now reads every T/U (modeled mass, 1-level/3-level) value from the pristine, never-round-tripped source file and writes it as a literal number into the output, substituting the 2 cells that genuinely changed post-AISC-fix (Composite Deck secondary beam @7.5m/9.0m). 292 cells written across the 3 span sheets; reopening with `data_only=True` confirms every one is numeric (asserted in code, re-raises if not). `validation_workbook_cell_mapping.csv` grew from 36 to 299 rows — one row per literal cell written, every one with `raw_source_file`/`raw_source_key` provenance.

**`outputs/resync_20260721/validation_warneford_typology_totals.csv`** — new, one row per (typology × span) = 24 rows, all 8 typologies. 23/24 reconcile (`abs(component_sum - reported_total) <= 0.01`); the 24th (Flat slab @ 9.0m) has no candidate at all in EDCA's own catalog output for that span (no beamless flat-plate structural class survives at a 9.0m span — genuinely absent, not a bug) despite the reference workbook having a real comparison figure for it (4,729.5t) — classified `unsupported_structural_system`, not silently reconciled or fabricated. Reference totals for all 24 (23 real, 1 genuinely missing from the source workbook itself: CLT+glulam @ 7.5m) pulled directly from the reference workbook's own per-typology header rows, not estimated.

**Perimeter framing, disclosed not modeled**: neither Kumar nor Warneford's timber typologies (CLT+steel, CLT+glulam) carry a distinct EDCA output column for perimeter beams — confirmed by inspecting `summary_assemblies_ranked_mass.csv`'s schema directly (only `primary_beam_*`/`secondary_beam_*`, no `perimeter_beam_*`). No claim is made that perimeter framing is included in either EDCA's primary/secondary totals or excluded from the reference's own reported totals — genuinely unknown from the available source data, stated as such rather than assumed either way.

**Recalculated final counts, from `validation_final_results.csv` only** (not `validation_root_causes.csv`): 146 total, **122 comparable**, 24 non-comparable, **58 in-band**, 64 out-of-band comparable. Status counts unchanged from the 9th pass (`valid_in_band`=55, `valid_model_form_residual`=52, `reference_system_mismatch`=17, `fixed_mapping_defect`=12, `outside_declared_scope`=4, `unsupported_structural_system`=3, `fixed_code_defect`=2, `fixed_control_defect`=1).

**Tests**: new `tests/test_release_integration_final_results.py` (11 tests — Z03/MK08-10/KU01-02 canonical presence and values, no comparable row with blank modeled/error, non-comparable rows have blank `in_band`, reported counts match recomputed counts, all 24 Warneford typology totals reconcile or are explicitly non-comparable, every checked workbook cell is numeric under `data_only=True`, every modeled cell has provenance, no stale Z03 `unavailable` row remains). Updated `test_warneford_typology_completeness.py`'s workbook-verification test to match the new literal-value cell-mapping schema (was asserting exactly 30 rows against a semantic-category name that no longer exists after the openpyxl-defect fix).
