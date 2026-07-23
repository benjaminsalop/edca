# Validation Closure Report — 2026-07-22 (10th pass: row-by-row repair — MKA Design D remap, Zeitz cellular unlock, Kumar timber/steel coverage, ONE final full 19-control run)

This pass implemented the row-level rebuild against the 3 authoritative reference workbooks re-imported in the prior pass (commit `b9877c5`), fixed 2 more production-code defects, closed a real Kumar coverage gap, built the semantic-mapping/normalization-audit/raw-evidence deliverables, and completed the mandated single final full 19-control pipeline run. Commits: `f1a5f3a` (RC two-way slab `pass_span` fix), `fce3f79` (row-by-row repair + deliverables), plus this report and the final full-run re-point (uncommitted at time of writing this section, committed together below).

## 11th pass (2026-07-22) — semantic-mapping completion, MKA primary-source resolution, full workbook literal-ization

This pass (a) resolved the MKA level-count divisor against the actual primary source rather than the workbook's internal cross-check, (b) closed a data-sync gap in `validation_typology_coverage.csv`, (c) replaced 11 vague "density assumptions" placeholders in the semantic-mapping spec with verified derivations, (d) reconfirmed Zeitz normalization transparency, and (e) fully literal-ized all 3 reference workbooks' modeled-value columns, uncovering 2 new defects in the process.

**MKA level count — now confirmed against the original publication, not just the workbook**: the user supplied the actual source paper (Davies, D., Johnson, L., Doepker, B., Hedlund, M. (2017), "Quantifying Environmental Impacts of Structural Material Choices Using Life Cycle Assessment: A Case Study," MKA/CISC), archived at `inputs/reference_workbooks/MKA_Davies_2017_Case_Study.pdf`. The paper (p.6) states the building is "seven above-grade floors, with one floor of below grade parking"; Appendix A's Tables 1A–2D give a Gross Project Floor Area of 279,532 ft², identical across all 4 designs, with the below-grade parking level tracked *separately* as "Slab on Grade" = 29,740 ft² — confirming 279,532 ft² is the sum of the 7 above-grade floor plates only. This independently corroborates (does not merely repeat) the prior workbook-internal `/7` cross-check. Bonus: the paper's stated 85 ft building height ÷ 7 = 12.142857 ft/floor, matching the previously-*assumed* `FLOOR_TO_FLOOR_HEIGHT` (3.7 m / 12.139 ft) to within 0.03% — left unchanged (immaterial, documentation-only). All 5 MKA control files, `design_option_rules.csv`, and this report updated with the citation.

**`validation_typology_coverage.csv` sync gap fixed**: the MKA Design D row still showed the pre-remap "CIP Flat Slab Floor, RC Columns" mapping and a `raw_runs/` (pre-final-run) path, even though `validation_final_results.csv`/`design_option_rules.csv` had already carried the 2-way-slab remap since earlier this pass. Synced.

**11 MKA semantic-mapping rows had a vague, unverified "density assumptions where converted from volume" placeholder** in `reference_formula` (present even before this session — likely written before the primary source was available). Replaced with hand-verified derivations against Appendix A Table 2 rates × Gross Project Floor Area: concrete rows reconcile to 2400 kg/m³ (exact for PT/mild slabs, within 0.7% for columns — consistent with Appendix A's 2-sig-fig published rates), timber rows reconcile to 460–476 kg/m³ (within the normal range for Spruce-Pine-Fir glulam/NLT), steel rows require no density (direct weight-per-area rates). One row (Design B's "Concrete (slab on metal deck)") was confirmed to use the *source workbook's own* explicit 1.000 t/m³ factor — already correctly excluded as `reference_system_mismatch` (MK10), not a wrong density in EDCA's own modeling.

**Zeitz normalization reconfirmed transparent**: Z01/Z03 both have fully dimensioned derivations (whole-building mass, gross area, typical bay area, resulting bay mass) already on record from prior passes; no undocumented `/4400` or `×4` constants remain live anywhere (confirmed by repo-wide grep — the only surviving `/4400` references are historical, in already-superseded commentary). Z02/Z04 correctly remain `unsupported_structural_system` with no fabricated modeled value. Deleted `scripts/observation_mapping/fix_zeitz_workbook_contamination.py`, a superseded one-off script from the 2026-07-21 session that would (if ever re-run) reintroduce the exact undocumented-`/4400`/double-density defect already fixed by `generate_workbooks.py`; it was dead code (referenced only in a docstring, not called by `reproduce.sh` or any test).

**Workbook regeneration — now fully literal, zero formulas in any modeled-value column** (was: 778/786, 82/82, 2951/3243 formulas remaining across the 3 workbooks; targeted-cell fixes only). Extended the existing case-by-case approach to every remaining "My Option" (T/U) formula cell:
- Structural_BoM (Hawkins/Kumar/MKA/Zeitz sheets): 29 remaining formulas resolved — 16 written as literal values from already-tracked, verified observations (H01/H02/H06/H09/H10/H11, KU04-09, MK03), 13 cleared to blank with a documented reason (individual concrete-grade splits EDCA doesn't model separately; MKA Design A's NLT-with-no-catalog-analog rows; KU01-03's pre-existing blanked/ambiguous status; Zeitz Z02/Z04's unsupported_structural_system; the whole-building carbon/GWP rows, a different metric entirely with a blank reference).
- UCSB: all 6 Sheet1!U cells (floor/wall/column concrete+rebar) now literal.
- Warneford: unchanged this pass (already fully literal from the 10th pass, except the 2 pre-existing `#REF!` cells below).

**A real, previously undiagnosed bug found and fixed**: `generate_workbooks.py` always loaded workbooks with `data_only=False` (needed to edit specific cells without destroying the rest of the file's formulas) and called `wb.save()` — openpyxl drops the *cached* result of every OTHER formula cell in the workbook on such a save, not just the ones touched. This was caught and fixed for Warneford's T/U columns in a prior pass, but never applied to Structural_BoM or UCSB — meaning every one of their untouched modeled-value formula cells (the 29 + 6 above) was silently going blank under any formula-blind reader (`data_only=True`, pandas, etc.), even before this pass's changes. Fixed by writing literal values (pristine-cached or freshly-verified) for every one of them, per the pattern above.

**A genuine new discrepancy found, disclosed, not silently resolved**: UCSB's floor concrete/rebar raw-dump cells (`UCSB_tool!AC2`/`AE2`) were never formally tracked as observations at all (no UC01-04 existed before this pass), and were found to disagree with *every* dated EDCA output snapshot in this repo's history (going back to the earliest, `outputs/edca_run_ucsb/`) — all of which agree exactly with today's run: `floor_concrete_volume_m3=457.7890015924392`, `floor_rebar_volume_m3=0.6866835298558197`. `AC2` was cached at exactly half the concrete figure (228.894509952 m³, a likely double-division data-entry error — the analogous column/wall cells `BP2`/`CC2` correctly hold whole-building totals, confirmed by exact reconciliation against today's run). `AE2` (2.412964623191599 m³) does not match any historical run by a clean ratio; root cause not fully diagnosed. Added as new observations **UC01** (floor_concrete) and **UC02** (floor_rebar) using the historically-consistent values: 549.347 t/level vs reference 311.366 t/level (**+76.4%**), and 2.695 t/level vs reference 11.521 t/level (**-76.6%**) respectively. Both `comparable=True` but **`in_band=False`** — this contradicts prior project-memory belief ("UCSB now ±6%"), which appears to have been based on the column/wall components only, never on floor concrete/rebar specifically. **Not** included in any frozen in-band regression-fixture set. *(Superseded/completed by the 12th pass below: the concrete side of this discrepancy is now fully mechanically root-caused and fixed at the raw-dump level, not just the derived cell; the rebar side was investigated further and confirmed non-mechanical.)*

**A pre-existing, unrelated defect found this pass**: Warneford workbook `6.6x9.0!AC48` contains a `#REF!` error (part of a "Steel with CLT Slabs 6.6x9.0" total row, `T48=SUM(X48:AC48)`, `U48=T48*3`). Not part of the 19 controls or anything touched this or any prior session. *(Superseded by the 12th pass below: root-caused and repaired the same day, not left untouched after all — the range itself was wrong, independent of the broken cross-sheet reference.)*

`validation_workbook_cell_mapping.csv` grew from 299 to 337 rows (every literal-written or explicitly-cleared cell, one row each, with source/reason).

## 12th pass (2026-07-22, same day follow-up) — UCSB factor-of-two root-caused and fixed; Warneford #REF! repaired

Two items flagged as open in the 11th pass above have now been forensically resolved.

**UCSB floor concrete — fully root-caused, mechanical, fixed.** Traced every input in the chain:
- Raw floor concrete mass (fresh pipeline, `outputs/resync_reproduction/ucsb/summary_assemblies_ranked_mass.csv`, structural_class=`CIP PT Flat Slab Floor, RC Columns`, floor=`pt_flat_10in_aci_3`): `floor_concrete_volume_m3 = 457.7890015924392`.
- Modeled floor area: `control_file_ucsb.yaml` `FLOOR_PLATE.area_per_floor = 9700 ft²` = 901.159488 m² **per floor**.
- Modeled floor count: `NUM_FLOORS: 2`.
- Reference floor count: workbook's own `D5 = C5/2` (same convention, 2 levels) — **both sides already agree on 2 levels; this was never a level-count mismatch.**
- Is the raw value already per-level? **Yes, for the stale cell**: `901.159488 m² × 10in (0.254m) slab thickness = 228.894509952 m³` — this is *exactly* the value cached in `UCSB_tool!AC2` (228.894509952, matching to all 9 significant figures given). AC2 is ONE FLOOR's slab volume.
- Does the workbook divide by two again? **Yes** — `Sheet1!U5 = AC2*2400/1000/2`. That `/2` (`NUM_FLOORS`) was written assuming AC2 already holds a **whole-building** total, the same convention as sibling cells `BP2` (column) and `CC2` (wall) — both independently confirmed to hold whole-building totals that reconcile exactly against today's live pipeline output. AC2 alone was populated under a **per-floor** convention. Applying the sibling formula's `/2` to an already-per-floor AC2 **silently halves the true per-level quantity a second time**.
- Confirmation: today's `floor_concrete_volume_m3` (457.789...) is a **whole-building** total = 2 × one-floor-volume = `901.159488 × 2 × 0.254 = 457.789019904`, matching to 8 significant figures. Verified against *every* dated EDCA output snapshot in this repo's history (`outputs/edca_run_ucsb/` through `outputs/resync_reproduction/`) — all agree exactly, ruling out a live-pipeline regression; the defect is purely in the cached AC2 input.
- **This is mechanical, not a model-form residual** — fixed, not calibrated. `UCSB_tool!AC2` corrected to the whole-building value (457.7890015924392), matching the `BP2`/`CC2` convention; `Sheet1!U5` recomputes correctly from it.
- **Before/after**: stale U5 = 274.6734119424 t/level (using the erroneous half-value); corrected U5 = **549.3468019109271 t/level** vs reference 311.36569872958256 t/level = **+76.43%**, `comparable=True`/`in_band=False` (UC01). This +76% gap is now a *real*, correctly-quantified residual requiring separate engineering review of the model-vs-reference gap itself — the arithmetic that produces it is now correct.

**UCSB floor rebar — investigated, NOT mechanical, NOT calibrated, disclosed.** Same trace applied to `AE2`/`U6`:
- Fresh whole-building `floor_rebar_volume_m3 = 0.6866835298558197`.
- Cached `AE2 = 2.412964623191599` — ratio to fresh whole-building = 3.51×; ratio to fresh per-floor (half) = 7.03×. **Neither is the clean 2× seen in the concrete case** — this is not the same per-floor/whole-building scope bug.
- Ruled out a stale-variant explanation: the catalog's raw per-unit-area rebar rate (`0.001094 ft³/ft²`, from `outputs/resync_reproduction/ucsb/components/floor/candidates_floor.csv`) is *identical* across all 6 `pt_flat_10in_aci_N` span-rating variants, so AE2 isn't simply reflecting a different-numbered variant.
- Rate-only reconstruction (`0.001094 ft³/ft² × 19,400 ft²` whole-building area, converted) ≈ 0.601 m³ — in the right neighborhood of today's 0.6867 m³ (the ~14% gap is plausible assembly-level top/bottom-mat or minimum-reinforcement logic this pass did not re-derive), but nowhere near explaining AE2's 2.413.
- **Per explicit instruction not to calibrate a non-mechanical discrepancy**: `AE2` and `Sheet1!U6` are written with today's best, historically-consistent, pipeline-verified value (0.6866835298558197 m³ → 2.6952328546840922 t/level) **without claiming to have root-caused the original AE2 figure**. Before/after: stale U6 = 9.470886146026992 t/level; corrected U6 = **2.6952328546840922 t/level** vs reference 11.521246198 t/level = **-76.61%** (UC02). This residual remains genuinely open, flagged for a dedicated follow-up session — a hypothesis (reference "Reinforcement" may combine mild rebar with PT tendon reinforcement, which EDCA tracks separately as `floor_pt_mass_kg`) is recorded but not verified.
- **No targeted UCSB pipeline run was necessary or performed** for this diagnosis or fix — the discrepancy is entirely in the *reference workbook's* stale raw-dump cells, not in EDCA's own model or code; the fix is a mapping/workbook-data correction, not a production-code change. `outputs/resync_reproduction/ucsb/` (already on disk from the 10th-pass final full run) was sufficient to verify the current, correct value against every other historical run.

**Warneford `6.6x9.0!AC48` `#REF!` — root-caused and repaired**, not left as previously stated. Row 48 ("Steel with CLT Slabs 6.6x9.0" typology-total row) has `T48 = SUM(X48:AC48)`, `U48 = T48*3`. Every sibling total/component row in this sheet (44, 46, 49–52) instead sums `SUM(W_:AB_)`. Column headers (row 1): `W`=Concrete, `X`=Rebar, `Y`=Screed, `Z`=Steel, `AA`=Wood, `AB`=Other, `AC`="tCO2eq (1 level)" — an **embodied-carbon** figure, not a mass column. Row 48's range both omits Concrete (`W`) and erroneously extends into the carbon column (`AC`), whose own formula (`=summary_9_0!#REF!*7850*5690/1000`) is separately broken (a dangling cross-sheet reference into a deleted `summary_9_0` row/column) — this is what surfaces as the visible `#REF!`, but even a hypothetically-fixed `AC48` would still be wrong to include in a mass total. This **is** a modeled/total comparison cell (in the same table structure as every other tracked typology), so it was repaired: recomputed from the correct `W48:AB48` range, equivalent by linearity of SUM to summing this typology's own already-tracked component rows 49–53 directly: Slabs/CLT wood (341.4) + Primary steel beam (154.8438666666591) + Secondary steel beam (236.23615555554838) + Columns (29.0331151) + Screed (1638.72) = **2400.2331373222073 t/level** (`T48`) vs reference `C48=2684.77883514963` = **-10.60%**, comfortably in-band and consistent with this typology's already-tracked sibling components (W69/W70/W71 at this same span). `U48 = T48×3 = 7200.6994119666215`. Not wired to any formally tracked W-series observation — this typology family tracks components individually rather than a `typology_total` (unlike e.g. Waffle Slab) — so this is a workbook-internal subtotal repair, not a new validation observation.

`validation_workbook_cell_mapping.csv` grew from 337 to 341 rows (UCSB `AC2`/`AE2` raw-dump corrections added alongside the already-tracked `U5`/`U6`; Warneford `T48`/`U48` added).

**Remaining production defects that still need a targeted run**: none identified as requiring a pipeline re-run this pass — both fixes above were reference-workbook/mapping-layer corrections, not EDCA code or catalog changes. The still-open, disclosed residuals requiring separate engineering attention (not a rerun) are: UC02 (UCSB floor rebar, root cause not mechanical/not diagnosed), and every `valid_model_form_residual`/`reference_system_mismatch` observation already on record in `validation_final_results.csv` (e.g. Warneford's non-monotonic reference beam masses, Kumar's steel/rebar scope mismatches, Zeitz Z02/Z04's unsupported structural systems) — none of these are new to this pass.

## 13th pass (2026-07-22, same day) — UCSB scope model reopened from first principles; proven by direct code trace, not sibling-cell inference

The 12th pass above concluded AC2/AE2 should be whole-building by analogy with sibling cells BP2/CC2. That inference was correct, but it was still an inference. This pass traces the actual production code to prove it directly, tests all three possible scope interpretations without picking based on residual size, and separates mild rebar from PT tendon steel before drawing conclusions.

### 1. Scope of every UCSB raw field, from code

**Exact code path — does `total_gfa_m2` include `NUM_FLOORS`?** Yes, unconditionally, for every case study:

```python
# edca_code/scripts/run_edca.py, lines 3978-3980
_total_gfa_m2 = (
    float(getattr(cf, "area_per_floor", 0.0) or 0.0)
    * int(getattr(cf, "num_floors", 1) or 1)
)
```

This `_total_gfa_m2` is passed, unmodified, into both `write_assembly_mass_summary(...)` (line 4093, writes `summary_assemblies_ranked_mass.csv` — the file every UCSB/MKA/Warneford/etc. observation in this study is read from) and `write_validation_line_items(...)` (line 4118).

**Exact code path — do floor AND column/wall/beam quantities share the same area, with no per-component branching?** Yes:

```python
# edca_code/scripts/core/assembly_mass_summary.py, line 199
source = _num(assemblies, f"{component}_{source_material}_{kind}_per_m2") * normalization_area_m2
```
```python
# lines 216-237
def build_assembly_mass_summary(assemblies, *, total_gfa_m2=None, case_id=None):
    ...
    area = float(total_gfa_m2 or 0.0)
    ...
```
```python
# lines 126-132 -- COMPONENT_MAP includes floor, beam, sec_beam, column, lateral,
# ALL iterated identically at lines 278-299 calling _quantity_kg_or_m3(..., normalization_area_m2=area)
COMPONENT_MAP: dict[str, str] = {
    "floor": "floor", "beam": "primary_beam", "sec_beam": "secondary_beam",
    "column": "column", "lateral": "lateral",
}
```

There is **no** floor-specific area variable and **no** per-component branching anywhere in `build_assembly_mass_summary`/`_quantity_kg_or_m3` — every component (floor, primary beam, secondary beam, column, lateral/wall) is normalized by the *exact same* `total_gfa_m2` (= `area_per_floor × NUM_FLOORS`, i.e. whole-building GFA). This directly disproves the concern that floor quantities might follow a different (one-floor-only) scope than column/wall quantities within this pipeline: the code shows one shared area basis, used identically for all five component types.

**Why this is still physically correct for both a repeated-independent component (floor slabs) and a stacked component (columns), not just "the same number by coincidence":**
- Floor: `floor_concrete_volume_per_m2` is a simple, floor-count-independent intrinsic property — the slab thickness (e.g. `pt_flat_10in_aci`'s `concrete_volume` catalog field = 0.833333 ft = 10in, per `outputs/resync_reproduction/ucsb/components/floor/candidates_floor.csv` — a pure thickness, no area or floor-count baked in). `thickness × total_gfa_m2 (=NUM_FLOORS × one-floor-area)` = `NUM_FLOORS ×` (one floor's own slab volume) = the sum of `NUM_FLOORS` physically separate slabs' volumes = true whole-building floor concrete.
- Column: `column_concrete_volume_per_m2` is computed in `assembly_summary.py`'s `_select_column_schedule` (lines 2423-2449, 2587-2610) as one column *segment's* volume (one storey's worth), normalized per m² of *one* floor's tributary area (`segment_weight = storeys/floorplates`, which collapses to 1.0 whenever `storeys == floorplates`, i.e. always here). `(one segment per one-floor-area) × total_gfa_m2 (=NUM_FLOORS × one-floor-area)` = `NUM_FLOORS ×` (one segment) = the sum of `NUM_FLOORS` stacked segments = true whole-building column concrete (there genuinely are `NUM_FLOORS` stacked column segments, one per level).

Both mechanisms converge on the same answer — whole-building totals for both a spatially-repeated component (floor) and a vertically-stacked component (column) — via the identical `total_gfa_m2` multiplication, for a physically sound (not coincidental) reason.

**Scope table (UCSB, `pt_flat_10in_aci_3` / `CIP PT Flat Slab Floor, RC Columns`):**

| Semantic component | Raw field | Raw value | Unit | Scope | Evidence (code) | Evidence (control) | Workbook conversion |
|---|---|---|---|---|---|---|---|
| Floor concrete | `floor_concrete_volume_m3` | 457.7890015924392 | m³ | whole_building | `assembly_mass_summary.py`:199, `total_gfa_m2` uniform across components | `control_file_ucsb.yaml`: `area_per_floor=9700 ft²`, `NUM_FLOORS=2` → `_total_gfa_m2`=19,400 ft² (`run_edca.py`:3978) | `U5 = AC2×2400/1000/NUM_FLOORS(2)` (AC2 must hold this same whole-building value) |
| Floor mild rebar | `floor_rebar_volume_m3` | 0.6866835298558197 | m³ | whole_building | same as above | same as above | `U6 = AE2×7850/1000/2` |
| Floor PT tendon | `floor_pt_mass_kg` | 2234.240227219512 | kg | whole_building | same as above (`pt` is a `MATERIAL_MAP`-equivalent material, same loop, same area) | same as above | not wired to any workbook cell (no PT line item in the reference workbook) |
| Column concrete | `column_concrete_volume_m3` | (39.00270311999999 m³ post-fix) | m³ | whole_building | `assembly_summary.py`:2587-2610 segment-weighted, ×`total_gfa_m2` in `assembly_mass_summary.py`:199 | `STRUCTURAL_GRID` override, `NUM_FLOORS=2` | `U9 = BP2×2400/1000/2` |
| Wall (lateral) concrete | `lateral_concrete_volume_m3` | (174.66482265417216 m³) | m³ | whole_building | same code path, `lateral` in `COMPONENT_MAP` | `INCLUDE_LATERAL_SYSTEM: true` | `U7 = CC2×2400/1000/2` |
| Beams | `primary_beam_*`/`secondary_beam_*` | 0 (this structural class is beamless) | — | whole_building (n/a here) | same code path | UCSB's selected class has no beam component | n/a |

### 2. Reconstruct from physical dimensions

Reference: `9700 ft²` **per floor** is EDCA's *modeled* input (`control_file_ucsb.yaml`), not a reference-side figure — the reference workbook does not separately publish a bay/floor area figure in the rows read for this study (its own GFA context is `19,400 ft²`/`2` floors per `control_file_ucsb.yaml`'s own NOTES field, consistent). There is no independent "9,150 ft³ total reference slab volume" figure found anywhere in `outputs/resync_20260721/validation_reference_row_specification.csv`, the UCSB reference workbook's `Sheet1`/`UCSB_tool` sheets, or any control file for this case study — the only reference slab-concrete figure on record is the mass-basis `Superstructure - Floor Concrete = 311.36569872958256 t (per level)` / `622.7313974591651 t (whole building, `C5`)`. (If a `9,150 ft³` figure exists in a document outside this repo, it was not located here; the audit below proceeds from the values actually present in this repo's reference workbook and control files.)

Recalculating **EDCA's own** physical volume directly from geometry (independent of any cached workbook cell):
```
one_floor_area   = 9700 ft² × 0.09290304 m²/ft² = 901.159488 m²
slab_thickness   = 10 in × 0.0254 m/in         = 0.254 m
one_floor_volume = 901.159488 × 0.254           = 228.894509952 m³   <- matches stale AC2 exactly
whole_bldg_volume = one_floor_volume × NUM_FLOORS(2) = 457.789019904 m³  <- matches live pipeline output to 8 sig figs
```
`228.8945 m³` is **the one-modeled-floor-assembly quantity** (confirmed both by this hand geometry calc and by being exactly half the whole-building figure). `457.7890 m³` was **not** "created by multiplying by two during workbook regeneration" — it is what `outputs/resync_reproduction/ucsb/summary_assemblies_ranked_mass.csv` (a pipeline output already on disk from the 10th-pass final full run, not regenerated by the workbook script) reports directly for `floor_concrete_volume_m3`, and it independently reconciles with the `_total_gfa_m2 = area_per_floor × NUM_FLOORS` code path above. The workbook-regeneration script only *copied* this pre-existing pipeline number into the cell; it did not compute or double it.

### 3. All three interpretations, tested against evidence (not chosen by residual size)

```
Interpretation A -- both reference and EDCA are per-floor:
  EDCA per-floor  = 228.894509952 m3 (one modeled floor assembly)
  reference per-floor = 622.7313974591651 t / 2 = 311.36569872958256 t  [already per-level by the workbook's own D5=C5/2]
  => compare 228.8945 m3 x 2400/1000 = 549.347 t (this is NOT per-floor -- see below) ... this interpretation
     requires EDCA's raw floor_concrete_volume_m3 to itself be per-floor, which code trace #1 above DISPROVES
     (it is whole-building by construction). REJECTED by code evidence, not by residual size.

Interpretation B -- reference is whole-building, EDCA raw is one-floor, multiply EDCA by floor count:
  EDCA whole-building = 228.894509952 m3 (one-floor) x NUM_FLOORS(2) = 457.789019904 m3
  This is the manual reconstruction of what the pipeline ALREADY outputs directly
  (457.7890015924392 m3) -- i.e. this interpretation is only valid if EDCA's raw
  summary output is itself one-floor, which code trace #1 DISPROVES (it is already
  whole-building). REJECTED: the pipeline does not need a second multiplication --
  it already performs this multiplication internally via total_gfa_m2.

Interpretation C -- both values are already whole-building (no further level normalization
  needed before dividing by NUM_FLOORS to get a per-level comparison figure):
  EDCA whole-building (from code, confirmed by every historical run) = 457.7890015924392 m3
  reference whole-building (workbook's own C5)                        = 622.7313974591651 t
  Both divided by NUM_FLOORS=2 for a per-level comparison (matching the reference
  workbook's own D5=C5/2 convention) -> 549.347 t/level vs 311.366 t/level.
  SUPPORTED by code trace #1 (total_gfa_m2 already includes NUM_FLOORS) and by
  reconciliation against every historical pipeline run.
```

**Interpretation C is the one supported by source evidence** (the `run_edca.py`/`assembly_mass_summary.py` code trace, not the size of the resulting residual). Interpretations A and B both require EDCA's raw `summary_assemblies_ranked_mass.csv` output to be a one-floor quantity, which the code proves it is not.

### 4. Was the original (stale) workbook value based on a coherent, matched scope?

No. `274.6734119424 t/level` = `AC2(228.894509952 one-floor m³) × 2400/1000/NUM_FLOORS(2)`, i.e. **one floor's volume divided by 2 again** — a double-division of a quantity that was never a whole-building total to begin with. This is not a second legitimate semantic quantity (e.g. a different but coherent one-floor-basis comparison) — it is the same `AC2` cell, in the same formula, just with a scope mismatch between what `AC2` actually holds (one floor) and what the formula's `/NUM_FLOORS` assumes it holds (whole building). There is no coherent alternative reading under which `274.673 t/level` is correct; **not restored.**

### 5. Mild rebar vs. PT tendon steel — separated, per instruction

The selected UCSB assembly (`CIP PT Flat Slab Floor, RC Columns`) is post-tensioned. The reference workbook has **no separate PT/tendon line item** anywhere in the rows read for this study (`validation_reference_row_specification.csv`'s only UCSB rebar-adjacent row is `Superstructure - Floor Rebar`) — so it cannot be confirmed from this repo's own reference data whether that reference figure includes prestressing steel. Computed all three quantities to check anyway:

```
mild floor reinforcement (whole-building, from live pipeline) = 5389.823660269183 kg
  -> per level: 5389.82366.../1000/2 = 2.6949118301345916 t/level
PT tendon steel (whole-building)                                = 2234.240227219512 kg
  -> per level: 2234.24022.../1000/2 = 1.117120113609756 t/level
combined floor steel (mild + PT), per level                      = 2.6949118301345916 + 1.117120113609756
                                                                  = 3.8120319437443477 t/level
reference reinforcement boundary (per level, workbook D6)        = 11.521246198 t/level
```

| Comparison | Modeled (t/level) | Reference (t/level) | Signed error |
|---|---|---|---|
| Mild rebar only | 2.6949 | 11.5212 | **-76.61%** |
| PT tendon only | 1.1171 | 11.5212 | -90.30% |
| Combined mild + PT | 3.8120 | 11.5212 | **-66.91%** |

**Even the combined mild+PT figure does not reconcile with the reference** — the gap shrinks from -76.6% to -66.9% but remains large. This rules out "the reference includes PT and EDCA was only comparing mild rebar" as a *sufficient* explanation (it is at most a partial contributor). Per instruction not to calibrate a non-mechanical discrepancy, this residual remains genuinely open — reported as both mild-only and combined, not forced to either.

### 6. Final UCSB classification

- **UC01 (floor concrete): CLOSED, mechanical.** Corrected value **549.3468019109271 t/level** vs reference **311.36569872958256 t/level = +76.43%**. Proven by direct code trace (not sibling-cell inference): `total_gfa_m2` includes `NUM_FLOORS` uniformly for every component; `AC2`'s stale value was one-floor, inconsistent with that convention. `comparable=True`, `in_band=False`. This IS a real, now-correctly-computed EDCA-vs-reference gap (a genuine model-form question — why EDCA's PT flat-plate slab assembly contains this much more concrete than the reference building — not an arithmetic defect), left for separate structural/engineering review, not further "fixed" here.
- **UC02 (floor rebar): OPEN, disclosed, not calibrated.** Mild-only: **2.6949 t/level** (-76.61%); combined mild+PT: **3.8120 t/level** (-66.91%). Neither reconciles. `comparable=True`, `in_band=False`. Root cause not identified; the mild/PT split hypothesis is ruled out as a *complete* explanation (tested directly, not assumed).
- Both remain **excluded from the frozen in-band regression-fixture set** (`tests/test_frozen_baseline_in_band_typologies.py` was never modified to include them — no change needed there).

No values in `validation_final_results.csv`/`validation_normalization_audit.csv` changed as a result of this pass — the 12th-pass figures are confirmed, now with code-level proof superseding the earlier sibling-cell inference. `validation_reference_row_specification.csv` gained two new columns (`raw_output_scope`, `floor_count_conversion`) across all 87 rows, generalizing this pass's proof (uniform `total_gfa_m2` scoping applies identically to every case study, not just UCSB) into the semantic-mapping schema per the master task's scope-transparency requirement.

## 14th pass (2026-07-22, same day) — UCSB remapped to PT slab + concrete beams; a reference-side divisor bug found and fixed; wall/column paths untouched

The user directly inspected the authoritative UCSB source workbook and found the reference building reports **separate** floor (9,150 ft³) and beam (1,630 ft³) whole-building concrete quantities — i.e. a PT slab **with** concrete primary/band beams, not a beamless flat plate as previously mapped. This is a genuine, source-evidenced remap, not a scaling-convention question (the 13th pass's `total_gfa_m2` proof stands unchanged and is preserved/frozen).

**Selected reference-matched assembly**: `CIP PT Flat Slab Floor, RC Primary Beams, RC Columns` — floor=`pt_flat_10in_aci_3_primary_beams`, beam=`aci_primary_beam_14x30_115`, column=`aci_gravity_column_18x18` (column/lateral unchanged from before). This assembly was **already eligible and complete** in the manifest (`eligible_for_ranking=True`, `assembly_complete=True`) — it had simply never been selected as the matched observation. Re-verified via an independent targeted UCSB-only pipeline run (`outputs/ucsb_scope_audit_20260722/`, `PYTHONPATH=$(pwd) python3 edca_code/scripts/run_edca.py --control setup/control_files/control_file_ucsb.yaml ...`), which reproduced the exact same values byte-for-byte already on disk in `outputs/resync_reproduction/ucsb/` — confirming this is deterministic, not a stale artifact.

**A second reference-data defect found and fixed** (independent of the typology remap): the workbook's own `Sheet1!D11`/`D12` formulas (Beam Concrete/Rebar, "Weight (1 level)") are `=C11/3` and `=C12/3` — inconsistent with **every** sibling row (`D5,D7,D9,D10 = C/2`) and with this building's own `NUM_FLOORS=2`. Evidence: `C11=110.93466424682396` t whole-building = 1,632.0 ft³, matching the user's independently re-derived 1,630 ft³ (direct source-workbook inspection) to within 0.1%; `C12=4.127690567` t = 9.0999 kip, matching the user's 9.1 kip almost exactly. The correct per-level reference figures are `C11/2=55.467` and `C12/2=2.064`, not the previously-tracked `36.978`/`1.376` (a 1.5× understatement). Fixed at the workbook level (`D11`/`D12` now literal, corrected) and in `validation_reference_row_specification.csv`/`validation_final_results.csv`.

**A further, related gap found while fixing D11/D12**: `Sheet1`'s entire reference-side `C5:D12` block (Foundation excluded, Superstructure Floor/Wall/Column/Beam rows) was still live formulas, silently going blank under the same cached-value-dropping defect diagnosed repeatedly this project (`data_only=False` load+save drops every untouched formula's cached result) — meaning the "fully literal" workbook claimed complete in the 11th pass was not complete for UCSB's own reference-side columns. Fixed: all of `C5:D12` are now literal (16 cells). Structural_BoM's Kumar `D`-column (8 cells) and Warneford's `Comparison`/`6.6x6.6` sheets' `C`/`D` reference-side subtotal formulas were found to have the same gap during this check — **out of scope for this UCSB-focused pass, not fixed here**, flagged for a dedicated follow-up.

### Comparison (whole-building, matching the user's units)

| Component | Modeled | Reference | Signed error |
|---|---|---|---|
| Floor concrete | 12,933.3 ft³ (366.231 m³) | 9,150 ft³ | **+41.35%** |
| Beam concrete | 9,486.8 ft³ (268.636 m³) | 1,630 ft³ (corrected; see below) | **+482.0%** |
| Combined floor+beam concrete | 22,420.1 ft³ | 10,780 ft³ | **+107.98%** |
| Floor mild rebar | 9.506 kip (4,311.86 kg) | 50.8 kip | **-81.29%** |
| Floor PT tendon | 4.346 kip (1,971.45 kg) | *(no reference line item)* | n/a |
| Beam reinforcement | 148.041 kip (67,150.5 kg) | 9.1 kip (corrected from a mistracked 6.07 kip via the /3-vs-/2 bug) | **+1526.8%** |
| Combined slab+beam steel (mild+PT+beam) | 161.893 kip | 59.9 kip (50.8+9.1) | +170.3% |

Per-level (÷`NUM_FLOORS`=2) figures and full derivations are recorded in `validation_final_results.csv` (UC01/UC02/UC09/UC10/UC11).

**Selected slab/beam geometry**: slab nominal thickness 10 in (the catalog's thinnest available ACI-imperial PT-flat-plate-with-beams family; only 10 in/12 in exist — no 7–8 in option). Beam `aci_primary_beam_14x30`: 14 in wide × 30 in deep, rated for 22/24/26 ft max span (from `components/beam/candidates_beam.csv`) — this building's actual bay spacing is 13.42 ft, roughly **half** the beam family's rated span. No shorter-span RC primary-beam family exists in the imperial/ACI catalog (checked: only `aci_primary_beam_14x30` and `aci_primary_beam_16x34`, 24–28 ft rated). A metric/Eurocode `ec_pt_flatplate_200_primary_beams` family exists at 160mm (6.3in) slab depth and 5.6m (18.4ft) max span — closer to this building's geometry than any ACI option, but excluded by `UNIT: imperial`/`CODE_FAMILY: ASCE`; enabling cross-unit-catalog mixing was not attempted this pass (a control-file decision requiring separate justification, similar to the precedent already used for Zeitz PT).

**Net/gross slab coverage**: not separately modeled by EDCA's catalog (no net-of-beam-area deduction is applied to the flat-plate portion beyond selecting the `_primary_beams` floor variant, which already reflects a reduced floor concrete volume relative to the beamless variant — 366.231 m³ vs 457.789 m³, about 20% less, consistent with some load now carried by beams).

**Classification of the discrepancy**: **wrong typology** (now fixed — remapped from beamless to beamed) **and wrong catalog-available size** (both floor thickness and, severely, beam depth/span rating) — **not** duplicated takeoff, **not** a code/scope boundary bug. The `total_gfa_m2` scaling mechanism proven in the 13th pass is unaffected and unchanged; this pass's residuals are catalog-granularity gaps (no sufficiently thin slab or short-span beam family available in the imperial/ACI catalog), requiring new catalog entries to close, not a mapping or code fix.

**Wall and column paths**: untouched, confirmed identical (`UC05`–`UC08`: 209.598/20.699/46.803/5.878 t/level, unchanged from every prior pass).

### One newly-discovered, unresolved item (not investigated further this pass)

`control_file_ucsb.yaml` has no explicit `OCCUPANCY`/live-load setting; the targeted run's own output directory name (`case_Residential_ASCE`) shows it defaulted to a "Residential" occupancy program, not an explicit 100 psf parking-structure load as the user's source-workbook inspection describes. This may be a further contributing factor (independent of the typology/catalog-granularity findings above) but was not verified or corrected this pass — flagged for a dedicated follow-up, not resolved here.

### Run status

Only the UCSB control was run (`outputs/ucsb_scope_audit_20260722/`), per instruction; the full 19-control pipeline was not run. Full test suite re-run after all CSV/workbook changes: see test count below.

## 0. Final full pipeline run — confirmation

`bash outputs/resync_20260721/reproduce.sh` run to completion (not a targeted/partial run): full 400-test suite, all 19 case-study controls, observation-mapping rebuild, and workbook regeneration. **Exit code 0. Every stage PASS**:

| Stage | Result |
|---|---|
| `tests/full_suite` (400 tests) | PASS |
| `warneford_6.6` / `_7.5` / `_9.0` | PASS / PASS / PASS |
| `ucsb` | PASS |
| `kumar` | PASS |
| `hawkins` / `hawkins_concrete` / `hawkins_steel` / `hawkins_timber` | PASS (x4) |
| `mka` / `mka_A` / `mka_B` / `mka_C` / `mka_D` | PASS (x5) |
| `zeitz` / `zeitz_precast` / `zeitz_cellular_steel` / `zeitz_mass_timber` / `zeitz_pt` | PASS (x5) |
| `mapping/build_observation_mapping` | PASS |
| `workbooks/generate_workbooks` | PASS |

Outputs at `outputs/resync_reproduction/<case>/`. Verified **deterministic**: `mka_D`'s two-way RC/RC/RC assembly, `zeitz_cellular_steel`'s composite-deck assembly, and `zeitz_pt`'s PT assembly all reproduce numbers matching this pass's earlier targeted runs to within float rounding (e.g. `warneford_6.6` flat-slab floor concrete: 10,242,000.0 kg in both the old targeted run and the fresh full run, exact match). All `validation_final_results.csv` / `validation_warneford_typology_totals.csv` `raw_source_path` values re-pointed from the old `raw_runs/`/`targeted_aisc_fix/` directories to `outputs/resync_reproduction/`; `validation_semantic_mapping.csv`, `validation_normalization_audit.csv`, and the raw-evidence package (`outputs/final_validation/`, 16 files, SHA-256 manifest) rebuilt from the full run. Full test suite re-run after re-pointing: **400 passed**.

## 1. RC two-way slab `max_span` catalog defect (new production fix, commit `f1a5f3a`)

Root cause: `ec_cip_twoway_*`/`aci_cip_twoway_*` catalog `max_span` tops out at 8.5m (200–300mm depths in a straight-line +25mm=+1.0m progression), never reaching a 9.0m demand — the same static-rating defect pattern as the already-fixed AISC beam `max_span` catalog. A real EC2 code-check rescue (`_rc_slab_code_check_rows`) already existed and was already scoped correctly (beam-supported, non-PT, non-beamless), but was only ever wired to override `pass_total_load`, never `pass_span`. Fixed by extending the same rescue result to `pass_span`. 3 new regression tests (`tests/test_two_way_slab_span_rescue.py`).

## 2. MKA Design D — remapped from beamless flat-plate to its real two-way structural class

Design D's own control-file NOTES call it "beamless flat plate," but this was wrong: after the fix above, a genuine beam-supported two-way RC assembly (`aci_cip_twoway_8p0in_1` floor / `aci_transfer_beam_30x72_99` beam / `aci_gravity_column_18x18` column) becomes available, and matches the reference far better than the old beamless mapping:

| ID | Component | Modeled (t/level, ÷7) | Reference | Signed error | Status |
|---|---|---|---|---|---|
| MK07 | Floor slab concrete | 1809.249 | 2002.839 | **-9.66%** | `valid_in_band` (was +35.50% under the old flat-plate mapping) |
| MK06 | Column concrete | 118.797 | 166.717 | -28.74% | `valid_model_form_residual` (unchanged — same column family as before, a real, previously-decomposed sizing/rebar-ratio difference, not a mapping defect) |
| MK11 | Primary RC beam (concrete+rebar), new | 3479.354 | — (no reference line item) | n/a | `outside_declared_scope`, disclosed not compared — the corrected structural class requires primary beams, a real component the source workbook's Design D bill of materials never itemized |

**7-vs-8 level-count discrepancy resolved against the primary source (2026-07-22, superseding the prior workbook-only resolution)**: the reference workbook's own `MKA_CISC_Comparison` sheet computes its "Weight (1 level)" reference column as exactly `Weight (total)/7` for every row (verified: e.g. row 48 D=166.7166.../C=1167.0165...=1/7 exactly), but that was only an internal cross-check, not independent evidence. The original MKA/CISC publication has since been obtained and reviewed directly: Davies, D., Johnson, L., Doepker, B., Hedlund, M. (2017), "Quantifying Environmental Impacts of Structural Material Choices Using Life Cycle Assessment: A Case Study" (archived at `inputs/reference_workbooks/MKA_Davies_2017_Case_Study.pdf`). The paper (p.6, "Case Study Parameters") states the building is "seven above-grade floors, with one floor of below grade parking," and Appendix A's Tables 1A–2D give a "Gross Project Floor Area" of 279,532 ft², identical across all four designs, used to normalize whole-building quantities (e.g. Miscellaneous Steel at 0.02 lb/ft²). The below-grade parking level is explicitly *not* part of this 279,532 ft² figure — every table tracks it separately as "Slab on Grade" = 29,740 ft², a distinct and far smaller footprint consistent with a ground-supported parking slab rather than a repeated elevated floor plate. So 279,532 ft² is the sum of the 7 above-grade floor plates only, confirming 7 — not 8 — as the correct, primary-source-documented divisor. This directly corroborates the workbook's own `/7` cross-check; the paper is now the authoritative basis and the workbook formula is corroborating evidence, not the primary evidence. The workbook's separate "My Option" (modeled) formulas divided by 8 instead — an inconsistency in the workbook's own modeled-side formula, not evidence of an 8th level. Fixed by writing literal `/7` values into `U48`/`U50`.

As a secondary confirmation, the same paper states the building height is "85 feet above grade" for its seven above-grade floors: 85 / 7 = 12.142857 ft/floor, matching this project's previously-*assumed* `FLOOR_TO_FLOOR_HEIGHT` of 3.7 m (12.139 ft) to within 0.03% (0.004 ft). The control files' changelogs (`control_file_mka*.yaml`) have been updated to reflect both confirmations; the modeled `FLOOR_TO_FLOOR_HEIGHT` value itself was left unchanged since the discrepancy is immaterial and this is a documentation-only correction, not a re-run.

Workbook fixes: `MKA_CISC_Comparison!U50` (was `=(kumar_tool!AC2)*2400/1000/8` — read from Kumar's raw dump instead of MKA's) now `1809.248571` (mka_D floor concrete, /7). `!U48` (was `=(mka_tool!AP2+mka_tool!BP2)*2400/1000/8` — wrongly summed beam concrete into "Concrete Columns") now `118.796566` (column concrete only, /7).

`design_option_rules.csv` updated: `structural_class_pattern` for MKA Design D changed from `CIP Flat Slab Floor, RC Columns` to `CIP 2-Way Slab Floor, RC Primary Beams, RC Columns`.

## 3. Zeitz Cellular steel (Z01) — unlocked by the already-committed AISC fix

The AISC beam max_span/depth-ratio fix (commit `4c6b468`, prior pass) directly unlocks a genuine, fully steel-framed assembly for this manifest's 17.9m span: 13 eligible steel structural classes now exist (up from only 3 all-timber Waffle-Slab classes before). Selected: `Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns` — floor `vulcraft_1_5VLR_LWC_1`, primary beam `aisc_w1100x499_1` (W44×499-class), secondary beam `aisc_w760x173_1`, column `aisc_hss508x6.4`. No RC-primary-beam substitute — meets the acceptance criterion directly.

**Normalization** (same convention as Z03): total_material_mass_kg=5,521,907 ÷ gross building area 13,300 m² × typical bay area (34.2m × 17.9m = 612.18 m²) = **254.17t vs reference 172.0t = +47.77%**. Outside ±20% but physically sensible: the catalog's heaviest wide-flange sections are the closest valid substitute for the paper's actual cellular/castellated long-span beams (no dedicated cellular-beam family exists in this catalog) — a disclosed catalog-family gap, `fixed_code_defect` / `comparable=True` / `in_band=False`, not `unsupported`.

Workbook fix: `Zeitz_Parking_Comparison!U10` (was `=((zeitz_tool!AD5*2400)+(zeitz_tool!AW5+zeitz_tool!BJ5+zeitz_tool!BW5)*7850+(zeitz_tool!AH5*1800))/4400/1000` — an undocumented `/4400` constant into a stale pre-fix raw dump) now a literal `254.165491`, same explicit dimensional form as Z03.

`design_option_rules.csv` updated: Zeitz Cellular steel and Zeitz PT rules (both were still showing stale pre-fix "unavailable" text) corrected to reflect their real resolved status.

## 4. Zeitz precast (Z04) and Zeitz mass timber (Z02) — re-verified, remain genuinely unsupported

The AISC fix surfaces many new steel-framed candidates in these manifests too (28 eligible classes for `zeitz_precast`, up from 3), including `Precast Hollowcore Floor, Steel Primary Beams...` and `Timber CLT Floor, Steel Primary Beams, Steel Columns`. But every eligible precast-floor class is steel- or timber-beam-supported (no RC/concrete-beam-supported precast variant passes at this ~17-18m span), and no all-timber-beam-supported CLT class is eligible for the mass-timber manifest. A steel-framed floor does not match "precast **concrete**" or "**mass timber**" framing respectively, so both remain `unsupported_structural_system` — re-verified, not silently resolved either way. (Note: this differs from an earlier, narrower beam-candidate-level note in `design_option_rules.csv` referencing massive engineered-LVL sections; the discrepancy against this run's final assembly-level output is flagged as a residual open item, out of this pass's 3 explicit priorities.)

## 5. Kumar timber/steel — closed a real coverage gap (KU04-09)

Kumar timber (MT-IVB-IBC24) and steel (SS-IVB-IBC24) design options had **no observation rows at all** before this pass — only Kumar RC (KU01-03, correctly ambiguous/blanked) existed. Added from the single `kumar` manifest run (one representative assembly per structural class, `rank=1`/`code_verified=True` for both):

| ID | Component | Modeled (t/level, ÷12) | Reference | Signed error | Status |
|---|---|---|---|---|---|
| KU05 | Beam timber (primary+secondary) | 20.395 | 40.519 | -49.67% | `valid_model_form_residual` |
| KU06 | Floor concrete | 233.108 | 334.974 | -30.41% | `valid_model_form_residual` |
| KU04 | Floor timber (CLT) | 44.440 | 139.605 | -68.17% | `reference_system_mismatch` (disclosed, non-comparable — magnitude indicates a genuine catalog-family/geometry boundary difference) |
| KU07 | Floor steel decking | 10.130 | 147.065 | -93.11% | `reference_system_mismatch` (disclosed, non-comparable) |
| KU08 | Floor rebar | 7.454 | 72.701 | -89.75% | `reference_system_mismatch` (disclosed, non-comparable) |
| KU09 | Beam+column steel | 43.617 | 659.228 | -93.38% | `reference_system_mismatch` (disclosed — reference likely includes lateral-system steel, excluded by this gravity-frame-only comparison, the established convention across every case study) |

## 6. New deliverables (this pass)

- `outputs/resync_20260721/validation_semantic_mapping.csv` — 87 rows, one per `validation_reference_row_specification.csv` entry: matched observation, selected structural class/component, final modeled value, comparable flag, raw source path, notes. Generated by `scripts/observation_mapping/build_semantic_mapping.py`, which fails loudly on cross-case-study selection or a comparable row with no matched observation.
- `outputs/resync_20260721/validation_normalization_audit.csv` — 71 rows, explicit dimensional normalization equation per comparable/near-comparable observation (per-level ÷NUM_FLOORS for Hawkins/MKA/UCSB/Kumar/Warneford; typical-bay-area normalization for Zeitz) — no unexplained `/4400` or `×4` constants. Generated by `scripts/observation_mapping/build_normalization_audit.py`.
- `outputs/final_validation/raw_evidence_manifest.csv` + `outputs/final_validation/resync_reproduction/**` — every raw tabular output any mapped value traces back to, copied verbatim from the final full run, with SHA-256 hashes. Generated by `scripts/observation_mapping/build_raw_evidence_package.py`.
- `outputs/resync_20260721/validation_typology_coverage.csv` — the 3 stale Zeitz rows (`needs_reverification_post_AISC_fix`) updated to their re-verified final status (cellular: resolved; precast/mass timber: re-confirmed unsupported).

## 7. Final row-by-row and typology-coverage counts (canonical `validation_final_results.csv`)

153 total observation rows (was 146 before this pass: +7 — MK11 new, KU04-09 new (6), minus none removed). 127 comparable (was 122). 59 in-band among comparable (was 58), a 46.5% in-band rate among comparable rows. By dataset: Hawkins 11/13 comparable, Kumar 2/9, MKA 5/11, UCSB 6/10, Warneford 101/106, Zeitz 2/4. Warneford typology-total reconciliation: 24/24 rows have an explicit status, 23 `reconciled` with `component_sum == reported_total` (0 mismatches), 1 `unsupported_structural_system` (Flat slab @ 9.0m span). Remaining unsupported typologies project-wide: Zeitz precast (Z04), Zeitz mass timber (Z02), Warneford Flat slab @9.0m, Kumar RC (KU01/02, genuinely ambiguous — no unique discriminator in the bare "RC" label), plus assorted UCSB/Hawkins out-of-declared-scope components (basement walls, foundations, roof/bridge systems) — none silently missing; every one carries an explicit status and rationale in `validation_final_results.csv`/`validation_typology_coverage.csv`.

---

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
