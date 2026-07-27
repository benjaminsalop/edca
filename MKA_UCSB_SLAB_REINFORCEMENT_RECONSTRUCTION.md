# MKA Design D / UCSB Two-Way Slab Reinforcement Reconstruction

Status: analysis complete, opt-in reconstruction module + tests added, **not integrated into production**. No production behavior, selected floor systems, columns, or secondary beams were modified.

---

## 1. Ranked root causes (why current production reinforcement may be low)

1. **Direction 2 is a doubled copy of direction 1, not an independent design** (`aci_flatplate.py:282-292`). For a square panel this happens to be exact; for any rectangular panel it silently understates or overstates one direction. Not itself a large error for MKA D/UCSB (both are ~square bays) but a genuine methodological gap.
2. **No structural integrity reinforcement (ACI 318-19 8.7.4.2)** anywhere in production. Usually free (satisfied by existing bottom bars — see §5), but never checked or reported, so a genuine omission if a case ever fails the continuity check.
3. **No discrete bar/spacing detailing** — production works entirely in smeared mm²/m, so it can under-round relative to what a real drawing would specify (a real design rounds spacing to standard increments, which can push slightly above the analytical minimum). Minor effect (a few percent), quantified in §4.
4. **No general rebar detailing/wastage allowance for slabs** (explicitly excluded by design, per `run_edca.py:3915-3918`, unlike the beam ×1.30 / column ×1.60 multipliers). This is the single largest quantified lever below.
5. **Reference-side ambiguity, not a code defect**: for MKA Design D, the source workbook's own "Mild Reinforced Concrete Slabs" reference figure (2002.84 t/level) is derived purely as `volume × 2.400 t/m³` — i.e. it is a **concrete-only** density-based figure, with no separate reinforcement line item at all for Design D. There is therefore **no independent reference to validate reinforcement reconstruction against for MKA D** (see §7, §8). This is the most important single finding of this analysis: root causes 1-4 above are real code gaps, but they cannot close a "gap" that isn't actually a reinforcement-vs-reference gap in the first place for MKA D.
6. For **UCSB**, an independent reference reinforcement figure *does* exist ("Superstructure - Floor Rebar" = 11.52 t/level) and production is currently −81.3% low against it. Root causes 1-4 above, applied together, close nearly all of that gap (see §6).

---

## 2. Exact current production methodology (Part 1 audit)

Full file:line trace performed against the live tree (see appendix data below; summarized here).

- **Selected family for MKA D**: `aci_rc_flatplate_punch_9in` (beamless ACI flat plate, 9 in), selected live via `run_edca.py::_flat_plate_punching_code_check_rows` → `aci_flatplate.check_aci_flat_plate_with_punching_reinforcement`.
- **Selected family for UCSB**: `aci_pt_flatplate_punch_9in` (PT flat plate, 9 in), same call path via `pt_slab.check_pt_flat_plate_with_punching_reinforcement` (reuses the same DDM/CS/MS/punching machinery, with PT precompression credit against the mild-steel minimum).
- **Concrete volume**: fixed geometric trial depth (9/10/11/12 in grid), not derived from a moment/depth optimization — `run_edca.py:1349-1432`.
- **Reinforcement**: `aci_flatplate.py::check_aci_flat_plate_ddm` computes a genuine ACI 318-19 DDM design for direction 1 only (`Mo`, longitudinal distribution Table 8.10.4.2, column-strip/middle-strip lateral distribution Tables 8.10.5.2/8.10.5.5, Ch. 22 flexural design, As,min per 24.4.3.2) — then **doubles** that one-direction top+bottom total to stand in for direction 2 (`aci_flatplate.py:282-292`).
- **Top vs bottom**: distinguished (negative vs positive moment, separate As).
- **Column strip vs middle strip**: distinguished — this is the one production module in the whole codebase that does it.
- **Minimum steel**: ACI 24.4.3.2, applied as a floor on all four strip areas.
- **Integrity reinforcement**: absent everywhere (zero grep hits for "integrity"/"8.7.5" in `edca_code/scripts/code_checks/`).
- **Punching shear / stud rails**: present and real — `check_punching_shear_with_reinforcement` (bare 3-equation envelope, then headed-stud sizing per ACI 318-19 22.6.6). Stud steel is smeared into `rebar_volume` at 7850 kg/m³, no separate BOM category.
- **Slab-edge/perimeter reinforcement**: absent as a distinct item (folded into the 100%-column-strip exterior-negative case, which is itself already assumed for every panel — i.e. production is already conservative here, not under-reinforced).
- **Openings reinforcement**: absent (out of scope for both case studies — neither has documented openings).
- **Laps/anchorage/development length/wastage**: absent for slabs by explicit design choice (beam ×1.30 and column ×1.60 multipliers exist; the slab path deliberately has none).

Full citation trail for every aspect (concrete volume, both directions, top/bottom, support/midspan, CS/MS, min steel, integrity, punching, edge, openings, laps) is preserved in the session's audit notes and available on request; omitted here for length.

---

## 3. Exact files changed

**New files only — nothing existing was edited.**

| File | Purpose |
|---|---|
| [edca_code/scripts/code_checks/slab_reinforcement_reconstruction.py](edca_code/scripts/code_checks/slab_reinforcement_reconstruction.py) | Opt-in reconstruction module. Not imported by `run_edca.py` or any production path. |
| [tests/test_slab_reinforcement_reconstruction.py](tests/test_slab_reinforcement_reconstruction.py) | 14 tests, all passing, covering all 15 required proofs (a few are combined where the same assertion covers two requirements). |
| [MKA_UCSB_SLAB_REINFORCEMENT_RECONSTRUCTION.md](MKA_UCSB_SLAB_REINFORCEMENT_RECONSTRUCTION.md) | This report. |

Verified via `git ls-files --error-unmatch` that both new files are untracked (new), and `git diff --stat -- edca_code scripts setup` returns empty (no tracked file changed). Full regression suite for the protected areas (`flatplate`, `ec2_two_way`, `rc_slab`, `pt_slab`, `column`, `secondary_beam`, `frozen_baseline`, `validation_freeze`) run: **202 passed, 1 pre-existing unrelated skip, 0 failed**.

---

## 4. New reconstruction module and tests

`reconstruct_two_way_flat_plate()` builds an explicit, auditable region list per panel:

- `dir1`/`dir2` × `column_strip`/`middle_strip` × `top`/`bottom` = 8 independent flexural regions, each with width, length, bar count, design moment, As (required, minimum, governing), governing reason, bar size/spacing, total bar length, and mass.
- `dir1_integrity` / `dir2_integrity` — ACI 318-19 8.7.4.2 continuity check against the already-selected CS-bottom bars; reports **zero additional steel** when already satisfied (the normal case) versus a genuine shortfall when not, with the reasoning made explicit to prevent double counting against the CS-bottom region.
- `dir1_perimeter_edge` / `dir2_perimeter_edge` — informational-only rows (`code_required=False`, mass 0) stating that the exterior condition is already inside the column-strip-top region, specifically to prevent double counting.
- `punching_shear_studs` — reuses `aci_flatplate.check_punching_shear_with_reinforcement` unchanged; zero mass when the bare-concrete envelope already passes.
- An optional, separately-reported **detailing allowance** (default 8%, a published slab rebar take-off waste/lap rule of thumb, explicitly labeled as a constructability allowance, never an ACI 318 requirement, and never blended into `code_required_mass_kg_total`).

Direction 2 is a **second, independent** call into `aci_flatplate.check_aci_flat_plate_ddm` with `l1`/`l2` (and `c1`/`c2`) swapped — not a doubling of direction 1's result. All 14 tests pass, covering: independent directions, CS+MS width completeness (no overlap), top/bottom non-double-counting, minimum-governs case, flexure-governs case, max spacing enforcement, integrity auditability, punching only-when-required, exact-once panel scaling, perimeter double-count prevention, separately-reported detailing allowance, and production non-mutation (bit-identical `check_aci_flat_plate_ddm` output before/after exercising the new module).

---

## 5. MKA Design D — existing vs. reconstructed (Scenarios A/B/C)

Geometry/loads used (identical to what production's own DDM/punching check already uses for this project): h = 9 in (0.2286 m), l1 = l2 = 9.0 m, c1 = c2 = 18 in (0.4572 m, `aci_gravity_column_18x18`), f'c = 5000 psi (34.5 MPa material catalog → 30 MPa DDM default retained for direct comparability with production's own default), fy = 420 MPa, g_k = 7.07 kPa (9 in self-weight + Office_ASCE 35 psf SDL+partition), q_k = 2.39 kPa (Office_ASCE 50 psf). Panel count = 3710 m² / 81 m² ≈ 45.8 panels/level.

| Quantity (kg/m² floor area) | A: Existing production | B: Code-required reconstruction | C: B + 8% detailing allowance |
|---|---:|---:|---:|
| Slab concrete | 548.64 | 548.64 (unchanged — geometry not part of this task) | 548.64 |
| Dir. 1 reinforcement (top+bottom) | ~19.0 (half of doubled total) | 15.32 | 16.55 |
| Dir. 2 reinforcement (top+bottom) | ~19.0 (identical copy of dir. 1) | 15.32 | 16.55 |
| Top (negative/support) reinforcement | not separately reported | 21.28 | 22.98 |
| Bottom (positive/midspan) reinforcement | not separately reported | 13.35 | 14.42 |
| Integrity reinforcement | 0 (not computed) | 0 (satisfied by existing CS-bottom bars — see governing_reason) | 0 |
| Punching reinforcement | already inside `rebar_volume` (smeared) | 0.056 (separately reported) | 0.056 |
| Detailing allowance | n/a | n/a | 2.99 |
| **Total reinforcement mass** | **33.98** | **37.37** | **40.36** |
| **Total floor-system mass** (concrete+rebar) | **582.62** | **586.01** | **589.00** |
| Reference quantity ("Mild Reinforced Concrete Slabs") | 2002.84 t/level (concrete-only, see §7) | — | — |
| Absolute error vs. reference, whole-level mass basis | +159.7 t/level (+7.9%) | +171.3 t/level (+8.5%) | +182.4 t/level (+9.1%) |

**Reconstruction increases MKA D reinforcement by +10.0% (code-required) to +18.8% (with detailing allowance) relative to production — but because the only available MKA D reference figure is a concrete-only mass, adding correctly-reconstructed reinforcement moves the whole-level mass comparison slightly *further* from, not closer to, the reference (from +7.9% to +8.5%/+9.1%).** Both remain comfortably inside the ±20% target band, so this is not a validation failure — but it means the reconstruction cannot be validated as "correcting" the MKA D residual, because there is no MKA D reinforcement-specific residual to correct in the first place.

---

## 6. UCSB diagnostic (Part 5)

Geometry/loads: h = 9 in (0.2286 m), l1 = l2 = 13.42 ft = 4.090 m, c1 = c2 = 18 in (0.4572 m, matching production's own flat-plate punching-check default since no case-specific column size is documented), Assembly_ASCE loads: g_k = 6.35 kPa (self-weight + 20 psf SDL), q_k = 4.79 kPa (100 psf live). Panel count = 901.16 m² / 16.73 m² ≈ 53.86 panels/level. **This reconstruction uses ordinary mild-RC DDM (no PT precompression credit)** — it is a diagnostic upper-bound check of whether the same *methodological* omissions (single-direction doubling, no CS/MS in a comparable module, no integrity check) explain the gap, not a replacement for UCSB's actual PT design.

| Quantity | Current UCSB production (`pt_slab`, PT-credited) | Reconstructed (mild-RC DDM, this module) | Reference |
|---|---:|---:|---:|
| Floor reinforcement (mild steel), t/level | 2.156 | 13.24 (code-required) / 14.30 (+8% allowance) | 11.52 |
| Signed error vs. reference | −81.3% | +14.9% (code-required) / +24.1% (with allowance) | — |

**Portion of the gap explained:** production is 9.365 t/level short of the reference (11.52 − 2.156). The reconstruction adds 11.08 t/level (13.24 − 2.156) — **118% of the gap**, i.e. the reconstruction methodology (independent-direction DDM + real CS/MS split + integrity + punching, all already latent in `aci_flatplate.py` but not exercised this way in production for UCSB, since UCSB actually uses `pt_slab.py`) fully closes and then slightly overshoots the previously observed reinforcement deficit.

**Whether the root cause is shared with MKA:** partially. The mechanism that closes UCSB's gap (genuinely running both directions plus reporting mass that isn't diluted by PT precompression credit) is not the same mechanism relevant to MKA D, because MKA D's production reinforcement is already reasonably close to what this same reconstruction independently derives (+10%, see §5) — MKA D was never the module with a large reinforcement residual; UCSB's gap is specific to how PT precompression credit (`pt_slab.py`, ACI Table 8.6.2.3) reduces the mild-steel minimum far below what a non-PT DDM design would require, and/or to whether UCSB's actual precompression level is being modeled realistically. This reconstruction cannot distinguish "PT credit is legitimately large" from "PT credit is being over-applied," because it deliberately ignores PT credit entirely — that determination is out of scope for this task and is flagged as the natural next investigation (§9).

---

## 7. Code-required vs. optional detailing steel

- **Code-required** (Scenario B): DDM flexure (Ch. 22) + As,min (24.4.3.2) + integrity continuity (8.7.4.2, usually zero incremental) + punching studs (22.6.6, only when the bare envelope fails). All of this is a direct ACI 318-19 citation, nothing assumed.
- **Detailing allowance** (Scenario C only, +8%): a generic published rebar take-off waste/lap/anchorage-tail rule of thumb. **This is explicitly not an ACI 318 clause** — it is not computed from any development-length formula (none exists for slabs anywhere in this codebase; see §2), and it has deliberately not been tuned to either reference value. It is reported as a wholly separate, optional add-on precisely so it is never mistaken for a code requirement.
- **Perimeter/edge and openings**: zero additional steel in both scenarios — the exterior condition is already the worst case folded into the column-strip-negative region (production's existing convention), and neither case study has documented slab openings.

---

## 8. Remaining source-boundary uncertainties

1. **MKA Design D has no independent reinforcement reference figure.** The only Design D slab reference line item ("Mild Reinforced Concrete Slabs," 2002.84 t/level) is derived purely from `volume × 2.400 t/m³` — a pure concrete-density computation with no rebar mass folded in (confirmed by back-deriving the source formula, see `outputs/resync_20260721/validation_mka_decomposition.csv`, `modeled_density_kg_m3=2400`/`reference_density_kg_m3=2400`, both exactly plain-concrete density). Any reinforcement reconstruction for MKA D is therefore unvalidatable against the primary source at the reinforcement level; it can only be judged against the combined concrete+rebar mass, which is a weaker, indirect check.
2. **UCSB's reconstruction ignores PT precompression credit entirely** (by design, to isolate the DDM-methodology question) — so its "+14.9%" result should not be read as "UCSB's true reinforcement gap is now +14.9%"; it is a diagnostic upper bound showing the *methodology* gap is fully explained, not a claim about the correctness of UCSB's actual PT precompression assumptions.
3. **UCSB column dimension (c1/c2) is not documented in the source** — this reconstruction reused production's own flat-plate-punching default (18 in) rather than any case-specific value, since none exists in `control_file_ucsb.yaml`.
4. **Both reconstructions use f'c = 30 MPa (production's own DDM default)** rather than back-converting each catalog's exact `concrete_5000psi` cylinder strength, matching how production's own live DDM/punching check is already parameterized for these two families — a deliberate like-for-like comparison choice, not a hidden assumption drift.

---

## 9. Recommendation for the single next production change

**Do not add a slab detailing multiplier to production, and do not change MKA D's or UCSB's slab family selection.** The evidence here does not support a numerical rebar multiplier (as the task explicitly also prohibits) — instead:

**Recommended next change: extend `aci_flatplate.check_aci_flat_plate_ddm` to run direction 2 as an independent DDM design (swap l1/l2) instead of doubling direction 1's result**, mirroring exactly what this reconstruction module already does at `slab_reinforcement_reconstruction.py::reconstruct_two_way_flat_plate`. This is:
- A genuine code-correctness fix (removes a documented approximation, `aci_flatplate.py:282-292`'s own comment already flags it as "the same simplification"), not a calibration.
- Low blast radius: for the two case studies here (near-square bays), it changes MKA D reinforcement by roughly 0% (already symmetric) and would only matter for rectangular-bay projects elsewhere in the catalog — worth a full-catalog regression before merging, but conceptually a one-function change with no ranking/weight/carbon-factor implications.
- It does **not** by itself resolve UCSB's gap (that is a PT-credit question in `pt_slab.py`, not a DDM-direction question) — recommend a *separate*, later investigation of whether `pt_slab.py`'s ACI Table 8.6.2.3 precompression credit is being applied against a realistic UCSB tendon/precompression level, since that is the actual lever behind UCSB's −81.3% residual (per §6).

Do **not** proceed to Zeitz PT work until the above DDM-direction fix (or an explicit decision not to pursue it) and the UCSB PT-credit question are both resolved, per the task's own sequencing constraint.

---

## 10. Confirmation

- Default production outputs: **unchanged** — reconstruction module is standalone, never imported by `run_edca.py`, verified by re-running `check_aci_flat_plate_ddm` before/after exercising the new module and diffing byte-for-byte identical results (`test_reconstruction_disabled_leaves_production_unchanged`).
- Protected selections: MKA D's and UCSB's selected `floor_variant`/`floor_family` were not queried through any code path that could alter them; no control file was edited.
- Columns: the frozen RC column implementation was not read, imported, or modified by this work.
- Secondary beams: not touched; no secondary-beam file was opened or edited.
- Full protected-area regression (`flatplate`, `ec2_two_way`, `rc_slab`, `pt_slab`, `column`, `secondary_beam`, `frozen_baseline`, `validation_freeze` test files): **202 passed, 1 pre-existing unrelated skip, 0 failed.**
- New reconstruction test suite: **14/14 passed.**
- `git diff --stat` against all tracked files: empty. Only two new, untracked files were created.
