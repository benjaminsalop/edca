# UCSB Reinforcement Provenance Reconciliation — 2026-07-27

**Status: blocking contradiction resolved. No production change applied or recommended by this document. `run_edca.py` is restored to its pre-session state (no hunk from this session remains live). The candidate patch is preserved, unapplied, at `diagnostics/patches/ucsb_min_reinforcement_triple_count_fix.patch`. No golden fixture was read for writing, regenerated, or altered.**

> **ADDENDUM (2026-07-27, later same day)** — a second round of this dispute arose after the user cited "-1.70%" from an authoritative workbook I initially could not locate. Once supplied (`/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/UCSB_Comparison_populated.xlsx`), direct inspection resolved it definitively: **the "-1.70%" figure is itself the product of a formula defect inside that workbook** (a missing `÷2` in exactly one cell, `Sheet1!U6`), not a correction to this session's -50.9% finding. See §9 below. The original -50.9% figure (§1 of this document) stands, independently confirmed by the workbook's own underlying row-17 data once normalized consistently with every sibling row. **No EDCA production change is warranted by either round of this dispute.** The workbook itself was not modified — read-only inspection only.

---

## Immediate safeguards — confirmed

1. **`run_edca.py` change not committed.** Confirmed via `git log --oneline -- edca_code/scripts/run_edca.py` (last commit `718af6c`, 2026-07-19 era; nothing from this session) and `git status --short -- edca_code/scripts/run_edca.py` (shows ` M`, an unstaged working-tree diff only).
2. **No UCSB golden fixture regenerated or overwritten.** No file under `outputs/`, `tests/fixtures/`, or any `*_reference*`/`*_golden*` path was written to this session. All investigation was read-only against existing snapshot CSVs.
3. **The triple-count term is no longer described as a confirmed production defect** — see §5 (Determination) below: it is real arithmetic redundancy in one specific (non-selected) catalog family, not proven to be a defect there either, and irrelevant to UCSB's actual validation result.
4. **The exact patch is preserved separately**, and **the production file has been restored**: my one hunk was reverted out of the live `edca_code/scripts/run_edca.py` (back to the original `2.0 * (As_span + As_support + As_min) * 1e-6` expression, byte-identical to `HEAD`'s content at that location — verified: `git diff` now shows the same 8 pre-existing hunks that existed before this session touched the file, and 0 hunks from this session). The isolated, unapplied patch is at `diagnostics/patches/ucsb_min_reinforcement_triple_count_fix.patch`.
5. **No secondary-beam or column file was opened, read for content, or modified** during this reconciliation.

---

## 1. Exact origin of the accepted ≈ −51% (loosely "−0.5" as a fraction) UCSB result

*(Note on the user's "−0.5%" framing: no file in this repository contains a literal "−0.5%" UCSB reinforcement finding. The closest, well-documented, git-committed prior finding is commit `d9da043`'s own message: "floor mild reinf **−60.7% → −51.2%**". As a raw fraction, −51.2% ≈ **−0.512** — i.e. "approximately −0.5" if read as a fraction rather than a percentage. This document treats "the accepted result" as this ≈−51% finding, re-verified below against the current, live codebase, since it is the only well-evidenced prior UCSB mild-reinforcement finding this session could locate.)*

- **Control file**: `setup/control_files/control_file_ucsb.yaml` (`PROGRAM_DEFAULT: Assembly_ASCE`, `SPANS.range: [13.42]` ft, `STRUCTURAL_GRID.column_span_m: 10.1`, `INCLUDE_LATERAL_SYSTEM: true`).
- **Output directory (most recent available)**: `outputs/final_consolidated_20260724/ucsb/` (2026-07-24), read via `validation_line_items.csv` and `summary_assemblies_ranked.csv`.
- **Selected floor-system ID**: `floor_family=aci_short_span_pt_beam_6in`, `floor_variant=aci_short_span_pt_beam_6in_1`, paired with `beam_variant=aci_short_span_beam_8x16_1` (RC primary beam), `structural_class = "CIP PT Flat Slab Floor, RC Primary Beams, RC Columns"` — a **BEAMED** PT slab, matching the UCSB reference building's actual documented system (PT slab **with** concrete primary/band beams — see [`project_ucsb_remap_beamed_pt_20260722`] memory, 2026-07-22: "the reference building reports separate whole-building floor concrete (9,150 ft³) and beam concrete (1,630 ft³) — i.e. it's a PT slab **with** concrete primary/band beams, not the beamless flat plate this study had always compared against").
- **Generating function**: `edca_code/scripts/run_edca.py::_add_short_span_pt_beam_slab_options` (catalog-row generator) → `edca_code/scripts/code_checks/pt_slab.py::check_pt_slab` + `check_pt_slab_unbalanced_flexure` (the real per-project design check).
- **Reference reinforcement quantity**: 11.521246198 t/level — **mild bonded reinforcement only** (a separate PT-tendon reference figure exists independently; not summed here). Traced to source: `outputs/ucsb_independent_audit/qa_Source_Reconstruction.ndjson` row 7: `"Superstructure - Floor Rebar", 50.8 kip, → 23.042492396 t (whole-building, ×0.453592 kg/lb), ÷2 levels → 11.521246198 t/level`, note: `"two above-grade floorplates; source row is a building total"`.
- **Modeled reinforcement quantity**: `floor_rebar_mass_per_m2 = 6.282999715913515 kg/m²` (from `validation_line_items.csv`, `component=floor`, `edca_field=floor_rebar_mass_per_m2`) → **mild reinforcement only** (a separate `floor_pt_mass_per_m2 = 1.2365472838717146 kg/m²` tracks the PT tendon strand independently, confirmed not combined into `floor_rebar_mass_per_m2`).
- **Units**: kg/m² in the CSV; converted to t/level via `× area_m2_per_level / 1000`.
- **Floor count**: `NUM_FLOORS: 2` (control file).
- **Area basis**: gross floor area per level, `901.159488 m²` (`19,400 ft² GFA ÷ 2 levels`, converted).
- **Normalization basis**: per-level (both reference and modeled divided by 2 levels), whole-building-to-whole-building ratio is identical since both scale linearly by the same floor count.
- **Exact error formula**: `(modeled_t_per_level − reference_t_per_level) / reference_t_per_level × 100`.

**Computed**: `6.282999715913515 kg/m² × 901.159488 m² / 1000 = 5.6614 t/level`. `(5.6614 − 11.521246198) / 11.521246198 × 100 = **−50.87%**`.

**Verification against the original commit's own hand-calc** (`d9da043`, 2026-07-23, at that time using a 7in/14ft design point, since superseded by a 6in/14ft option added in `1df1c22` "Add lighter 6in PT slab... reduces concrete without moving the reinforcement result" — i.e. the 6in option was deliberately added to be reinforcement-equivalent to 7in): recomputing directly with today's live `pt_slab.py` functions at `h=6in (0.1524 m)`, `L=14 ft (4.2672 m)`, `w_sdl=20 psf`, `q_k=100 psf`:
```
sigma_cp_MPa = 0.6447 MPa   (below the 0.862 MPa ACI 318-19 Table 8.6.2.3 threshold -- credit NOT active)
As_bonded_min = 226.964 mm^2/m   (perpendicular-direction minimum)
As_span = 262.050 mm^2/m (flexure-governed)
As_support = 311.464 mm^2/m (flexure-governed)
As_total = (As_span + As_support) + As_bonded_min = 573.514 + 226.964 = 800.478 mm^2/m
-> 800.478e-6 * 7850 kg/m^3 = 6.2838 kg/m^2  (matches the live CSV's 6.282999715913515 to 4 significant figures)
-> 6.2838 * 901.159488 / 1000 = 5.6627 t/level
-> signed error = -50.85%
```
This reproduces the live CSV value essentially exactly, and lands within 0.4 percentage points of the ≈−51.2% figure documented in commit `d9da043` five days earlier at a slightly different (7in) design point on the same span — internally consistent.

**ACI 318-19 Table 8.6.2.3 credit status for the selected assembly**: `precompression_within_target = False` (`sigma_cp = 0.645 MPa < 0.862 MPa`). **No PT precompression discount is active** for the correct, selected UCSB assembly either — confirming the Stage-2 finding that the credit itself is not being misapplied, independent of which family is used.

---

## 2. Exact origin of the claimed +49.3% (withdrawn)

- **Case and control**: same control file (`control_file_ucsb.yaml`), same output directory (`outputs/final_consolidated_20260724/ucsb/`).
- **Selected assembly (as used in my prior report — INCORRECTLY treated as "the" UCSB comparison)**: `floor_family=aci_pt_flatplate_punch_9in`, `floor_variant=aci_pt_flatplate_punch_9in_1`, `structural_class = "CIP PT Flat Slab Floor, RC Columns"` — note the **absence** of "Primary Beams" in the structural-class label; this is a **BEAMLESS** two-way PT flat plate.
- **Modeled quantity**: `floor_rebar_mass_per_m2 = 19.087059200970096 kg/m²` (same CSV, same field name, different row).
- **Steel scope**: mild reinforcement only (same field convention as §1 — directly comparable in kind).
- **Units/floor count/normalization**: identical conventions to §1 (kg/m², ÷2 levels, same 901.159488 m²/level area).
- **Error formula**: identical to §1.
- **Exact function and line**: `edca_code/scripts/run_edca.py::_flat_plate_punching_code_check_rows`, the `is_pt` branch, the line `rebar_volume_m3_per_m2 = 2.0 * (As_span + As_support + As_min) * 1e-6` (pre-session; this is the line my (now-reverted) patch touched) — generated via `pt_slab.py::check_pt_flat_plate_with_punching_reinforcement`, a **different function** from `_add_short_span_pt_beam_slab_options`.

**Computed**: `19.087059200970096 × 901.159488 / 1000 = 17.203` t/level. `(17.203 − 11.521246198)/11.521246198 × 100 = **+49.30%**`.

**This is a real, correctly-computed number for the row it describes — but that row is not the UCSB comparison-basis assembly.** It is a different unit/scope/comparability question than the ±% figure suggests: both numbers share units, floor count, and normalization with the accepted figure (so it is not a units or scope mismatch in the technical sense) — but they describe **two structurally different assemblies** (beamless flat plate vs. beamed slab-on-band-beams), and only one of them (the beamed one, §1) is the assembly UCSB's validation actually selects and compares against. I should not have called this "the UCSB mild-steel error" without first confirming it was the same assembly as every other UCSB reinforcement finding in this repository's history — it is not.

---

## 3. Mandatory reconciliation table

All values are UCSB, per-level (÷2), 901.159488 m²/level, from `outputs/final_consolidated_20260724/ucsb/` unless noted.

| Quantity | Value | Units | Scope | Source function | Output field | In reference? | In accepted ≈−51% comparison? | Before candidate patch | After candidate patch |
|---|---:|---|---|---|---|---|---|---:|---:|
| Raw slab minimum-reinforcement term (`As_bonded_min`), beamed family, 6in/14ft | 226.964 | mm²/m | perpendicular (band) direction, one direction only | `pt_slab.check_pt_slab` | `As_bonded_min_mm2` | No (component, not a reported field) | Yes (as the 3rd additive term) | 226.964 (unaffected — patch never touches this function) | 226.964 (unaffected) |
| DDM/unbalanced flexural reinforcement (span+support), beamed family | 573.514 | mm²/m | spanning direction, top+bottom | `pt_slab.check_pt_slab_unbalanced_flexure` | `As_flexure_span_mm2`, `As_flexure_support_mm2` (post-`max()` with As_min) | No (component) | Yes | 573.514 (unaffected) | 573.514 (unaffected) |
| PT-related minimum bonded reinforcement (ACI 318-19 Table 8.6.2.3), beamed family | 226.964 | mm²/m | same as row 1 (this IS the "PT-related minimum" — same field) | `pt_slab.check_pt_slab` | `As_bonded_min_mm2` | No | Yes | unaffected | unaffected |
| Production mild reinforcement before aggregation (beamed family components) | 262.050 / 311.464 / 226.964 | mm²/m each | span / support / perpendicular | `_add_short_span_pt_beam_slab_options` (internal) | n/a (internal to catalog-row generation) | No | Yes (all 3 feed the final total) | unaffected | unaffected |
| Production mild reinforcement after aggregation, **beamed family (SELECTED, correct assembly)** | 800.478 → 6.284 | mm²/m → kg/m² | full panel, both directions (spanning mats + perpendicular minimum) | `_add_short_span_pt_beam_slab_options` | `floor_rebar_mass_per_m2` (via catalog `rebar_volume`) | — | **This is the accepted comparison quantity** | 6.283 (unaffected — different function from the patch) | 6.283 (unaffected) |
| Prestressing strand (PT tendon), beamed family | 1.2365 | kg/m² | one spanning direction (one-way tendon layout) | `pt_slab.check_pt_slab` → catalog `pt_volume` | `floor_pt_mass_per_m2` | No (separate PT reference line exists, not used here) | No | unaffected | unaffected |
| Combined slab reinforcement (mild+PT), beamed family | 7.520 | kg/m² | full panel | derived | `floor_rebar_mass_per_m2 + floor_pt_mass_per_m2` | No | No (accepted comparison uses mild-only) | unaffected | unaffected |
| Final reported floor steel, beamed family | 6.283 | kg/m² | mild only | as above | `floor_rebar_mass_per_m2` | — | **Yes — this is the number in §1** | 6.283 | 6.283 |
| Raw slab minimum-reinforcement term (`As_bonded_min`), **beamless punch family (NOT SELECTED)** | 405.294 (at 9in/9.0m; different geometry than the beamed family) | mm²/m | one direction (this family has no distinct "perpendicular" role documented for the 3rd term) | `pt_slab.check_pt_slab` | `As_bonded_min_mm2` | No | **No — not part of the selected assembly** | 405.294 | 405.294 |
| Production mild reinforcement after aggregation, **beamless punch family (NOT SELECTED)** | 2431.76 / 1621.16 → 19.087 / 12.727 kg/m² | mm²/m → kg/m² | full panel, doubled for 2 directions | `run_edca.py::_flat_plate_punching_code_check_rows` | `floor_rebar_mass_per_m2` (this family, not the selected one) | No | **No** | **19.087 kg/m² (3-term, pre-patch)** | **12.727 kg/m² (2-term, if patch were applied)** |
| Reference reinforcement quantity | 11.521246198 | t/level | mild only, whole-building ÷2 | reference workbook | `Superstructure - Floor Rebar` | — | — | unaffected | unaffected |
| Accepted validation comparison quantity | 5.661 t/level vs 11.521 t/level, **−50.87%** | t/level | mild only | as above (beamed family) | `floor_rebar_mass_per_m2` × area | — | — | **−50.87% (unaffected by patch)** | **−50.87% (unaffected by patch)** |

---

## 4. Controlled A/B test

**A. Current pre-patch behavior (live production, both families):**
- Beamed family (`aci_short_span_pt_beam_6in_1`, the SELECTED UCSB assembly): `floor_rebar_mass_per_m2 = 6.283 kg/m²` → 5.661 t/level → **−50.87%** vs. reference.
- Beamless family (`aci_pt_flatplate_punch_9in_1`, NOT selected): `floor_rebar_mass_per_m2 = 19.087 kg/m²` → 17.203 t/level → **+49.30%** vs. reference (not a UCSB validation number — this family is not compared against the reference for UCSB).

**B. Isolated triple-count patch applied (hypothetically — NOT applied to the live file):**
- Beamed family: **completely unaffected** — `_add_short_span_pt_beam_slab_options` does not call `_flat_plate_punching_code_check_rows` and shares no line with the patch. Value remains `6.283 kg/m² → 5.661 t/level → −50.87%`.
- Beamless family: would become `12.727 kg/m² → 9.635 t/level → −16.36%` (recomputed directly; this is a genuine change to THIS family's own number, but this family is still not the UCSB comparison basis).

**Conclusion of the A/B test**: **the patch does not change the accepted −50.87% (≈"−0.5" as a fraction) UCSB result at all**, under any interpretation, because the patch's target function is never invoked for UCSB's selected assembly.

---

## 5. Determination

Per the decision framework:

- **Is the accepted ≈−51% result already the authoritative figure?** Yes — re-derived directly from live code against the currently-selected assembly, matching (to within 0.4 points) the git-committed `d9da043` finding from four days before this session's most recent snapshot.
- **Does +49.3% apply only to a differently-scoped quantity?** Yes — it is a real, correctly-computed number for a **different assembly** (`aci_pt_flatplate_punch_9in_1`, beamless), not the one UCSB's validation selects (`aci_short_span_pt_beam_6in_1`, beamed). **The claim that the patch "improved UCSB validation" from +49.3% to −0.5% is withdrawn.**
- **Root cause type**: **comparison-boundary mistake** (wrong assembly selected for comparison in my prior analysis), not a stale-pipeline-state issue (both numbers came from the same, most-recent `outputs/final_consolidated_20260724/ucsb/` snapshot) and not an offsetting-defect situation (the two families' formulas are independent; neither compensates for the other).
- **Is the triple-count term itself a proven defect?** **Not established either way for the beamless family in isolation** — that family's own docstring/comments do not explain what the third `As_min` term is meant to represent (unlike the beamed family's function, which explicitly documents the analogous third term as "the perpendicular direction['s]... minimum," a genuinely distinct physical quantity, correctly additive). Since the beamless family is not currently selected for any case study this session verified, resolving that ambiguity is **not urgent** and is explicitly **not decided here**.

---

## 6. Recommendation

**Do not apply the candidate patch.** It has zero effect on UCSB's actual validation result (§4), and its justification (parity with the beamed family's arithmetic) does not hold — the beamed family's third term is a *documented, distinct* physical quantity, while the beamless family's third term's role is *undocumented*, so "remove it to match the beamed family's pattern" is not a sound inference. The patch remains preserved, unapplied, at `diagnostics/patches/ucsb_min_reinforcement_triple_count_fix.patch` for future review **if and when** the beamless family is actually selected for some case study and its arithmetic becomes decision-relevant.

**UCSB's real, accepted residual (≈−51%) is untouched by any of this session's work** and remains an open validation gap, consistent with the 2026-07-22 memory's own conclusion: a genuine catalog-granularity gap (no exact-fit imperial short-span PT+band-beam family; occupancy/live-load assumption uncertainty flagged but not resolved), not a code defect this session found evidence to fix.

---

## 7. Corrected wording for the prior report

`MKA_UCSB_STAGE0_1_2_REPORT.md`, §4 and §5 (the UCSB PT forensic trace and 5-scenario sensitivity table) analyzed the **wrong assembly** (`aci_pt_flatplate_punch_9in_1`, beamless — not UCSB's selected system, `aci_short_span_pt_beam_6in_1`, beamed). Every specific numeric claim in that report about "UCSB's" reinforcement (the +49.3%/−0.5% figures, the 5-scenario table, the "single next justified production change") should be read as describing the beamless punch family in isolation, **not** UCSB's actual validation comparison. The correct, current UCSB figure is **−50.87%** (§1 above), unaffected by anything in that report or this session. A dated correction notice has been appended to that file (see below) rather than deleting or rewriting its original text.

## 8. Confirmation

No golden fixture (anything under `tests/fixtures/`, or any file this repository treats as an accepted reference/golden output) was read for the purpose of writing, regenerated, or altered during this reconciliation. All reads were of pre-existing, already-generated output CSVs/ndjson files under `outputs/`, none of which were modified.

---

## 9. Second-round addendum: the workbook-cited "-1.70%" traced to a missing `÷2` in `Sheet1!U6`

### 9.1 File located
`/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/UCSB_Comparison_populated.xlsx` (supplied by the user; not present anywhere in the repository, its worktrees, or the home directory search performed beforehand — confirmed genuinely external). Read-only via `openpyxl`; **not modified**.

Cached values reproduce the user's cited figures exactly: `Sheet1!C6=23.042492396`, `D6=11.521246198`, `U6=11.325318553409545`, `AO6=-0.19592764459045497`, `AP6=-0.017005768405892283`.

### 9.2 Exact formula traced
`Sheet1!U6` (uncached, `data_only=False`): **`=UCSB_tool!AE17*7850/1000`**.

`UCSB_tool` row 17 (`assembly_id=2`): `structural_class="CIP PT Flat Slab Floor, RC Primary Beams, RC Columns"`, `floor_family=aci_short_span_pt_beam_6in`, `floor_variant=aci_short_span_pt_beam_6in_1`, `beam_family=aci_short_span_beam_8x16`, `beam_variant=aci_short_span_beam_8x16_1` — **this confirms row 17 is the same, correct, beamed assembly identified in §1** of this document as UCSB's selected structural system. No disagreement about which assembly is correct in this round.

`AE17` (`floor_rebar_volume_m3`) `= 1.442715739287841` m³. This is a **whole-building (both-levels) quantity**: `normalization_area_m2`/`gfa_m2` for this row `= 1802.318976 m²`, exactly `2 × 901.159488` (this session's established per-level area). `1.442715739287841 × 7850 / 1000 = 11.325318553...` t — matches `U6` exactly, confirming the formula's arithmetic is internally correct *as written* — the defect is that **it is missing a `÷2`** to convert this whole-building total to the per-level basis that `D6` (the reference side, `=C6/2`) uses.

### 9.3 Proof this is an isolated formula defect, not an intentional convention
Every sibling row in the same sheet, computing the same kind of tool-side quantity from the same `UCSB_tool` row (17), includes the `÷2`:

| Row | Component | `U` formula | Divides by 2? |
|---|---|---|---|
| 5 | Floor Concrete | `=UCSB_tool!AC17*2400/1000/2` | **Yes** |
| **6** | **Floor Rebar** | **`=UCSB_tool!AE17*7850/1000`** | **No — missing** |
| 7 | Wall Concrete | `=UCSB_tool!CC17*2400/1000/2` | Yes |
| 8 | Wall Rebar | `=UCSB_tool!CE17*7850/1000/2` | Yes |
| 9 | Column Concrete | `=UCSB_tool!BP17*2400/1000/2` | Yes |
| 10 | Column Rebar | `=UCSB_tool!BR17*7850/1000/2` | Yes |

Row 6 is the **only** row in this comparison table missing the `÷2` divisor that every other row applies to convert the same `UCSB_tool` row's whole-building quantity to a per-level basis. This is not a different, deliberate convention for reinforcement specifically — row 8 (Wall Rebar) and row 10 (Column Rebar) are both reinforcement quantities from the identical row 17, and both correctly divide by 2.

### 9.4 Corrected, apples-to-apples per-level comparison
Applying the same `÷2` every sibling row already uses: `11.325318553 / 2 = 5.662659277` t/level. Against the reference `11.521246198` t/level: **signed error = -50.850%**.

This is not a new, third number — it **independently reproduces this session's own live-production figure** (5.6614–5.6627 t/level, -50.85% to -50.87%, computed directly from `pt_slab.py`/`_add_short_span_pt_beam_slab_options` in §1, with no reference to this workbook at all). Two independent derivations — one from live production code, one from the authoritative workbook's own row-17 data corrected for its one missing divisor — converge on the same ≈-50.85% figure.

### 9.5 Determination
- **The workbook comparison as currently formulated (`AP6=-1.70%`) is reproducible but not correct** — it compares a whole-building (2-level) modeled quantity against a per-level reference quantity, an internal normalization-boundary error confined to one cell (`Sheet1!U6`) in the workbook, not a code-side defect.
- Per the decision rule ("if the workbook comparison is correct and reproducible, withdraw the ≈-50.9% claim"): the comparison is reproducible but **not correct**, so the ≈-50.9% (more precisely, ≈-50.85%) finding is **not withdrawn** — it is now doubly confirmed.
- **No production fix is warranted.** This is purely a workbook formula issue (a missing `/2`), external to this repository's code. Per the explicit instruction, the workbook was not altered — this finding is reported, not corrected in place. Whether to fix `Sheet1!U6` in that external file is the user's call, not this session's.
- UCSB's real, accepted mild-reinforcement residual remains **≈-50.85%**, an open validation gap consistent with the 2026-07-22 memory's own conclusion (catalog-granularity gap: no exact-fit imperial short-span PT+band-beam family at UCSB's true 13.42 ft bay), not a code defect this or the prior round found evidence to fix.

### 9.6 Confirmation
The externally-supplied workbook was opened read-only (`openpyxl`, both cached and formula views) and was not written to, saved, or altered in any way. No file inside this repository was touched during this second-round check.
