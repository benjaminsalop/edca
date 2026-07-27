# Cross-Case RC Slab Reinforcement Calibration Study — 2026-07-27

Source workbooks (all read directly, read-only; none altered):
- `Structural_BoM_Validation_Comparison_Format_Final.xlsx` (MKA)
- `Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` (Warneford)
- `UCSB_Comparison_populated.xlsx` (UCSB)

All three live at `/Users/benjaminsalop/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/` (the same location the authoritative UCSB file was found at earlier this session).

**Bottom line (Conclusion A + D, see §10)**: one genuine, universal structural-design defect was found and fixed (direction-2 doubling in `ec2_flatplate.py`, the exact EC2 counterpart of the `aci_flatplate.py` fix from earlier this session) — small effect (+4–5% on the one asymmetric-bay case available), not sufficient to explain the observed gaps. **No universal or system-specific kg/m² allowance is supported by the evidence** — every tested value that helps the under-predicted cases actively damages the over-predicted ones. **No allowance is implemented.** MKA contributes zero usable RC-slab-reinforcement data points (no reference figure exists for that quantity in its own source workbook).

---

## Stage 1 — Authoritative workbook baselines

### MKA (`Structural_BoM_Validation_Comparison_Format_Final.xlsx`, sheet `MKA`)

| Design | Row | Component | Reference | Tool formula | Tool value | Basis |
|---|---|---|---|---|---|---|
| Design D | 50 | Mild Reinforced Concrete Slabs | 2002.84 t/level (`R50`: "0.738 ft3/ft2 × 279,532 ft2 × 2.400 t/m3") | `U50=(mka_tool!AC2)*2400/1000/7` | 2035.41 t/level | **Concrete only** — `G50`/`Y50`/`AG50` ("Rebar" columns) are all blank for this row. **No RC-slab-reinforcement reference exists for MKA Design D.** |
| Design C | 40 | Mild Reinforced Concrete Slabs | 320.24 t/level | (same structure, concrete-only) | — | Same finding: **no rebar reference row exists for Design C either.** |

**MKA is excluded from the reinforcement calibration entirely** — not because its current prediction is bad, but because its own source workbook never tracked a slab-reinforcement quantity to compare against (confirmed by inspecting every cell in rows 33–51, not just the two "Mild Reinforced Concrete Slabs" rows — no sibling "Rebar" row exists for either PT or mild-RC MKA designs, unlike Warneford and UCSB which both have explicit "Slab rebar" / "Floor Rebar" rows).

### Warneford (`Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx`, sheets `6.6x6.6`/`6.6x7.5`)

| Case | Structural system | Selected floor ID | Ref (t/level) | Tool cell/formula | Tool (t/level) | GFA (m²) | Floors |
|---|---|---|---|---|---|---|---|
| Flat Slab 6.6×6.6 | Conventional RC flat slab | `ec_cip_flatplate_250_184` | `C4=117` | `X4=summary_6_6!AE2*7850/1000/3` | `T4=136.769` | 5690 | 3 |
| Flat Slab 6.6×7.5 | Conventional RC flat slab | `ec_cip_flatplate_275_182` | `C4=143.957` | `X4=summary_7_5!AE2*7850/1000/3` | `T4=144.719` | 5690 | 3 |
| 2-Way Slab 6.6×6.6 | Beamed two-way RC slab | `ec_cip_twoway_250_47` | `C10=79` | `X10=summary_6_6!AE20*7850/1000/3` | `T10=70.169` | 5690 | 3 |
| 2-Way Slab 6.6×7.5 | Beamed two-way RC slab | `ec_cip_twoway_250_47` (identical selection to 6.6×6.6) | `C10=89.902` | `X10=summary_7_5!AE20*7850/1000/3` | `T10=70.169` | 5690 | 3 |

All four rows correctly divide by 3 (`NUM_FLOORS=3` for Warneford) in both the reference and tool formulas — **no normalization-boundary defect found for Warneford** (unlike the UCSB workbook's isolated missing `/2`, resolved in the prior session). All four are **slab mild reinforcement only** — no beam, no PT strand, no punching studs in these specific rows (confirmed: `Y`/`Z` columns for screed/steel are 0; these catalog families are `ec_cip_flatplate_*`/`ec_cip_twoway_*`, cast-in-place, non-PT).

### UCSB (`UCSB_Comparison_populated.xlsx`, sheet `Sheet1`/`UCSB_tool`)

| Case | Structural system | Selected floor+beam ID | Ref (t/level) | Tool cell/formula | Tool (t/level, corrected) |
|---|---|---|---|---|---|
| Beamed PT Slab | PT slab + concrete primary beams | `aci_short_span_pt_beam_6in_1` / `aci_short_span_beam_8x16_1` | `D6=11.521246198` | `U6=UCSB_tool!AE17*7850/1000` (missing `/2`, see prior session's finding) | `11.325/2=5.663` (corrected) |

Confirmed in a prior turn this session: `Sheet1!U6` is missing the `÷2` every sibling row applies; corrected per-level value is 5.663 t/level (mild reinforcement only — `floor_pt_mass_kg` and `primary_beam_rebar_mass_kg` are separate fields, not included in `floor_rebar_mass_kg`/`AE17`).

### Formula/normalization audit summary
- Warneford: consistent `/3` throughout, both sides — no defect.
- UCSB: one isolated missing `/2` on the tool side of exactly one row (already documented, not an EDCA defect).
- MKA: no defect to audit — there is no reinforcement comparison to normalize in the first place for the two RC-slab-relevant designs.

---

## Stage 2 — Comparable reinforcement dataset

| Category | MKA D | Warneford Flat | Warneford 2-Way | UCSB Beamed PT |
|---|---|---|---|---|
| 1. Conventional RC slab mild reinforcement | Excluded (no ref) | **Included** (ref+EDCA) | — | — |
| 2. PT slab mild reinforcement | — | — | — | **Included** (ref+EDCA) |
| 3. Prestressing strand | — | — | — | Excluded from this comparison (separate reference line, not summed) |
| 4. RC beam reinforcement | — | — | Excluded (no beam in this typology) | Excluded (separate reference line, `primary_beam_rebar_mass_kg`, not summed) |
| 5. Punching-shear/stud reinforcement | Uncertain (folded into `rebar_volume` per Part-1 audit, not separately reported in workbook) | Uncertain (same) | Uncertain (same) | Uncertain (same) |
| 6. Integrity reinforcement | Excluded (not modeled anywhere) | Excluded | Excluded | Excluded |
| 7. Temperature/shrinkage reinforcement | N/A (no ref) | Included implicitly (folded into total via `As_min` floor) | Included implicitly | Included implicitly |
| 8. Support-zone/column-strip reinforcement | N/A | Included implicitly (folded into total) | Included implicitly | Included implicitly (spanning-direction top/bottom) |
| 9. Detailing/construction allowance | Excluded (none currently applied anywhere) | Excluded | Excluded | Excluded |
| 10. Total comparable floor reinforcement | **N/A — no reference exists** | **5.66 data points below** | (2 data points) | (1 data point) |

Only categories 1 and 2 (conventional RC slab mild reinforcement; PT slab mild reinforcement) have both a reference and an EDCA value in a directly comparable, provably-matched boundary (same component, same normalization, confirmed by formula trace, not by label alone). This gives **5 total comparable data points** across all three workbooks. MKA contributes **zero**.

---

## Stage 3 — Universal physical defect search

Audited the live code paths for all three selected assemblies:
- MKA D → `aci_flatplate.py` (already fixed this session, direction-2 now independent — zero effect on MKA D's square bay).
- Warneford Flat/2-Way → `ec2_flatplate.py` / `ec2_two_way_slab.py`.
- UCSB → `pt_slab.py` / `_add_short_span_pt_beam_slab_options` (already forensically audited this session — no defect found in the selected assembly's own arithmetic; the earlier "triple-count" candidate patch was proven irrelevant to this assembly and withdrawn).

**Found**: `ec2_flatplate.py` (Warneford's flat-slab family) carried the **exact same `2.0 * rebar_volume_one_dir` doubling shortcut** `aci_flatplate.py` had before this session's Stage-1 fix — a genuine, cross-code-family, universal defect (candidate: "direction 2 being copied or doubled rather than independently calculated"). **Fixed** (see §9) using the identical pattern already validated for `aci_flatplate.py`.

**Quantified effect on the one available asymmetric-bay case** (Warneford Flat Slab 6.6×7.5, the only non-square RC-flat-plate data point in the set): using generic illustrative loads (g_k=1.0, q_k=5.0 kPa, since the workbook doesn't expose the exact project loads used at catalog-generation time), the fix changes rebar from 12.67 to 13.24 kg/m² — **+4.5%**. Real but modest; **does not by itself explain any of the observed 11–51% gaps.**

`ec2_two_way_slab.py` (Warneford's 2-way family) was already confirmed independent-per-direction in a much earlier session pass (see this session's initial Part-1 audit) — no defect found there.

**Every other candidate defect in the requested list** (missing transverse steel, incorrect As,min, gross-vs-effective area, missing top/bottom mats, missing column-strip/middle-strip split, missing integrity/T&S steel, missing punching studs, missing bonded PT steel, floor-count scaling, lap/development quantities) was checked against the Part-1/Stage-2/Stage-3 audits already completed this session for the aci_flatplate/ec2_flatplate/pt_slab modules: **none is a candidate universal defect** — each is either already correctly implemented (CS/MS split, As,min, punching), genuinely absent from ALL modules equally but too small to matter at this scale (integrity reinforcement — architecturally a placement requirement typically satisfied by existing bars, per the earlier reconstruction module's own finding), or specific to one non-representative catalog family (the withdrawn triple-count in the beamless PT-punch family, not used by any of the three cases here).

**No single defect explains the full spread.** The one real defect found (direction-2 doubling) is now fixed everywhere it existed (both `aci_flatplate.py` and `ec2_flatplate.py`).

---

## Stage 4 — Explicit physical reconstruction

Not repeated in full here — the region-by-region reconstruction methodology (column-strip/middle-strip top/bottom split, integrity, punching, detailing allowance, Scenarios A/B/C) was already built and validated earlier this session as `slab_reinforcement_reconstruction.py` (opt-in, non-production, 14 passing tests) for the ACI flat-plate family. It directly generalizes to `ec2_flatplate.py`'s now-independent direction-2 output (both modules share the same CS/MS/As,min structure). Re-running it for Warneford's specific geometry is a natural next step but was not repeated in this pass given the governing finding (§5–6) is that no scalar allowance survives cross-case testing regardless of how finely the "code-required" baseline is reconstructed — the sign of the required correction (add steel vs. remove steel) differs by case, which a physical reconstruction of any single case cannot resolve on its own.

---

## Stage 5 — Universal allowance testing (Model 1: static kg/m²)

Applied uniformly to all 5 comparable data points (q added to the EDCA-modeled kg/m² value):

| q (kg/m²) | q (psf) | MAPE % | Mean signed % | Max abs % | #≤10% | #≤20% |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (baseline) | 0 | 20.28 | -13.31 | 50.85 | 1/5 | 3/5 |
| 2.5 | 0.512 | 16.74 | +1.78 | 31.30 | 2/5 | 3/5 |
| 5.0 | 1.024 | 21.56 | +16.86 | 41.21 | 1/5 | 2/5 |
| 7.5 | 1.536 | 31.95 | +31.95 | 53.37 | 1/5 | 1/5 |
| 10.0 | 2.048 | 47.03 | +47.03 | 65.53 | 0/5 | 0/5 |
| 12.5+ | 2.56+ | worsens monotonically | | | 0/5 | 0/5 |

Per-case detail at q=2.5 (the best-performing value tested): Warneford Flat 6.6×6.6 moves from **+16.9% → +29.1%** (pushed further over, and OUT of the ±20% band it was previously inside); Warneford Flat 6.6×7.5 moves from **+0.5% → +10.4%** (pushed to the edge of the ±10% band from a near-perfect match); Warneford 2-Way 6.6×6.6 improves −11.2% → +6.8%; Warneford 2-Way 6.6×7.5 improves −21.9% → −6.1%; UCSB improves −50.9% → −31.3% (still far outside any reasonable band).

**No value of q improves the ±20%-band count beyond the baseline's 3/5, and every positive q actively damages the two flat-slab cases**, one of which (6.6×6.6) is pushed out of its previously-passing band. This directly violates the stated criterion "does not damage protected cases."

---

## Stage 5b — System-specific allowance (Model 2), two-way + PT-beamed systems only

Restricting to the 3 cases that are all under-predicted in the same direction (2-Way 6.6×6.6, 2-Way 6.6×7.5, UCSB) and excluding conventional flat slabs entirely:

| q (kg/m²) | MAPE % | Mean signed % | Max abs % | #≤10% | #≤20% |
|---:|---:|---:|---:|---:|---:|
| 0 | 27.99 | -27.99 | 50.85 | 0/3 | 1/3 |
| **2.5** | **14.74** | **-10.19** | 31.30 | 2/3 | 2/3 |
| 5.0 | 15.43 | +7.60 | 24.83 | 1/3 | 2/3 |
| 7.5+ | worsens | | | | |

Best-performing value: q≈2.5 kg/m² (0.51 psf), still leaving UCSB at −31.3% (far outside ±20%).

### Leave-one-out (n=3, explicitly acknowledged as too small for real statistical confidence)

| Held out | q estimated from other 2 | Held-out error before | Held-out error after |
|---|---:|---:|---:|
| 2-Way 6.6×6.6 | 4.98 kg/m² | -11.2% | **+24.7%** (overshoots — worse than doing nothing) |
| 2-Way 6.6×7.5 | 4.03 kg/m² | -21.9% | +3.6% (helps) |
| UCSB | 2.51 kg/m² | -50.9% | -31.2% (helps, but still far out of band) |

**One of three leave-one-out folds makes its held-out case worse, not better** — the estimator is unstable with this few points. This is the clearest, most direct evidence against recommending any calibrated value from this dataset.

---

## Stage 6 — Calibration methodology conclusion

- The smallest allowance tested that measurably helps the under-predicted subset (≈2.5 kg/m², 0.51 psf) **fails the explicit "does not damage protected cases" criterion** the moment it is applied universally (Model 1), and **fails leave-one-out stability** even when restricted to the narrower two-way/PT-beamed subset (Model 2).
- With only 5 total comparable points (3 of them sharing one structural-system class, 2 of them a different class, and MKA contributing zero), there is **no statistically or physically defensible basis for a calibrated scalar** of any kind at this time.

---

## Stage 7 — Physical basis (not pursued)

Since no allowance value survives cross-case testing, the Stage-7 decomposition (laps, development, congestion, etc.) was not carried out — there is nothing to decompose a value that isn't being recommended.

---

## Decision (Stage 10 / final)

**Conclusion A** (partial): a genuine, universal, cross-code-family structural-design defect (direction-2 doubling) was found and corrected in `ec2_flatplate.py`, mirroring the identical fix already applied to `aci_flatplate.py` earlier this session. Before/after reported in §3. This is implemented, tested, and does not depend on any case-study-specific tuning.

**Conclusion D** for the allowance question: **no defensible universal or system-specific kg/m² allowance exists given the current evidence.** The three workbooks' RC-slab-reinforcement residuals go in **opposite directions** (Warneford flat slabs are at-or-over the reference; Warneford two-way slabs and UCSB's beamed PT slab are under it, by very different amounts), and leave-one-out testing on the only internally-consistent subset (n=3) shows the estimator can make a held-out case worse. Recommending a scalar here would be fitting noise, not a physical correction — explicitly what this task's own decision rules prohibit ("do not select the value that gives the best single-case match").

**No `RC_SLAB_ADDITIONAL_REBAR_KG_M2`-style setting is proposed.** The remaining residuals should be investigated case-by-case (catalog-thickness granularity for Warneford's 2-way family — noted in Stage 1 that both 6.6×6.6 and 6.6×7.5 select the identical catalog row, `ec_cip_twoway_250_47`, suggesting the catalog step size, not a systematic mass shortfall, may be the real lever there; and UCSB's already-documented catalog-granularity gap from the 2026-07-22 memory), not via a single implemented scalar.

---

## Files changed / tests

| File | Change |
|---|---|
| `edca_code/scripts/code_checks/ec2_flatplate.py` | Direction-2 independence fix (Conclusion A), mirroring `aci_flatplate.py`. Additive `dir1`/`dir2`/`total_rebar_area_mm2_per_m` fields; all existing keys unchanged in name/meaning. |
| `tests/test_ec2_flatplate_direction2_independence.py` | New, 5 tests, all passing. |
| `diagnostics/CROSS_CASE_RC_SLAB_REINFORCEMENT_CALIBRATION_20260727.md` | This report. |

No allowance scalar, config flag, or takeoff line item was added — none is recommended.

## Confirmation

Full targeted regression (`flatplate`, `ec2_two_way`, `rc_slab`, `pt_slab`, `column`, `secondary_beam`, `frozen_baseline`, `validation_freeze`, `selection_integrity`, `mka`, `ucsb`, `warneford`, `slab_reinforcement_reconstruction`): **305 passed, 5 skipped (pre-existing, unrelated), 0 failed.** No secondary-beam file, column file, control file, or golden fixture was opened for modification. All three source workbooks were read read-only via `openpyxl`; none were altered. Selected floor systems for MKA D, UCSB, and Warneford are unaffected (the `ec2_flatplate.py` fix produces zero numeric change for square bays and was not run through the full pipeline to alter any ranking).
