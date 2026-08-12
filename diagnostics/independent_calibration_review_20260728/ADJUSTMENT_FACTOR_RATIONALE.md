# Adjustment-Factor Rationale — DRAFT, NOT A RECOMMENDATION

**Status: `blocked_pending_codex_baseline`. No factor is recommended, fitted, or activated by this document.**

Date: 2026-07-28. Author: independent calibration-methodology review (not Codex).
Scope: mass only. Carbon is out of scope for every statement below.
Signed-error convention throughout: `(EDCA − reference) / reference`. Band: `−20% ≤ e ≤ +10%`.

---

## Why nothing is finalized

Two independent blockers, either of which alone is sufficient:

1. **No frozen analytical baseline.** `diagnostics/pre_adjustment_baseline_20260728/`, `VALIDATION_SCOPE_MAPPING.csv` and `VALIDATION_SCOPE_SCHEMA.md` were all confirmed absent on 2026-07-28 (checked at the start of this session and again before writing). Without a frozen "before", any fitted coefficient is unreproducible.

2. **The reference workbooks in this repo are stale.** See `WORKBOOK_FORMULA_AUDIT.csv`, `defect_class = STALE-REPO-COPY`. The copies in `inputs/reference_workbooks/` are dated 21–25 July; the authoritative OneDrive copies are dated 27–28 July and already fix several of the largest residuals (MKA `/8`→`/7`, MKA `U50` `kumar_tool`→`mka_tool`, Warneford `T` sum ranges). Fitting a factor against the repo copies would be fitting workbook defects, not physics.

A third, methodological blocker is described in `CALIBRATION_LIMITATIONS.md`: the effective sample size is far smaller than the row count suggests.

---

## Candidate 1 — `secondary_beam_scope_factor` (steel)

**Mechanism.** The reference takeoffs count perimeter/edge members and a denser joist layout than EDCA lays out. This is a *scope* difference, not a sizing error: the measured reference/EDCA ratio is 2.54–3.73 across six Warneford rows, which is far too large and too consistent to be a member-selection error, and it does not vary with the direction of the span-length trend the way a sizing error would.

**Evidence.** `calibration_specs/secondary_beam_quantity_calibration_report.md` fits a single global factor of 3.02 and reports 0/6 → 6/6 in band, MAE 69.68% → 14.74%.

**Why not finalized.** (a) The six "cases" are three typologies × three spans, and the EDCA secondary-beam quantities are *not* independent across spans — see the cross-span duplication finding below. The honest independent count is closer to two. (b) A factor of ~3 is large enough that it is more accurately described as a missing model behaviour (EDCA is not laying out the members at all) than as a calibration coefficient. The correct fix is probably a layout change owned by Codex, not a multiplier. (c) The composite family has no component-level secondary-beam quantity in any live output, so a third of the intended population cannot be checked.

**Recommended disposition:** treat as a Codex model-scope question first; only consider a factor if the layout is confirmed correct and the gap persists.

## Candidate 2 — `secondary_beam_scope_factor_timber`

Same mechanism as candidate 1, timber families. Two rows. **Below any defensible minimum for fitting.** Listed only so it is not silently folded into the steel factor.

## Candidate 3 — `column_practical_minimum`

**Mechanism.** Reference column schedules standardize one section over several storeys and sit above the analytical minimum; EDCA sizes each storey to its own demand. This is the one candidate in this list with a *documented, physically coherent* mechanism in this repository, and with the "is EDCA under-designing?" question already closed: `RC_COLUMN_AXIAL_CAPACITY_FORENSIC_AUDIT.md` resolved all 267 `CAPACITY_TOO_LOW` findings as audit false positives with **0 true capacity failures**. So the low EDCA value reflects practice, not under-design.

**Evidence.** `COLUMN_PRACTICAL_MINIMUM_AND_PARKING_SCOPE.md` already implements this as an **opt-in, general mechanism deliberately kept separable from any calibration factor** — that separation is correct and should be preserved.

**Why not finalized.** MKA column residuals cannot be read at all until the `/7` divisor defect is fixed (they are biased low by 12.5% before any physical interpretation). Re-derive after correction.

## Candidate 4 — `glulam_column_allowance`

**Mechanism.** Sparse glulam column catalog; nearest available section materially lighter than the reference member.

**Why not finalized.** The prior registry fitted 2.0 on **2 calibration rows with 1 held out**, and MAE got *worse* (59.65% → 61.31%). A factor that increases error on its own fitting objective is not a calibration result. This is a catalog gap; the fix is catalog rows, not a multiplier.

## Candidate 5 — `screed_extent_assumption`

**Mechanism.** The reference states no screed thickness or extent; EDCA applies a fixed thickness over the full plate area, giving a constant +74% on every span with an *identical* EDCA value.

**Why not finalized — and why it should never become a factor.** A constant offset that does not respond to span is an input-assumption difference, not a physical model error. It belongs in the control inputs and in `REFERENCE_BOUNDARY_MATRIX.csv`, graded C (sensitivity only). Turning it into a multiplier would hide an unresolved boundary question.

## Candidate 6 — `primary_beam_span_catalog_repair`

**Not a factor.** The confirmed AISC `max_span` catalog defect (root cause shared by MKA-B, Zeitz-PT and Warneford, per memory `project_final_validation_closure_20260721`) drives selection to under-sized long-span primary beams. Listed here only to prevent it from being mis-specified as a calibration coefficient. It is a catalog repair owned by Codex.

---

## Ruled out, on existing evidence — do not revisit without new data

**Any RC slab reinforcement allowance (universal or system-specific).** `diagnostics/CROSS_CASE_RC_SLAB_REINFORCEMENT_CALIBRATION_20260727.md` tested this directly and concluded that **every tested value that helps the under-predicted cases actively damages the over-predicted ones**. MKA contributes zero usable data points (its source workbook never tracked a slab-reinforcement quantity). This is a genuine negative result and should be respected as one.
