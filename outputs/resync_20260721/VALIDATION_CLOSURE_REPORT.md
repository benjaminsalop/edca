# Validation Closure Report — 2026-07-21 (5th pass, no pipeline reruns)

This pass used only existing `outputs/resync_20260721b/` data, per instruction. No pipeline runs, no worktree, no background processes.

## MKA Design B — investigated thoroughly; initial finding was WRONG and corrected

I initially believed I'd found a catalog-wide units bug (AISC beam depth/moment_capacity stored in feet but tagged with a "unit" string my code's fallback logic didn't recognize as imperial). **I implemented and then reverted this fix** after directly testing it against the real canonical catalog data (`inputs/canonical/beam_systems.csv`) with the *original, unmodified* code: `_section_depth_m`/`_moment_knm` already convert `aisc_w410x60` correctly (depth=0.406m matching its "410" name, moment=414.0kNm matching real-world W410x60 capacity) — I had been inspecting the wrong file (`inputs/source/...`, which has blank unit-tag columns that canonical fills in). There was no units bug. I'm reporting this reversal explicitly rather than silently dropping it, since claiming a fix that doesn't apply would be worse than admitting the investigation needs another angle.

**The actual mechanism**, confirmed directly against `candidates_beam.csv`: moment capacity is *not* the binding constraint — mid-weight beams (e.g. `aisc_w360x110`, capacity 710.7kNm against a computed ~532kNm demand) correctly pass `pass_moment` but fail `pass_span`/`pass_steel_beam_sls`. The control file's `STEEL_BEAM_MAX_SPAN_DEPTH_RATIO=18` at a 9.0m span requires ≥0.5m beam depth; only AISC sections that deep, in this catalog's available rows, happen to be very heavy (500+ kg/m). I could not determine within this pass whether that's (a) a genuine catalog-population gap (no moderate-weight, ≥0.5m-deep sections exist in this catalog subset) or (b) the ratio=18 setting is unrealistically conservative for this project. Both are precisely bounded next steps, not vague hand-waving. `validation_mka_design_b_decomposition.csv` documents this with the full disproof of the units hypothesis and the real evidence for the span/depth mechanism.

## Kumar — targeted, not a new registry

- **RC-vs-PT mismatch: verified NOT present.** `design_option_rules.csv`'s Kumar rule is `resolution_type=ambiguous` and never resolves to any specific structural_class — confirmed it stays entirely within RC sub-families, never straying into PT. No mislabeled comparison exists currently.
- **GluLam beam deficit: confirmed and quantified.** Modeled primary+secondary glulam = 20.39t/level vs reference 40.52t/level (-49.7%). CLT floor: 44.44 vs 139.61t/level (-68.2%). Not decomposed to beam-count/spacing/section-area (would need the same rigor as the UCSB/Hawkins registries, not attempted this pass).
- `validation_kumar_decomposition.csv` written with these findings, no new registry framework added.

## Warneford — per-typology reconciliation from existing data

`validation_warneford_decomposition.csv`: compiled from the already-resolved 76-row Warneford mapping, grouped into 6 of the 8 named typologies (Flat slab, Two-way slab, PT slab, Hollowcore, CLT+steel, CLT+glulam). **Waffle slab and Composite Deck are genuinely absent** from the current 76-observation set — not fabricated. CLT+glulam has the worst mean error (41.0%, only 1/8 observations in band), consistent with the same timber-framing deficit pattern seen in Hawkins and Kumar — real evidence for a possibly-shared root cause, but not proven common across all three this pass.

## Workbooks — UCSB regenerated with a real fix; Warneford still copy-through

- **UCSB**: `UCSB_tool!BP2`/`BR2` (column concrete/rebar volume) updated from the stale 81-column values (197.45/7.58 m³) to the fixed 16-column values (39.00/1.50 m³, from `outputs/resync_20260721b/ucsb/`). Sheet1's own pre-existing formulas (`U9=UCSB_tool!BP2*2400/1000/2`, etc.) recompute automatically — no formula changes needed, matching the earlier decomposition exactly (46.80t/-2.45%).
- **Warneford**: still copied through unchanged — its formula structure (span-specific sheets, no single "My Option" column pattern like UCSB/Structural_BoM) would need dedicated tracing not completed this pass.
- **Zeitz** (Structural_BoM workbook): unchanged from the prior pass (U13/U14 fix, already verified).
- `validation_workbook_cell_mapping.csv`: 5 rows (2 Zeitz + 2 UCSB + 1 Warneford "not yet regenerated" marker).
- `reproduce.sh` already calls `generate_workbooks.py` (added in the prior pass); it now produces the UCSB fix automatically too.

## Frozen items — not revisited

UCSB column-count fix, MKA Design C/D thickness diagnosis, Hawkins reconciliation, Zeitz workbook fix, Zeitz PT `unsupported_structural_system` classification, observation-status vocabulary, and reproduction-script infrastructure are all unchanged from the prior pass, per instruction.

## Tests

357 passed, 1 xfail, 0 regressions (unchanged from prior pass — no test changes were needed this pass; MKA/Kumar/Warneford decompositions are new CSV artifacts, not code with dedicated tests).

## What remains, precisely

- MKA Design B: bug vs. legitimate-conservatism determination (2 concrete next-step hypotheses given)
- Kumar: glulam beam-count/spacing/section decomposition; column timber reference comparison
- Warneford: Waffle slab and Composite Deck typologies (need new observations); shared-timber-deficit proof across case studies
- Warneford workbook regeneration
- The clean-worktree reproduction proof (still not attempted — genuinely out of scope for this pass per instruction, remains an open item from prior passes)
