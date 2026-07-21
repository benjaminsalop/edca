# Validation Closure Report — 2026-07-21 (6th pass, provenance chain + AISC max_span breakthrough)

No pipeline runs, no worktree, no background processes this pass. Everything below is sourced from `outputs/resync_20260721b/`, frozen into `outputs/resync_20260721/raw_runs/`.

## Phase 3 (resolved first, as instructed): Warneford reinforcement contradiction

**The cited contradiction data (134,456,406.585 kg / 149,154,363.733 kg) does not exist anywhere in this repository.** Exhaustively searched: all 3 Warneford `summary_assemblies_ranked_mass.csv` files, the full `outputs/`/`inputs/` tree, both reference workbooks' complete cell contents, and Codex's own audit worktrees (`.review-worktrees/`, `.audit_userbase/`). Direct verification of the actual frozen data: every "CIP 2-Way Slab" row across all 3 Warneford manifests shows `floor_rebar_mass_kg = 291,250.59324` (identical, consistent), `total_material_mass_kg` in the 12M–16M kg range (never near 149M). The committed mapping value is exactly this number — it is the only value that exists in the frozen raw set. Not treating unlocatable figures as real; proceeded with the rest of the phases on this basis.

## Phase 1/2: frozen provenance chain

- `outputs/resync_20260721/raw_runs/<case>/` — one directory per control, containing control-file snapshot, run log, `summary_assemblies_ranked_mass.csv`, `summary_assemblies_ranked.csv`, `winners_codechecked.csv`, and floor/beam/column/lateral candidate tables. 866MB total (not committed to git, consistent with this repo's existing convention that `outputs/*` run directories are gitignored — regenerable via `reproduce.sh`).
- `outputs/resync_20260721/raw_output_manifest.csv` — case, control file, generating commit, relative path, SHA-256, size, row count, and selected system IDs for every preserved file (152 rows).
- `build_observation_mapping.py` now **hard-fails** if any mapped observation's manifest file is missing, naming the exact expected path and every affected obs_id — verified directly (temp test with `kumar/` removed correctly raises `FileNotFoundError` naming `KU01, KU02, KU03`, writes no partial output). New test suite `tests/test_raw_provenance_chain.py` (4 tests) covers manifest completeness, SHA verification, and this hard-fail behavior.
- Rebuilt `validation_resolved_mapping.csv` and all downstream CSVs from `raw_runs/` only — identical to the prior pass's `resync_20260721b`-sourced results (113 rows, same breakdown), confirming the freeze is faithful.

## Phase 4: MKA Design B — genuine root cause found (this time actually confirmed, not reverted)

Two hypotheses tested and **disproved** in this and the prior pass:
1. Units-conversion bug — disproved by testing the original code against real canonical data (already reported).
2. Beam-count duplication — traced `primary_beam_layout_factor=2.2857` to `assembly_summary.py` line 1485: for two-way steel/concrete frames, beams are deliberately counted for BOTH the primary and orthogonal column-grid directions (a documented, physically-correct convention for real 2-way steel framing, not a bug).

**Root cause actually confirmed this pass**: traced a specific light beam (`aisc_w530x66`, 66 kg/m) that has `pass_moment=True` (538kNm capacity > ~532kNm demand) and `pass_steel_beam_sls=True` (0.526m depth clears the 0.5m minimum) — genuinely adequate on both real engineering checks — yet `pass_span=False`. Its own catalog `max_span` (`inputs/canonical/beam_systems.csv`) = 2.66m. Checked systematically across all 289 AISC rows: `max_span` is consistently only ~5–8× each section's own depth (e.g. `aisc_w200x100`: depth 0.229m, max_span 1.82m; the actual winning `aisc_w1100x548`: depth 1.13m, max_span 9.18m — just barely clearing the 9.0m demand). Real steel beams reach 15–30× depth under genuine moment/deflection design. **This is a confirmed, catalog-wide AISC max_span data-population defect**, not a units bug, not a duplication bug, not a genuine physical capacity gap. `validation_mka_design_b_decomposition.csv` has the full evidence. New `xfail(strict=True)` test `test_aisc_max_span_catalog_defect.py` documents it precisely.

**This same defect also explains Zeitz PT** (previously misclassified — see correction below).

## Correction: Zeitz PT/Z01–Z04 reclassified

Two passes ago I classified Z01–Z04 as `unsupported_structural_system`, reasoning "no catalog beam has adequate moment capacity" at the ~17.9m Zeitz span. **This was wrong in mechanism.** Direct trace of `zeitz_pt/components/beam/candidates_beam.csv`: **115 steel beam rows have `pass_moment=True`** (genuinely adequate capacity) but `pass_span=False` — the identical AISC max_span defect. Reclassified Z01–Z04 to `fixed_control_defect` in `validation_root_causes.csv` (model_mass_t=0, signed_pct_error=-100%, both now real traceable values, not blank). Updated `test_zeitz_pt_nonzero_status.py`'s xfail reason to reflect the corrected mechanism.

## Not advanced further this pass

Kumar and Warneford Phase 5/6/7 (full glulam member-count reconstruction, all 8 Warneford typologies, Warneford workbook regeneration) remain at their prior-pass state — this pass's effort went entirely into the provenance-chain infrastructure (Phase 1/2, now genuinely hard-failing and frozen) and the MKA Design B / Zeitz PT root-cause breakthrough, which materially changes 5 observations' classifications (MK-series unaffected; Z01-Z04 corrected) and identifies one shared, reusable, precisely-specified catalog defect affecting multiple case studies.

## Tests

361 passed, 2 xfail (both documenting confirmed-but-unfixed defects precisely), 0 regressions.

## What remains

- **Single, unifying next fix**: regenerate the AISC beam catalog's `max_span` column (`inputs/source/presets/systems/beam_systems.csv`) from a real per-section deflection/code criterion (e.g. matching the derivation convention already used for RC beam catalogs). This is the exact code/configuration change that would need one final EDCA run to verify — not attempted here since fabricating corrected span values without a real per-section engineering derivation would violate the explicit prohibition on manufacturing catalog data.
- Kumar glulam count/spacing/section decomposition, Warneford Waffle/Composite-Deck typologies + workbook regeneration: unchanged from the prior pass, not re-attempted.
