# Observation mapping schema — Phase 1

Replaces the lost `calibrated_predictions.csv` identity mapping with a new, deterministic, auditable system. Nothing here recovers or guesses at the old file's content; every field below is either copied from a still-extant authoritative source (cited) or computed from the frozen candidate's own production output.

## Schema (one row per obs_id, 98 rows)

Implemented as `scripts/observation_mapping/build_observation_mapping.py`, output at `outputs/observation_mapping/resolved_mapping.csv`.

| field | source | notes |
|---|---|---|
| `obs_id` | `outputs/calibration_v1/final_observation_status_matrix.csv` | pre-existing, authoritative, reference-side only (not a model artifact) |
| `case_study` | same | |
| `manifest_run` (manifest) | same | |
| `component` | same | |
| `design_option` (reference design-option label) | same | |
| `ref_mass_t` (reference mass) | same | never altered |
| `normalization area` / `number of floors` | `setup/control_files/control_file_<manifest>.yaml` (`NUM_FLOORS`) + the production output's own `normalization_area_m2`/`gfa_m2` columns | see "Normalization" below — these are already computed and emitted by the production code itself, not re-derived |
| `edca_field` (mass column, pre-resolution) | `final_observation_status_matrix.csv` | e.g. `floor_concrete_mass` |
| `output_column` (mass column, resolved) | derived by `resolve_output_column()`, a single generic (component, edca_field) -> production-output-column rule table (not per-obs_id) | e.g. `floor_concrete_mass_kg`; beam fields expand to `primary_beam_*`/`secondary_beam_*` by component |
| floor-family / primary-beam / secondary-beam / column / material constraints | `scripts/observation_mapping/design_option_rules.csv` | one row per **(case_study, design_option)**, not per obs_id — see "Design-option translation" below. Collapsed into a single `structural_class_pattern` field because the production output's own `structural_class` string already encodes floor system + beam material + column material in one self-describing, auditable value (e.g. `"CIP Flat Slab Floor, RC Columns"`) |
| span/bay constraints | implicit in `manifest_run` | each manifest is already run at one fixed span; no separate field needed |
| boundary transformation | `outputs/calibration_v1/boundary_transformations.csv` (8 rows, pre-existing, reused verbatim) | e.g. MK04's PT-tendon mislabel correction, H02's combined primary+secondary timber-beam line item |
| expected mapping cardinality | `resolution_type` in `design_option_rules.csv`: `unique` / `ambiguous` / `unavailable` | set once per (case_study, design_option), not guessed per row |

**Variant IDs are outputs, not inputs.** `floor_variant`, `beam_variant`, `column_variant` etc. are read off whichever row(s) survive the `structural_class` filter in the fresh manifest — they are never typed in by hand. The one narrow exception, per the task's own carve-out, is engineering-meaning corroboration: two pre-existing source workbooks (`outputs/mass_validation_fixes/UCSB_Comparison_populated_FIXED.xlsx`, `.../Warneford_Comparison_Regenerated_rowmatched_formulae_FIXED.xlsx`) explicitly state which structural system a design option represents (e.g. "Selected true column-supported PT flat-plate option ... RC Columns") — those sentences were used to disambiguate *engineering intent* (beamless vs. beam-supported PT slab), never to copy a specific variant ID string into the mapping.

## Design-option translation table

`scripts/observation_mapping/design_option_rules.csv`, 16 rows (one per unique `(case_study, design_option)` pair, not per obs_id — genericity is enforced structurally: every obs_id sharing a design option inherits the same rule). Columns: `resolution_type`, `structural_class_pattern`, `rationale`, `alternatives_considered_and_excluded`, `source_discriminator`. See the Phase 2 pilot audit for a worked example of how one row in this table was derived, and `PHASE3_4_REPORT.md` for the full table with every row's reasoning.

## Normalization convention

Production output (`summary_assemblies_ranked_mass.csv`) reports whole-building totals over `normalization_area_m2` (== `area_per_floor x NUM_FLOORS`). Reference masses in `final_observation_status_matrix.csv` are per typical floor level (confirmed against the "Weight (1 level)" column header in the source reconciliation workbook — see pilot audit). Default rule, applied uniformly:

```
model_mass_t = model_output_column_kg / 1000 / NUM_FLOORS
```

Overridden only where `outputs/calibration_v1/boundary_transformations.csv` already documents a different, specific normalization for a specific obs_id (8 rows, all pre-existing and reused verbatim, none newly invented this session).

## Audit-artifact fields (added 2026-07-15, mapping artifact repair)

Every row in `resolved_mapping.csv` additionally persists, when a candidate row exists: `case_id`, `assembly_id` (`manifest_row_ids`), `floor_variant`, `beam_variant`, `secondary_beam_variant`, `column_variant`, `normalization_area_m2`, `gfa_m2`. These are read directly off whichever assembly row(s) survived the `structural_class` filter — they do not participate in resolution logic and their addition does not alter any selection (verified: `resolution`, `model_mass_t`, `signed_pct_error`, and `in_band` are byte-identical before and after this change for all 98 rows). Populated for `uniquely_mapped` and `deterministically_tied` rows only; left blank for `ambiguous`/`unavailable`/`excluded_noncomparable` rows, where no single candidate row exists to read them from.

## Non-goals honored

- No obs_id ever appears as a literal string inside a filter condition — every filter keys off `(case_study, design_option)` or a `(component, edca_field)` pair, both far coarser than any single observation.
- No candidate is ever selected by comparing to `ref_mass_t`. Selection is entirely a function of the `structural_class` string match; `ref_mass_t` is joined back in only afterward, for reporting the diagnostic error.
- No fitting: every constant in this system (structural_class strings, NUM_FLOORS, the 8 boundary transformations) is copied from an existing file, not tuned.
