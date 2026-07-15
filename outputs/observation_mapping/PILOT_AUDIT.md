# Phase 2 — Pilot observation audit: W01

## Selection

**W01**: case_study=Warneford, manifest=warneford_6.6, component=floor_slab, design_option="RC Flat Slab 6.6x6.6", edca_field=floor_concrete_mass, ref_mass_t=3073.0, final_status=calibration_included.

Chosen because: (a) the design intent is stated explicitly ("RC" = reinforced concrete, "Flat Slab" = a named floor system, "6.6x6.6" = a square bay already fixed by the manifest choice), and (b) `warneford_6.6` is a square-bay case study unaffected by either frozen correction's most dramatic effect (the `warneford_9.0`/`hawkins` total outages), so the pilot's own resolution is not entangled with those larger before/after changes — a clean first test of the mapping *methodology* on its own.

## Step 1 — Translate the reference description into explicit filters

"RC Flat Slab" is read as: floor system = flat, beamless slab (bare "flat slab", no drop-panel/waffle qualifier -> the catalog's plain `flat_slab` family, not `flat_slab_drop_panel`, which is a separately-named sibling family in `inputs/source/presets/systems/floor_systems.csv`); material = concrete throughout (floor **and** columns, since no other material is named and no beams are named at all — flat slabs bear directly on columns).

Translated to the production output's own `structural_class` field (a single self-describing string emitted by the real production ranking code, not something built for this task): **`"CIP Flat Slab Floor, RC Columns"`**.

## Step 2 — Candidate counts after every filter

| stage | candidate count |
|---|---|
| all rows in `warneford_6.6/summary_assemblies_ranked_mass.csv` | 70 |
| filtered to `floor_family` in the flat-plate catalog family (`ec_cip_flatplate_*`) | 3 (one per competing column material: RC / steel / timber) |
| filtered to the exact `structural_class == "CIP Flat Slab Floor, RC Columns"` | **1** |

The `structural_class` string already carries the column-material distinction (`"CIP Flat Slab Floor, RC Columns"` vs. `"...Steel Columns"` vs. `"...Timber Columns"` are three separate, exact strings) — so filtering on it directly reaches a single row without a separate manual column-material step.

## Step 3 — Unique candidate / tie-break

**One unique candidate**, no tie-break needed. (Had more than one row survived — e.g. if the design option under-specified column material — the model's own carbon-minimizing rank order, already present in the `rank`/`rank_carbon` columns of the same output file, would be the designated tie-break; not needed here.)

Resolved variant IDs (outputs of the process, not typed in): `floor_variant = ec_cip_flatplate_250_184`, `column_variant = ec_gravity_column_350x350` (beam_variant is null — flat slabs have no beams by definition).

## Step 4 — Compute the model mass

From the matched row: `floor_concrete_mass_kg = 10,242,000`. Declared normalization: this value is a whole-building total (`normalization_area_m2 = gfa_m2 = 17,070` = `area_per_floor (5,690 m2) x NUM_FLOORS (3)`, both read directly from the production output and `setup/control_files/control_file_warneford_6.6.yaml`). The reference figure is per typical floor level — confirmed against the "Weight (1 level)" column header in `outputs/mass_validation_fixes/Warneford_Comparison_Regenerated_rowmatched_formulae_FIXED.xlsx`, sheet `6.6x6.6` (used only to confirm which basis the reference number is on, not to select a variant).

```
model_mass_t = 10,242,000 / 1000 / 3 = 3414.0 t
```

## Step 5 — Selected variant IDs and audit trail

- Filter chain: `manifest_run=warneford_6.6` -> `structural_class == "CIP Flat Slab Floor, RC Columns"` -> 1 row.
- Selected: `floor_variant=ec_cip_flatplate_250_184`, `column_variant=ec_gravity_column_350x350`, `beam_variant=NaN` (none), `secondary_beam_variant=NaN` (none).
- `floor_concrete_mass_kg=10,242,000` -> `model_mass_t=3414.0` (÷1000÷3 floors).
- Full row and 68 sibling rows: `outputs/candidate_combined_20260715/warneford_6.6/summary_assemblies_ranked_mass.csv`.

## Step 6 — Diagnostic-only comparison to the frozen historical row

`ref_mass_t = 3073.0`. Signed error = `(3414.0 - 3073.0) / 3073.0 x 100 = +11.10%` — just outside the `+10%` acceptance-band ceiling. This number played **no role** in selecting the candidate above (the filter chain never referenced `ref_mass_t`); it is reported here purely as the Phase 4 diagnostic output.

Cross-check only, not used for selection: the historical (lost-lineage-adjacent) `outputs/calibration_v1/uncalibrated_row_results.csv` independently recorded `model_mass_t=3414.000000` for W01 under the pre-correction production code — an exact match to this session's independently-rederived value, which is expected (this pilot observation's floor system was never touched by either frozen correction) and serves as a sanity check on the mapping mechanics, not as a basis for the mapping itself.

## Outcome

**Pilot passes**: one unique, deterministic candidate, resolved without reference to `ref_mass_t` and without any obs_id-specific logic (the filter is keyed on `(case_study="Warneford", design_option="RC Flat Slab")`, which 3 other obs_ids — W02, W03, W04 — also resolve through identically). Proceeding to Phase 3.
