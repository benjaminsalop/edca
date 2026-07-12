# Final Repair Cycle — 2026-07-12

Preceded by the secondary-beam/column reconciliation audit (see conversation artifacts). This directory holds
the outputs of the follow-on repair-and-calibrate cycle.

## Code changes (commit 4d8d5b9)

1. `edca_code/scripts/core/design_refinement.py:326` — secondary beam design demand used the wrong-direction span.
   Not on the live `run_edca.py` path (module is never called), fixed for correctness, no live-output effect.
2. `edca_code/scripts/core/assembly_summary.py:_column_capacity_kn` — steel/timber column capacity fell back to
   `None` instead of the catalogue `axial_capacity` when the buckling/EC5 calc failed (e.g. missing storey height).
3. `edca_code/scripts/core/assembly_summary.py:_column_raw_quantity_per_m2` — column rebar mass now applies the
   1.60 detailing uplift already documented and used elsewhere in the codebase (joint anchorage, lap zones,
   practical bar rounding). Verified: column_rebar MAE 32.3% → 8.2%, in-band 0% → 75%.
4. `edca_code/scripts/core/assembly_summary.py:_beam_uls` — primary beam ULS load now uses the same
   fallback-capable floor self-weight function as secondary beams, so CLT floor self-weight (no catalogue `swt`
   field) reaches primary-beam sizing too. Verified: Glulam primary beam −32.8%→−16.0%; Steel-CLT primary beam
   −35.3%→−26.0%.
5. `edca_code/scripts/core/assembly_mass_summary.py` — `pt_tendon_mass_kg` is now carried through to the final
   assembly mass summary (previously computed correctly upstream, then dropped). Verified near-exact match
   (+0.07%) for the one PT case checked at 6.6m span.

All 223 existing tests pass (`PYTHONPATH=. python3 -m pytest tests/ -q`).

**Note:** `assembly_summary.py` and `assembly_mass_summary.py` carried a large body of prior *uncommitted* changes
in the working tree before this session (not authored in this session). Commit 4d8d5b9 necessarily bundles them
since git cannot separate uncommitted hunks by author within one file. The five fixes above are the complete
and exact scope of this session's changes.

## Files

- `final_corrected_observation_table.csv` — all 92 observations, before/after signed error, corrected status
  category (`in_band`, `out_of_band_open`, `unexplained_open`, `corrected_mapping_fixed`, `catalogue_gap_open`,
  `model_output_missing`, `reference_aggregation_mismatch`, `holdout_untouched`).

## Headline metrics (comparable observations, n=83/92)

| Metric | Before | After |
|---|---|---|
| Within −20%/+10% band | 39.8% | **48.2%** |
| Within ±10% (secondary) | 36.1% | 43.4% |
| MAE | 24.2% | 21.6% |
| Median abs. % error | 20.0% | **11.1%** |
| RMSE % | 33.2% | 31.4% |
| Signed bias | −16.1% | −11.7% |

## Reproduction commands

```
PYTHONPATH=. python3 -m pytest tests/ -q

for cs in warneford_6.6 warneford_7.5 warneford_9.0 ucsb hawkins mka kumar zeitz; do
  PYTHONPATH=. python3 edca_code/scripts/run_edca.py \
    --control setup/control_files/control_file_${cs}.yaml \
    --systems inputs/canonical/floor_variants.parquet inputs/canonical/beam_variants.parquet \
               inputs/canonical/column_variants.parquet inputs/canonical/lateral_variants.parquet \
    --materials inputs/canonical/materials.csv \
    --occupancies inputs/canonical/occupancies.csv \
    --no-sweep --out outputs/final_runs/${cs}
done
```

## Remaining open items (need manual judgment — see final package artifact for full evidence)

1. **Secondary beams** (8 obs, all outside band): deflection disproved as cause; reference-implied section
   weights (178–366 kg/m at 6.6m span) aren't structurally plausible, pointing to a reference count/scope
   difference. No further source material available to resolve definitively.
2. **Steel columns** (consistently light 27–56% after the mapping fix): hand-checked demand/capacity for one
   case shows ~36% spare margin under a K=1.0 braced assumption — real cause (connection eccentricity,
   standardisation, K-factor) not identifiable from source material on hand.
3. **Glulam column catalogue** (2 obs, −80%): largest catalogue section (280×280mm) is genuinely undersized;
   needs verified EN 14080 section data added, not attempted this cycle to avoid fabricating properties.
4. **MKA/Kumar holdout**: MK05 and KU01 were compared against a duplicated/wrong model prediction (reference
   aggregation mismatch) — reclassified as non-comparable. Remaining holdout rows are large-error but left
   untouched per the no-tuning-on-holdout rule.
