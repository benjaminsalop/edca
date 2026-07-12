# Final Repair Cycle — 2026-07-12

Preceded by the secondary-beam/column reconciliation audit (see conversation artifacts). This directory holds
the outputs of the follow-on repair-and-calibrate cycle.

**Authoritative package** (persistent, provenance-tracked): [outputs/final_runs/](../../final_runs/) (8 manifests
+ [manifest_provenance.csv](../../final_repair_2026_07_12/manifest_provenance.csv)) and
[outputs/final_repair_2026_07_12/](../../final_repair_2026_07_12/) (extraction script + corrected table).
Final commit: **8cb26fa** (on top of the structural/data fixes in **4d8d5b9**).

**Closeout correction:** an independent audit caught that W13/W41/W61/MK04 (PT tendon observations) still showed
null predictions in the first revision of this package, and that the manifest reruns lived only in a session-local
scratchpad rather than a persistent directory. Both are fixed in commit 8cb26fa — see item 6 below and
`outputs/final_repair_2026_07_12/build_final_observation_table.py`.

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
   assembly mass summary (previously computed correctly upstream, then dropped). Reaches
   `summary_assemblies_ranked_mass.csv` as `floor_pt_mass_kg` / `pt_mass_kg`.
6. **(commit 8cb26fa)** `outputs/final_repair_2026_07_12/build_final_observation_table.py` — the
   observation-to-model mapping table still recorded `mass_column_used=NaN` for the 4 PT tendon rows (W13, W41,
   W61, MK04) even after fix #5 landed, so they still showed as "model output missing" despite fix #5 making a
   real, near-exact model quantity available. Fixed by correcting the mapping in the extraction pipeline (no
   prediction value hand-set) and adding a regression test
   (`tests/test_final_observation_table_pt_propagation.py`) asserting a nonzero upstream PT quantity cannot
   become null downstream.

All 228 tests pass (`PYTHONPATH=. python3 -m pytest tests/ -q`) — 223 from commit 4d8d5b9 + 2 new PT-propagation
regression tests + 3 pre-existing tests now collected.

**Note:** `assembly_summary.py` and `assembly_mass_summary.py` carried a large body of prior *uncommitted* changes
in the working tree before this session (not authored in this session). Commit 4d8d5b9 necessarily bundles them
since git cannot separate uncommitted hunks by author within one file. Fixes 1–5 are the complete and exact scope
of that commit's session changes. Fix 6 (commit 8cb26fa) touches only new files — no bundling.

## Files

- `outputs/final_runs/<case>/` — the 8 authoritative manifest reruns (Warneford 6.6/7.5/9.0, UCSB, Hawkins, MKA,
  Kumar, Zeitz), regenerated from git commit 4d8d5b9.
- `manifest_provenance.csv` — per-run git commit, exact command, start/end UTC timestamp, exit status,
  control-file SHA-256, catalogue-input SHA-256.
- `build_final_observation_table.py` — the production extraction pipeline (not a manual CSV patch).
- `final_corrected_observation_table.csv` — all 92 observations, before/after signed error, corrected status
  category (`in_band`, `out_of_band_open`, `unexplained_open`, `corrected_mapping_fixed`, `catalogue_gap_open`,
  `model_output_missing`, `reference_aggregation_mismatch`, `holdout_untouched`), plus `numerically_in_band` for
  reconciling classified vs. numeric in-band counts.

## Headline metrics (comparable observations, n=87/92)

| Metric | Before | After |
|---|---|---|
| Within −20%/+10% band (classified) | 39.8% | **49.4%** (42/87) |
| Within −20%/+10% (numeric, any status) | — | 43/87 — delta is MK01 (holdout, −18.5%) |
| Within ±10% (secondary) | 36.1% | 44.8% |
| MAE | 24.2% | 21.7% |
| Median abs. % error | 20.0% | **11.1%** |
| RMSE % | 33.2% | 32.5% |
| Signed bias | −16.1% | −12.2% |

model_output_missing: **3** (U04, H02, KU03 — genuine `other_structural` scope gaps, no modeled equivalent exists).
The 4 PT rows left this category after the mapping fix: W13 +0.07%, W41 +0.52%, W61 +2.35% (all in-band); MK04
(MKA holdout) −99.7%, reported honestly rather than hidden.

## Reproduction commands

```
PYTHONPATH=. python3 -m pytest tests/ -q

bash outputs/final_repair_2026_07_12/run_final_manifests.sh
# regenerates all 8 manifests into outputs/final_runs/<case>/, writes manifest_provenance.csv

PYTHONPATH=. python3 outputs/final_repair_2026_07_12/build_final_observation_table.py
# production extraction pipeline -> final_corrected_observation_table.csv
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
   aggregation mismatch) — reclassified as non-comparable. Remaining holdout rows (including MK04, now
   comparable) are large-error but left untouched per the no-tuning-on-holdout rule.
5. **3 `other_structural` rows** (U04, H02, KU03): no modeled quantity exists at all for these reference line
   items — a genuine scope gap, not a defect.
