# Continuation checkpoint

**Resume from commit:** `01d3e96` (plus a pending rerun of ucsb/hawkins/mka/kumar/zeitz launched
after this commit to confirm the steel-column standardization fix in `5256fba` doesn't affect
their non-Warneford steel columns — check `outputs/final_runs/<case>.log` timestamps to see if
that finished; if not, it's not a code dependency, just a freshness/completeness check).

## What's done (this pass, commits 5256fba, 01d3e96)

- **Item 1 (steel columns) — substantially resolved.** `_select_column_schedule()` in
  `edca_code/scripts/core/assembly_summary.py` now standardizes steel-material column schedules
  to the ground-storey (worst-case demand) section reused at every level, instead of independently
  optimizing each floor. RC columns untouched (still per-floor, already accurate). Result: W20, W48,
  W68 now in-band; W23, W51, W71 (all "Steel with CLT Slabs" specifically) improved a lot but remain
  outside band (-41.1%, -26.5%, -25.0%). **Open sub-question:** why does the CLT-floor pairing lag
  the hollowcore-floor pairing by ~15-20 points even after standardization? Hypothesis not yet
  tested: CLT floor self-weight may still be underfeeding column axial demand relative to hollowcore
  (check `_column_axial_demand`/whatever computes `demand_kn` in `_select_column_schedule` — does it
  use the same floor self-weight fallback fixed for beams in an earlier commit, or a different path?).

- **Item 2 (timber columns) — catalogue-gap theory disproved, real cause still open.** Tested the
  same standardization fix on W27/W75: only -79.8%→-74.5% and -80.6%→-74.2%, nowhere near closing.
  Reference-implied required average section mass (~137 kg/m) is ~5x any structurally plausible
  single standardized member at this catalogue's densities. Reclassified `catalogue_gap_open` →
  `unexplained_open`. **Not yet tested:** whether the real building uses paired/built-up timber
  columns (2x count), a materially different bracing/core system misattributed as "columns," or
  whether `column_count_per_floor` (currently 169, same grid as steel/RC options) is itself wrong
  for a timber-frame building (timber grids are sometimes tighter due to shorter achievable spans).

## Not started (must not be skipped)

- **Item 3 — full Warneford family sweep.** The instruction lists these families explicitly, none
  investigated yet: slab depth/two-way span logic, PT slab selection, floor rebar, beam rebar,
  primary-beam sizing, column mass (RC), column rebar. Candidate starting point: the observation
  table's `out_of_band_open` rows for Warneford (grep `corrected_status_category==out_of_band_open
  and case_study==Warneford` in `outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/
  final_corrected_observation_table.csv`) — group by `edca_field` to find the family with the most
  rows, start there (highest leverage per the user's own instruction to prioritize multi-row causes).

- **Item 4 — secondary-beam full residual reconstruction table.** The user wants, for W19/W22/W26/
  W47/W50/W67/W70/W74: model count, model total length, model kg/m, predicted mass, reference mass,
  reference-implied total length AND reference-implied kg/m (two different framings of the same
  gap, both requested), then a check against each of: perimeter beams, edge beams, trimmers, doubled
  members, both-directions, connection/splice steel, fireproofing, standardization-to-heavier-
  sections, section-schedule-by-bay-or-floor. Most of the raw numbers already exist in
  `outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/warneford_beam_column_quantity_reconstruction.csv`
  (Codex's file) and in this session's hand calcs (see conversation), but they have not been
  assembled into the single table the user asked for, and the specific perimeter/trimmer/splice/
  fireproofing hypotheses have not been individually quantified — only asserted as plausible. To
  actually quantify "doubled members" or "both directions," rerun the layout-factor logic
  (`_beam_layout_factors` in assembly_summary.py) with each hypothesis's multiplier applied and
  compare against the reference-implied requirement number for that row.

- **Item 5 — final full regeneration.** Once items 3-4 land: rerun all 8 manifests fresh (script:
  none currently exists for a one-command all-8 run other than manually looping
  `PYTHONPATH=. python3 edca_code/scripts/run_edca.py --control setup/control_files/control_file_<cs>.yaml
  --systems inputs/canonical/{floor,beam,column,lateral}_variants.parquet --materials
  inputs/canonical/materials.csv --occupancies inputs/canonical/occupancies.csv --no-sweep --out
  outputs/final_runs/<cs>` for cs in warneford_6.6/7.5/9.0, ucsb, hawkins, mka, kumar, zeitz), run
  `PYTHONPATH=. python3 -m pytest tests/ -q`, run `python3 scripts/calibration_consistency_audit.py`
  (Codex's audit script — check it still points at the right paths after this session's file moves),
  and regenerate final metrics from `outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/
  final_corrected_observation_table.csv`.

## Current metrics (as of commit 01d3e96, 92 comparable observations)

MAE 21.8%, in-band (−20%/+10%) 54.3% (50/92). By case study: Warneford 76 obs, 17.3% MAE, 57%
in-band; Zeitz 4 obs, 5.2% MAE, 100% in-band; Hawkins 2, 126.7% MAE, 50%; UCSB 3, 39.2% MAE, 33%;
MKA 6, 45.1% MAE, 17%; Kumar 1, 29.2% MAE, 0%. 232 tests pass.

## Exact next command

```
cd /Users/benjaminsalop/Desktop/Oxford/Research/edca
python3 -c "
import pandas as pd
df = pd.read_csv('outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv')
sub = df[(df.case_study=='Warneford') & (df.corrected_status_category=='out_of_band_open')]
print(sub['edca_field'].value_counts())
print(sub[['obs_id','design_option','edca_field','ref_mass_t','after_signed_error_pct']].to_string(index=False))
"
```

Then pick the `edca_field` with the most rows and start item 3 there — trace its live computation
path in `edca_code/scripts/core/assembly_summary.py`, form one hypothesis, test it against 2-3 of
that family's rows by hand before writing any code.
