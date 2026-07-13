# Continuation checkpoint

**Resume from commit:** `84c8be5` (steel-column fix, properly scoped, verified working) plus this
checkpoint commit. A background rerun of ucsb/hawkins/mka/kumar/zeitz was launched to confirm the
steel-column fix doesn't regress those case studies' own steel-column observations (none currently
in the comparable set, but MKA/Kumar have steel-frame design options explored in their manifests) —
check `outputs/final_runs/<case>.log` timestamps; if that finished, verify no MKA/Kumar/UCSB/Hawkins
metrics changed unexpectedly before trusting the table below.

## Item 1 (steel columns) — COMPLETE

All 6 Warneford steel-column observations (W20, W23, W48, W51, W68, W71) are now in the -20%/+10%
band. Root cause: steel frames are conventionally reused unchanged across floor-infill options
being compared (same steel frame, different floor systems), so the column schedule should be sized
for the worst-case ULS load among steel-compatible floor options (precast/composite/timber material
families only — explicitly excluding poured-in-place `material_family=="concrete"` floors, which
the code's exploratory cross-product also technically pairs with steel beams but which are not real
design options). Implemented in `edca_code/scripts/core/assembly_summary.py`
(`build_assembly_rankings`, pre-pass computing `_max_sw_uls_steel_floors`, applied in the column
selection call when `col_mat == "steel"`). See commit `84c8be5` for full detail, including the
first (over-broad, regressive) attempt in `f6913e9` that this corrects.

## Item 2 (timber columns) — CONFIRMED still open, no further lever available this session

Checked whether the same cross-floor-option approach could help W27/W75: `klh_floor_5s_120mm_tl_9`
(CLT, `material_family=="timber"`) is the ONLY timber-family floor system at each Warneford span —
there is no heavier timber-family sibling floor to borrow a worse-case demand from, so this lever
is structurally unavailable for timber (unlike steel, which had hollowcore+CLT+composite as
siblings). Reference-implied section mass (~137 kg/m average) remains ~5x the heaviest structurally
plausible standardized member. Real cause (count, built-up/paired members, or a different
structural system) still not identifiable from available source material. Do not re-attempt
cross-floor-option standardization for timber without new evidence — this has now been checked and
ruled out, not just skipped.

## Item 3 (Warneford family sweep) — still in progress, only beam_steel_mass triaged

From the last checkpoint: `beam_steel_mass` (5 rows) — 9.0m over-predictions explained by catalogue
discretization (Category B, done); 6.6/7.5m under-predictions (W18, W21, W49) have deflection ruled
out (see item 4 below), next untested hypothesis is point-load-vs-UDL moment coefficient
(`_BEAM_SIMPLE_MOMENT_COEFF` in assembly_summary.py) — quantify by hand for 1-2 rows before coding.

**Not yet triaged:** `floor_rebar_mass` (4 rows, signs disagree, no single-multiplier fix possible —
see prior checkpoint), `floor_concrete_mass` (3), `beam_rebar_mass` (2), `column_concrete_mass` (2,
likely already small/near-band from earlier cycles — verify against current table before spending
time), `column_rebar_mass` (2), `beam_concrete_mass` (1), `beam_timber_mass` (1). Re-run the triage
query below against the now-updated table (steel columns moved out of `out_of_band_open` into
`in_band`, so the family counts will have shifted) before picking the next family.

```
cd /Users/benjaminsalop/Desktop/Oxford/Research/edca
python3 -c "
import pandas as pd
df = pd.read_csv('outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv')
sub = df[(df.case_study=='Warneford') & (df.corrected_status_category=='out_of_band_open')]
print(sub['edca_field'].value_counts())
"
```

## Item 4 (secondary-beam residual) — deflection ruled out (see prior checkpoint `f6913e9`), no new
work this sub-pass. The full residual-reconstruction table the user asked for (perimeter/edge/
trimmer/splice/fireproofing/standardization/schedule-by-bay quantification for each of the 8 rows)
has still not been assembled as a single table — most raw numbers exist scattered across this
session's hand calcs and `warneford_beam_column_quantity_reconstruction.csv`, but they have not
been consolidated, and only "catalogue discretization" (primary beams, 9m cases) and "deflection
ruled out" (all beams) have been actually verified among the requested checks. Perimeter beams,
edge beams, trimmers, doubled members, both-directions, connection/splice steel, and fireproofing
remain unquantified.

## Item 5 (final regeneration) — in progress

Warneford (all 3 spans) is fresh as of commit `84c8be5`. UCSB/Hawkins/MKA/Kumar/Zeitz rerun launched
at checkpoint time to restore full freshness after the steel-column code change — confirm it
completed and that none of those case studies' metrics moved before reporting final numbers.
Consistency-audit script (`scripts/calibration_consistency_audit.py`, authored by Codex earlier in
this session) has not been re-run this pass — check it still targets the current file locations
before relying on it.

## Metrics as of commit 84c8be5 (Warneford fresh, others pending freshness confirmation)

92 comparable observations, MAE 21.2%, in-band 57.6% (53/92). Warneford: 76 obs, 16.5% MAE, 61%
in-band. Zeitz 100% in-band. 232 tests pass.
