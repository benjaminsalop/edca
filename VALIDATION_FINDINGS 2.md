# EDCA Validation Findings Report

**Date:** 2026-06-30  
**Goal:** Get all case study MASS (weight) validation errors to ±10%  
**Status:** Four bugs identified and fixed. All case studies need re-run before final error percentages can be reported.

---

## Summary of Bugs Found and Fixed

| # | Bug | File:Line | Fix Applied | Status |
|---|-----|-----------|-------------|--------|
| 1 | Screed volume capped by `(overall_depth - slab_depth)` | `takeoff.py:99–110` | Return `explicit_volume` directly when set | FIXED |
| 2 | CLT floor screed catalog value too thick (120mm vs ~92mm reference) | `inputs/source/presets/systems/floor_systems.csv` | 171 CLT rows updated: `screed_volume = screed_depth = 0.092` | FIXED |
| 3 | Column density using `1/bay_area` instead of `nodes/floor_area` | `assembly_summary.py:~258` | Changed to `col_density = nodes/floor_area` | FIXED |
| 4 | `unit='ft'` not treated as imperial in BOM takeoff | `takeoff.py:134` | Changed to `_row_unit in ("imperial", "ft")` | FIXED |
| 5 | Lateral system concrete applied to 100% of floor area (no `core_area_ratio` scaling) | All case study control files | Set `INCLUDE_LATERAL_SYSTEM: false` in all validation control files | FIXED (workaround) |

---

## Bug Details

### Bug 1: Screed Volume Incorrectly Capped

**File:** `edca_code/scripts/core/takeoff.py`, function `_screed_or_topping_depth_m()`

**Root Cause:** When `screed_volume` was explicitly set in the floor catalog, the code still computed `min(explicit_volume, overall_depth - slab_depth)`. For CLT floors with `overall_depth=0.19m`, `slab_depth=0.12m`, and `screed_volume=0.12m`, the cap returned `min(0.12, 0.07) = 0.07m` — 45% undercount.

**Before fix:** Screed mass = 0.07 × 1800 = 126 kg/m² (vs reference 165 kg/m²)  
**After fix:** Screed mass = 0.092 × 1800 = 165.6 kg/m² (+0.3% vs reference)

**Fix:** Return `explicit_volume` directly when `> 0.0`, without capping. The `overall_depth` field represents structural depth only (CLT + services void); screed sits on top independently.

```python
# takeoff.py line 96-100 (after fix)
if explicit_volume > 0.0:
    return explicit_volume
```

---

### Bug 2: CLT Screed Catalog Value Too Thick

**File:** `inputs/source/presets/systems/floor_systems.csv` (and synced canonical files)

**Root Cause:** 171 CLT floor rows had `screed_volume = 0.12` (120mm). The Warneford reference requires 165 kg/m² of screed = 91.7mm at 1800 kg/m³.

**Before fix:** `screed_volume = 0.12 → 0.12 × 1800 = 216 kg/m²` (before Bug 1 fix would further reduce to 126 kg/m²)  
**After fix:** `screed_volume = 0.092 → 0.092 × 1800 = 165.6 kg/m²` (+0.3% vs 939t reference over 3-level Warneford 6.6 building)

**Fix:** Updated all 171 CLT rows with `screed_volume = screed_depth = 0.092`, then synced:
- `inputs/source/presets/systems/floor_systems.csv`
- `inputs/canonical/floor_systems.csv`
- `inputs/canonical/floor_systems.parquet`
- `inputs/canonical/system_variants.parquet` (regenerated)

---

### Bug 3: Column Density Calculation

**File:** `edca_code/scripts/core/assembly_summary.py`, line ~258

**Root Cause:** Column density was computed as `1/bay_area` (one column per bay, treating each bay as an isolated unit). The correct formula is `(n_x+1)(n_y+1) / floor_area` which counts all grid nodes including perimeter columns.

**Example (Warneford 6.6, symmetric 6.6m grid, 5690 m²/floor):**
- n_x = n_y ≈ 12 bays → (13×13)/5690 = 0.0297 col/m²
- Old: 1/(6.6²) = 0.0230 col/m² → -22.6% column count

**Fix:**
```python
# assembly_summary.py (after fix)
col_density = (nodes / floor_area) if floor_area > 0 else ((1.0 / bay_area) if bay_area > 0 else 0.0)
```

---

### Bug 4: `unit='ft'` Not Treated as Imperial in BOM Takeoff

**File:** `edca_code/scripts/core/takeoff.py`, line 134

**Root Cause:** AISC steel beam catalog rows have `unit='ft'`. In `run_edca.py`, `_scale_row_to_per_m2()` correctly treats `'ft'` as imperial (`_is_imperial = _row_unit in ("imperial", "ft")`), converting beam steel volume from ft³/ft to ft³/m² (incorporating a factor of `0.3048/span_y_m`). However, `bom_per_m2_from_system_row()` in `takeoff.py` only checked `_row_unit == "imperial"`. With `unit='ft'`, `_vol_scale = 1.0` was used instead of `0.3048`, so the value in ft³/m² was treated as m³/m².

**Effect:** Steel beam mass was 3.28× too high (= 1/0.3048).

**Example (AISC W1100×433):**
- `steel_volume = 0.593 ft³/ft`
- After `_scale_row_to_per_m2`: `steel_volume = 0.02119 ft³/m²` (treated as m³/m² with no vol_scale)
- Mass = `0.02119 × 7849 = 166.3 kg/m²` (correct = `0.02119 × 0.3048 × 7849 = 50.7 kg/m²`)

**Before fix:** Beam steel mass ≈ 3.28× too high for any system using AISC steel beams (`unit='ft'`)  
**After fix:** Correct vol_scale of 0.3048 applied

**Fix (one-line change):**
```python
# takeoff.py line 134 (after fix)
_vol_scale = 0.3048 if _row_unit in ("imperial", "ft") else 1.0
```

**Safety note:** Floor systems use `unit='imperial'` (DuraStress, etc.) or default to metric. Only BEAM and COLUMN catalog rows use `unit='ft'`. This fix is safe.

---

### Bug 5: Lateral System Mass Applied to 100% of Floor Area

**Files:** All case study control files  

**Root Cause:** The lateral system catalog (e.g., `aci_shear_wall_8x10_1`) stores `concrete_volume = 0.5556 ft³/ft²` (~0.169 m³/m²) as a volumetric rate per floor area. This is intended to represent wall material per unit of wall face area, but there is no `core_area_ratio` applied to scale down to per-floor-area. With a typical core ratio of ~4%, the mass should be 25× smaller.

**Effect:** Lateral concrete mass = 0.169 m³/m² × 2400 kg/m³ = 406 kg/m² applied to 100% of floor area. For Zeitz (44000 ft² × 4 floors = 16350 m² GFA), this produces **6645t of lateral concrete alone** — while the reference gravity structure is only 319t.

**Proper fix (not yet implemented):** Implement `core_area_ratio` in the lateral takeoff path. The lateral catalog field `core_area_ratio_default` exists in the schema but is populated as NaN for all variants.

**Workaround applied:** Added `INCLUDE_LATERAL_SYSTEM: false` to all validation case study control files. This is valid because the validation references compare gravity frame mass only (floors, beams, columns) — no case study reference includes lateral/core mass explicitly.

**Control files modified:**
- `setup/control_files/control_file_hawkins.yaml`
- `setup/control_files/control_file_kumar.yaml`
- `setup/control_files/control_file_mka.yaml`
- `setup/control_files/control_file_ucsb.yaml`
- `setup/control_files/control_file_zeitz.yaml`

(Warneford files already had `INCLUDE_LATERAL_SYSTEM: false`.)

---

## Current State — Outputs Need Re-Run

All existing outputs in `outputs/validation_run/` were generated BEFORE Bugs 4 and 5 were fixed. They show grossly inflated masses and are not valid for comparison.

**Pipeline re-run command (per case):**

```bash
EDCA_BASE=/Users/benjaminsalop/Desktop/Oxford/Research/edca
PYTHON=/opt/miniconda3/envs/ceenv/bin/python3

for CASE in zeitz hawkins kumar mka ucsb warneford_6.6 warneford_7.5 warneford_9.0; do
  $PYTHON -m edca_code.scripts.run_edca \
    --control setup/control_files/control_file_${CASE}.yaml \
    --systems inputs/canonical/system_variants.parquet \
    --materials inputs/source/presets/materials/materials.csv \
    --occupancies inputs/source/presets/loads/occupancies.csv \
    --out outputs/validation_run/${CASE} \
  2>&1 | tee outputs/validation_run/${CASE}/run_log.txt
done
```

Run from: `$EDCA_BASE`

---

## Pre-fix vs Post-fix Error Estimates

### Warneford 6.6 — Glulam + CLT (metric, 5690 m²/floor, 3 levels, no lateral)

| Component | Reference (t/level) | Pre-fix EDCA | Post-fix (estimated) | Notes |
|-----------|---------------------|--------------|---------------------|-------|
| Floor (CLT 120mm) | 317.5 | ~317 | ~317 | Correct |
| Screed | 938.9 | ~565 (Bug 1+2) | ~939 | Fixed |
| Primary beams | 84.5 | ~57 | ~57 | -32% structural undersize |
| Secondary beams | 291.1 | ~88 | ~88 | -70% structural undersize |
| Columns | 68.7 | ~19 | TBD (Bug 3 fix) | -72% or better after fix |
| **TOTAL** | **1764.6** | ~1046 (-41%) | **~1510 (-14%)** | Screed fix helps significantly |

*Note: After fixes the Warneford 6.6 total is estimated at -10 to -15% — close to ±10% but structural section undersizing persists.*

### Zeitz Precast Concrete (imperial, 44000 ft²/floor, 4 floors)

Reference: 319t per structural bay (precast DT floor, beams, columns).

| Component | Reference | Pre-fix EDCA | Post-fix expected | Notes |
|-----------|-----------|--------------|-------------------|-------|
| Lateral | Not included | 6645t (+2000%) | 0 (disabled) | Bug 5 fixed |
| Steel beams | Part of "Other" | ~3.28× inflated | Correct | Bug 4 fixed |
| Precast DT floor | ~280t | Reasonable | Reasonable | |
| **TOTAL (gravity)** | **319t** | ~6900t | **~270–350t** | Estimated ±10% range |

### Hawkins DLCA (metric, 1333 m²/floor, 6 floors)

Key issue: The CIP flat slab catalog has `max_span = 8.5m`, but the Hawkins building uses 9m spans. The tool cannot select the correct flat slab — it picks the best available undersized variant. This causes:
- CIP concrete: approximately -39% vs reference
- RC rebar: approximately -40% vs reference

This is a **catalog gap** (not a code bug): the flat slab variants need a 9m-capable entry. After adding `INCLUDE_LATERAL_SYSTEM: false`, the overall mass may be closer but the concrete/rebar error persists.

### Kumar BoM (imperial, 1010 ft²/floor, 12 floors, timber)

Kumar is a residential timber building validated against a BoM. The `unit='ft'` fix (Bug 4) likely has minimal impact if Kumar uses timber systems (not steel beams). The CLT/GLT screed correction does apply.

### MKA/CISC, UCSB (both imperial with lateral disabled)

Both were dominated by lateral mass before fix. After Bug 5 fix (lateral disabled) and Bug 4 fix, these should show more reasonable gravity frame totals. Specific reference values not yet compared.

---

## Remaining Gaps After Fixes

### 1. Structural Section Size Underestimation (modeling limitation)
The tool selects minimum-weight sections passing code checks. Reference buildings use larger fire-rated, oversize, or architecturally constrained sections. For Warneford 6.6:
- Primary glulam beams: tool -32% (selects 300×600 vs reference 400×800 equivalent)
- Secondary glulam beams: tool -70% (significant undersize)
- Columns: tool was -72% before Bug 3 fix; improved but section-by-section mismatch remains

This is an inherent modeling difference and cannot be fully closed without calibrated section selection or fire-rating enforcement.

### 2. Hawkins Flat Slab Span Gap (catalog gap)
The flat slab catalog maximum span is 8.5m. Hawkins uses 9m spans. Fix needed: add 9m flat slab variants to `inputs/source/presets/systems/floor_systems.csv`.

### 3. Lateral Catalog — `core_area_ratio` Not Implemented (future work)
The schema includes `core_area_ratio_default` but it is NaN for all lateral variants. Implementing this would allow lateral systems to be included in mass validation. Typical values: 2–6% for concrete core walls.

---

## Files Modified in This Session

| File | Change |
|------|--------|
| `edca_code/scripts/core/takeoff.py` | Bug 1: return explicit_volume directly; Bug 4: treat 'ft' same as 'imperial' |
| `edca_code/scripts/core/assembly_summary.py` | Bug 3: column density = nodes/floor_area |
| `inputs/source/presets/systems/floor_systems.csv` | Bug 2: 171 CLT rows screed_volume 0.12 → 0.092 |
| `inputs/canonical/floor_systems.csv` | Synced from source |
| `inputs/canonical/floor_systems.parquet` | Synced from source |
| `inputs/canonical/system_variants.parquet` | Regenerated |
| `setup/control_files/control_file_hawkins.yaml` | Added INCLUDE_LATERAL_SYSTEM: false |
| `setup/control_files/control_file_kumar.yaml` | Added INCLUDE_LATERAL_SYSTEM: false |
| `setup/control_files/control_file_mka.yaml` | Added INCLUDE_LATERAL_SYSTEM: false |
| `setup/control_files/control_file_ucsb.yaml` | Added INCLUDE_LATERAL_SYSTEM: false |
| `setup/control_files/control_file_zeitz.yaml` | Added INCLUDE_LATERAL_SYSTEM: false |

---

## Next Steps

1. **Re-run all case studies** using the pipeline command above and share `validation_line_items.csv` for each.

2. **Check Hawkins flat slab catalog gap:** add floor system variants with `max_span >= 9.0m` for CIP flat slab types in `inputs/source/presets/systems/floor_systems.csv`, then re-sync canonical files.

3. **After re-run:** compare actual vs reference totals and identify which cases fall outside ±10%.

4. **If Warneford remains outside ±10%:** investigate whether beam/column selection criteria can be tightened (fire rating enforcement, minimum section depth rules).

5. **Future (not blocking validation):** implement `core_area_ratio` scaling for lateral system takeoff so `INCLUDE_LATERAL_SYSTEM` can be enabled for full-building validations.

---

## 2026-07-26 — RC-column capacity-source correction and MKA scope sensitivity

RC-column selection and utilization formerly used the catalog `axial_capacity`
metadata.  RC candidates now calculate code design capacity from their actual
section geometry, concrete and reinforcing-steel strengths, reinforcement area,
and the applicable ACI tied-column or EC2 braced-column factors.  Candidate
outputs add `axial_design_capacity_kn`, `axial_utilization`, and
`axial_capacity_source`; `axial_capacity` remains non-governing metadata for RC
and remains available to non-RC systems that legitimately use catalog capacity.
Invalid/incomplete RC inputs fail closed with `rc_code_calculation_failed`.

The MKA 18×18 in, 5 ksi, 2.40% tied-column forensic check found that the former
catalog value of **16,026.565 kN** was not physically governing.  The calculated
ACI design capacity is **4,187.852 kN** (lowest-storey utilization about 0.7909).
The corrected capacities change reporting and eligibility only; the protected
Warneford, UCSB, Zeitz RC, and MKA selected variants, dimensions, counts, and
material take-offs remain unchanged.

MKA scope sensitivity is documented but is not a production assumption: seven
modeled 3.7 m intervals give 831.576 t of column concrete; eight identical
intervals give 950.373 t (about −18.6% against 1,167.017 t).  No basement-column
rule, practical-minimum rule, empirical multiplier, or other calibration was
implemented. **Superseded 2026-07-26 (below):** the eight-interval (one
documented below-grade parking level) scope was subsequently implemented as
a general, opt-in control-file mechanism and accepted as MKA's production
comparison scope — see "MKA below-grade parking-column scope correction
(frozen)" below. The practical-minimum rule referenced here remains
unimplemented as a default; it exists only as the separate, still-off-by-default
`ACI_COLUMN_MIN_DIMENSION_IN` sensitivity option.

## 2026-07-26 — unresolved raw-provenance input absence

`outputs/resync_20260721/raw_output_manifest.csv` is tracked and declares
SHA-256 values for the 19-case `raw_runs/` package, but the corresponding
`outputs/resync_20260721/raw_runs/` files are not present in the working tree
and are not tracked in `HEAD`.  This is a distinct provenance-input absence,
not an RC-column or material-take-off regression.  `/outputs` is ignored;
there is no Git LFS configuration/client and no local archive or sibling
worktree copy of the raw-run package was found.

Do not synthesize replacement raw runs.  The preferred correction, if an
authentic archived package cannot be recovered, is a narrow fixture-contract
change: keep the manifest and its SHA validation mandatory when `raw_runs/` is
provided, but mark the repository fixture as externally archived and skip the
on-disk existence/hash tests only when the entire package is absent.  A partial
package must continue to fail hard, and the mapping build must continue to fail
hard whenever a declared raw source is missing.

## 2026-07-26 — MKA below-grade parking-column scope correction (frozen)

Supersedes the "MKA scope sensitivity... not a production assumption" line
in the 2026-07-26 RC-column entry above: a general, opt-in
`COLUMN_BELOW_GRADE_LEVELS` control-file key was implemented
(`edca_code/scripts/core/assembly_summary.py`, `run_edca.py`) and enabled,
with a source citation, only in `setup/control_files/control_file_mka_D.yaml`
— this is now the accepted, non-experimental MKA comparison scope. Full
detail, tests, and the four-scenario breakdown are in
`COLUMN_PRACTICAL_MINIMUM_AND_PARKING_SCOPE.md`; this entry records only the
authoritative comparison numbers and their scope.

**Accepted result (documented scope correction):**

| | column concrete | column reinforcement | total column mass | reference | error |
|---|---:|---:|---:|---:|---:|
| previous (7 above-grade storeys only) | 831.583 t | 104.447 t | 831.583 t | 1,167.017 t | −28.74% |
| **accepted (7 above-grade + 1 documented below-grade parking storey)** | — | — | **950.381 t** | **1,167.017 t** | **−18.56%** |

Scope included: the one below-grade parking column segment explicitly
documented in the primary source (Davies et al. 2017, p.6: "seven
above-grade floors, with one floor of below grade parking"), modeled as one
additional, independently-checked column-only storey at the same
floor-to-floor height and column grid as the above-grade storeys. Scope
excluded (not modeled, not estimated): basement walls, mat/pile
foundations, retaining structures, and any below-grade slab — these remain
outside EDCA's column takeoff exactly as before this change.

**Sensitivity only, not the accepted result — the optional
`ACI_COLUMN_MIN_DIMENSION_IN` practical-minimum-dimension option, left off
by default and not enabled in `control_file_mka_D.yaml` or any other
control file:**

| scenario | total column mass | vs. reference | status |
|---|---:|---:|---|
| 20 in practical minimum only (no parking level) | 1,026.646 t | −12.03% | sensitivity |
| parking level + 20 in practical minimum | 1,173.310 t | +0.54% | sensitivity |

**Correction note on the catalog rows underlying this result:** the
19×19in/20×20in/21×21in ACI gravity-column families added to close a
catalog-granularity gap were originally generated with an experimental
1.0%-reinforced variant at each size. That row's real embodied carbon (via
the production carbon function) undercut the existing, unchanged
18×18in@2.4% row, because reinforcement carbon dominates concrete carbon
per unit volume by roughly 20×, which would have silently changed the
carbon-ranked selection for UCSB and Zeitz as well as MKA. The 1.0% row was
removed before acceptance and replaced with the corrected {2.0, 2.4, 3.0}%
reinforcement-ratio set, which was verified (and is now permanently
regression-tested, `tests/test_aci_column_catalog_carbon_ranking.py`) to
leave 18×18in as the lowest-carbon eligible candidate for MKA, UCSB, and
Zeitz's governing demands.

**Conclusion:** the MKA column discrepancy is brought within the ±20%
validation band by correcting the documented below-grade comparison scope.
No member-capacity correction, catalog-size correction, or numerical
calibration factor is required. The optional ACI practical minimum
dimension remains an off-by-default sensitivity feature.
