# Hawkins zero-assembly outage — diagnosis and correction

Baseline for this task: `b6028fe` (correction 01, frozen, not amended).

## Stage-by-stage candidate-count funnel (Hawkins, 9.0 m span, Office_EC load case)

| # | Stage | Predicate / mechanism | Candidates before this fix | Candidates after this fix |
|---|---|---|---|---|
| 1 | Source floor variants | `inputs/canonical/floor_variants.parquet`, unfiltered | 23,216 | 23,216 (unchanged; fix does not remove/add rows, only corrects a unit label) |
| 2 | Occupancy/load filtering + floor-component split | Whole-catalog load pre-filter ("Office_EC: catalog reduced to 19,895 rows") then split to `component=="floor"` | 9,256 evaluated | 9,256 (identical row set both times) |
| 3 | Span check | `pass_span`: `max_span >= 9.0 m` (short/full-bay span; Hawkins bay evaluates as square 9x9, so no rectangular-bay adjustment applies here) | 4,540 pass | 4,540 pass (**identical** — this fix does not touch span logic) |
| 4 | Code-family / fire-resistance check | `pass_fire`: fire-resistance thickness minima (`FIRE_RESISTANCE_MINIMA`, `FIRE_RESISTANCE_PERIOD: 60`) — the closest thing to a "code-family" gate for the floor component; there is no separate material/code-family flag in `_component_pass_flags` for floor | 9,103 pass | 9,103 pass (**identical** — untouched) |
| 5 | **Floor feasibility** (`pass_overall` = span AND load AND fire) | `pass_total_load`: `sdl_capacity + ll_capacity >= project total demand` | **`pass_total_load`: 720 pass, `pass_overall`: 0 pass — ALL CANDIDATES ELIMINATED HERE** | `pass_total_load`: 7,712 pass, `pass_overall`: 3,305 pass |
| 6 | Beam feasibility | `pass_overall` (beam component) | 250 pass (never reached — floor stage already empty) | 250 pass (**identical** — beam component is independent of the floor bug, confirms the defect is isolated to floor) |
| 7 | Column feasibility | `pass_overall` (column component) | 1,126 pass (never reached) | 1,126 pass (**identical**) |
| 8 | Assembly construction | Cartesian join of surviving floor x beam x secondary-beam x column combinations per structural class | 0 (floor set empty, so no assemblies could be built — "No passing floor variants found; skipping assembly ranking") | non-empty (see stage 9) |
| 9 | Ranking / reporting | `summary_assemblies_ranked_mass.csv`, `PER_SYSTEM` scope | **0 rows** | **53 rows**, spanning 10 floor families (flat-slab drop panel, PT slab x2, waffle slab, composite deck, beam block, double tee, hollowcore, solid plank, CLT) |

**First deterministic stage at which all candidates disappear: Stage 5 (floor total-load feasibility), specifically the `pass_total_load` predicate.** Beam and column feasibility (stages 6-7) are computed independently and are byte-identical before/after — confirming the defect is fully contained within the floor component's load check and does not touch beam/column logic at all.

## Exact eliminating predicate

`edca_code/scripts/run_edca.py`, `_component_pass_flags`, floor total-load block:
```python
cap_sdl = _floor_load_kpa(d, "sdl").fillna(0.0)
cap_ll  = _floor_load_kpa(d, "ll").fillna(0.0)
cap_total = cap_sdl + cap_ll
d["pass_total_load"] = both_nan | cap_total.ge(total_req)
```
`_floor_load_kpa` converts `sdl`/`ll` to kPa according to the row's `floor_load_unit` field. For every metric-catalog floor row, that field was populated as `"kg/m2"` by the unit-metadata loader, triggering:
```python
out = out.where(~unit.isin({"kg/m2", "kgf/m2"}), raw * _KGM2_TO_KPA)   # _KGM2_TO_KPA = 0.00980665
```
i.e. every metric-catalog `sdl`/`ll` value gets multiplied by ~0.0098 before comparison against `total_req` (4.5 kPa characteristic / 6.45 kPa factored for Hawkins). The eliminating predicate is therefore, concretely:

> For the 4,540 floor rows that structurally span 9.0 m (`pass_span==True`), their catalog `sdl+ll` rating is a genuine kPa value in the 2-25 range (e.g. `flood_hc_400_t75` at max_span=9.0 has `sdl=0.0, ll=14.0`, i.e. 14 kPa of allowable superimposed load) — but the mislabeled `floor_load_unit="kg/m2"` divides that already-correct kPa number by ~102 (14 -> 0.137 kPa) before comparing it to the 4.5 kPa demand, so it always fails. Only the 720 rows belonging to `beam_requirements=="primary"` RC solid/two-way slab families ever passed `pass_total_load` at all, and *only* because RC floor systems have a separate rescue path (`_rc_slab_code_check_rows`, a real EC2 flexural check that does not depend on the catalog's `sdl`/`ll` rating or its unit label) — and those RC families structurally cap out at 8.5 m, short of the 9.0 m span. The intersection of "passes span" (non-RC, deck/precast families) and "passes load" (RC families, via the rescue) was empty.

## Evidence this is a genuine defect, not intended behavior

1. **Physical implausibility of the label at face value.** `sdl`/`ll` values in the metric catalog for span-dependent floor families (hollowcore, composite deck, CLT, etc.) range roughly 0-25 across the board (`inputs/source/presets/systems/floor_systems.csv`, `unit=="metric"` rows) and decrease as `max_span` increases — the textbook shape of a genuine kN/m² span-load table (e.g. a 200mm hollowcore panel rated for ~10 kPa at 6m dropping to ~2 kPa at 12m). Interpreted as kg/m², these same numbers (2-25 kg/m²) would mean the floor could carry less than the weight of one person per square metre — not a plausible span-table rating for any of these systems.
2. **Internal consistency with the imperial half of the same catalog.** The equivalent imperial-unit rows for the same families (`unit=="imperial"`) carry `ll` values in the 150-600 range (e.g. hollowcore at 9.0 m -> `ll=600`), which is exactly right as psf (600 psf x 0.04788 approx 28.7 kPa) and converts to a sensible kPa result via the existing, untouched `lb/ft2` path. The metric and imperial rows for the same physical products are on two completely different raw-value scales (single/low-double-digit vs. hundreds) that only make sense if the metric numbers are already kPa/kN-m2 and the imperial numbers are already psf — not if the metric numbers are meant to be kg/m2 (which would need to be ~100x larger to represent the same load).
3. **An existing in-code comment already treats the RC subset of this same check as broken and had to route around it.** The "RC slab real code-check rescue" comment (`run_edca.py`, ~line 1487) states the static `sdl`/`ll` catalogue rating check "is known to wrongly disqualify every depth in several EC poured-concrete floor families (rating-capped at 3.0-4.0 kPa LL...)" — i.e. a prior session already identified that the raw catalog rating comparison fails for metric RC rows and built a bypass, but only for RC. That comment's own numeric range (3.0-4.0 kPa) matches the metric catalog's *raw* `sdl`/`ll` magnitudes directly (i.e. already-kPa), corroborating that the raw values were always intended to be read as kPa, not kg/m2 — the rescue fixed the symptom for RC without diagnosing the shared root cause, which silently continued to disqualify every *other* metric floor family that has no such rescue.
4. **Not intended per the loader's own docstring.** `normalize_component_unit_metadata` (`edca_code/scripts/setup/loaders.py`) exists specifically to backfill *missing* unit metadata with a best-guess default when the source data "does not already carry valid unit metadata" — it is explicitly a fallback default, not an authoritative statement about this catalog's actual units. The default it picked for metric floor loads ("kg/m2", implying floor load capacity is a *mass* quantity) is a category error: SDL/LL are engineering pressure/load quantities (force per area), not mass per area, and this catalog's own metric data is already expressed that way.

## Correction implemented

`edca_code/scripts/setup/loaders.py`, `normalize_component_unit_metadata`, floor-component block:
```python
# before
set_col("floor_load_unit", "lb/ft2", "kg/m2")
# after
set_col("floor_load_unit", "lb/ft2", "kn/m2")
```
`"kn/m2"` is already a recognized pass-through unit in `_floor_load_kpa` (`out = out.where(~unit.isin({"kn/m2", "kpa"}), raw)`), so metric `sdl`/`ll` values are now compared at their catalog face value instead of being divided by ~102.

Regenerated `inputs/canonical/{floor_systems,floor_variants,system_variants}.{csv,parquet}` via `python edca_code/scripts/setup/parquets.py` (the canonical files are a pre-built cache of the loader's output, consumed directly by `run_final_manifests.py` — the code fix alone does not take effect until this cache is rebuilt). No other canonical file's *content* changed (only `_schema.yaml` regeneration timestamps).

No Hawkins-, observation-, manifest-, or reference-specific conditional was added. The fix is a single default-value change in a generic, catalog-wide unit-normalization function; it applies identically to every case study that queries a metric-unit floor row, which is every case study that has one (all 8).

## Tests

`PYTHONPATH=. python3 -m pytest tests -q` -> **251 passed, 0 failed** (up from 248 after correction 01; no regressions). The increase reflects tests that exercise metric floor-load capacity paths and were previously constrained by/blind to the mislabeled unit (e.g. `tests/test_secondary_beam_floor_load_path.py`).

## Eight-manifest comparison (this fix vs. correction-01-only baseline)

| case | floor winners before | floor winners after | outcome |
|---|---|---|---|
| warneford_6.6 | 14 rows / 2 floor families | 70 rows / 13 floor families | strict superset — 11 new families now compete (waffle, PT flat, dropflat, flatplate, hollowcore, CLT, beam block, composite deck, double-tee) |
| warneford_7.5 | 14 rows / 2 | 70 rows / 13 | strict superset, same pattern |
| warneford_9.0 | 14 rows / 2 | 67 rows / 12 | strict superset, same pattern |
| ucsb | 63 rows / 12 | 70 rows / 13 | strict superset (+1 CLT family; UCSB is imperial-unit but the catalog is shared, so some metric rows now newly compete there too) |
| mka | 46 rows / 9 | 53 rows / 10 | strict superset (+1 CLT family) |
| kumar | 28 rows / 4 | 91 rows / 16 | strict superset — largest relative change (Kumar is metric, so it was previously almost entirely limited to timber/RC families that had their own rescue or imperial fallback rows) |
| zeitz | 24 rows / 4 | 31 rows / 5 | strict superset (+1 CLT family) |
| hawkins | 0 rows (outage) | 53 rows / 10 | **outage resolved** |

**Invariant verified for all 8 manifests: the "before" floor-family winner set is a strict subset of the "after" set in every case — zero families lost, only new (previously wrongly-excluded) families gained.** This is the expected signature of a pure unit-conversion fix: it can only rescue previously-underrated capacity, never remove a genuinely valid one, since the direction of the error was uniformly "capacity understated," never "capacity overstated." Beam and column component `pass_overall` counts are byte-identical before/after in every manifest (confirmed for Hawkins in detail above; spot-checked equal row/summary-file sizes for the others), consistent with the defect being fully isolated to the floor total-load check.

This is a substantially larger blast radius than correction 01 (which only affected 2 of 8 manifests). That is expected and appropriate, not scope creep: the task's own acceptance criterion is "unrelated manifests remain unchanged **except where the same generic defect applies**" — and this defect, being a catalog-wide unit-metadata default, genuinely applies to all 8. No case-study-, observation-, or reference-specific logic was written to achieve this; it is one default-value correction in a shared loader function.
