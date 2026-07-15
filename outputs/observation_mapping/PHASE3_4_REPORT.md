# Phase 3 (classification) and Phase 4 (evaluation) — full 98-observation results

Evaluated candidate: **`f82d250122ae0c2571c91a0da1ea4d7f0650cd4a`** (branch `candidate/production-corrections-combined-20260715`, frozen, not modified by this task).
Mapping script: `scripts/observation_mapping/build_observation_mapping.py`. Design-option rules: `scripts/observation_mapping/design_option_rules.csv`. Full row-level output: `outputs/observation_mapping/resolved_mapping.csv` (candidate) and `outputs/observation_mapping/resolved_mapping_baseline_87ba17d.csv` (base commit `87ba17d`, same methodology, for the before/after comparison).

## Phase 3 — Classification of all 98 rows

| classification | count | meaning |
|---|---|---|
| uniquely mapped | 79 | exactly one candidate row survives the `structural_class` filter for that `(case_study, design_option)`, with a single deterministic mass value |
| uniquely mapped, but quality-flagged | 3 | mapping resolved uniquely and deterministically, but the production output value itself fails a generic physical-plausibility check (see below) — excluded from headline metrics, included in the row table for full visibility |
| deterministically tied but physically equivalent | 0 | (no row needed this category — see note below) |
| ambiguous | 6 | multiple physically distinct candidates and/or multiple conflicting reference values, with no available source discriminator to choose between them |
| unavailable in candidate outputs | 4 | the referenced design intent cannot be evaluated against any manifest currently in this candidate's output (geometry mismatch) |
| excluded/noncomparable | 6 | already dispositioned `excluded_noncomparable` by the pre-existing, authoritative status matrix (not re-litigated) |
| **total** | **98** | |

*Note on "deterministically tied":* several observations (e.g. W01) have 2–3 candidate rows surviving an earlier, coarser filter (one per competing column material), but the `structural_class` string already encodes column material as part of the pattern each design option resolves to, so the *final* filter always lands on exactly 1 row — never >1 rows sharing one mass value. The category exists in the classification scheme but is empirically unused for this candidate.

### By case study

| case_study | uniquely mapped | flagged | ambiguous | unavailable | excluded | total |
|---|---|---|---|---|---|---|
| Warneford | 73 | 3 | 0 | 0 | 0 | 76 |
| Hawkins | 2 | 0 | 0 | 0 | 2 | 4 |
| MKA | 4 | 0 | 2 | 0 | 1 | 7 |
| UCSB | 0 | 0 | 3 | 0 | 1 | 4 |
| Kumar | 0 | 0 | 1 | 0 | 2 | 3 |
| Zeitz | 0 | 0 | 0 | 4 | 0 | 4 |
| **total** | **79** | **3** | **6** | **4** | **6** | **98** |

**All 34 calibration-set rows (26 `calibration_included` + 8 `included_after_boundary_transformation`) resolved uniquely mapped, 0 flagged, 0 ambiguous, 0 unavailable.** Every ambiguous/unavailable/flagged row is `validation_only`.

## Design-option translation table (Phase 1 artifact, summarized)

Full rationale/alternatives-excluded/source-discriminator columns are in `scripts/observation_mapping/design_option_rules.csv`.

| case_study | design_option | resolution | structural_class_pattern |
|---|---|---|---|
| Warneford | RC Flat Slab | unique | CIP Flat Slab Floor, RC Columns |
| Warneford | 2Way RC Slab | unique | CIP 2-Way Slab Floor, RC Primary Beams, RC Columns |
| Warneford | PT Flat slab | unique | CIP PT Flat Slab Floor, RC Columns |
| Warneford | Steel with Hollow slabs | unique | Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns |
| Warneford | Steel with CLT Slabs | unique | Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns |
| Warneford | Glulam with CLT Slabs | unique | Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns |
| Hawkins | Hawkins Timber option | unique | Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns |
| MKA | Design A (NLT/Glulam+concrete topping) | **ambiguous** | — no catalog NLT family; 2 non-equivalent CLT analogs, no discriminator |
| MKA | Design C (Post-Tensioned Slab) | unique | CIP PT Flat Slab Floor, RC Columns |
| MKA | Design D (Mild Reinforced Slab) | unique | CIP Flat Slab Floor, RC Columns |
| UCSB | UCSB reference workbook | **ambiguous** | CIP PT Flat Slab Floor, RC Columns (system ID unambiguous; but U01/U03 give 2 conflicting reference masses for 1 modeled quantity) |
| Kumar | Kumar/Mendeley RC-IVB-IBC24 | **ambiguous** | — 'RC' names material only; 6+ competing RC floor-type families, no subtype discriminator |
| Zeitz | all 4 garage types | **unavailable** | — single generic manifest geometry (28m span/4 floors/44,000m2) matches none of the 4 references' actual published geometry (17.1-18.5m span, 3-4 floors, 12,300-29,100m2) |

## Exact blockers for unresolved rows

1. **MKA Design A (MK01, MK02 — 2 rows):** catalog has no NLT (nail-laminated timber) floor family. The two nearest CLT analogs are not interchangeable (different secondary-beam requirement, different beam-mass output) and "Glulam + NLT + concrete topping" describes a composite system neither catalog entry fully represents. *Would unblock with:* an authoritative statement of which catalog floor system (if any) the original modeler intended as the NLT analog, or a model floor family that actually represents NLT+topping.
2. **UCSB (U01, U02, U03 — 3 rows):** the structural system itself is unambiguous (confirmed via `UCSB_Comparison_populated_FIXED.xlsx`: "CIP PT Flat Slab Floor, RC Columns"), but the reference table carries two different masses (311.37t vs. 209.62t) for what can only be one modeled quantity. *Would unblock with:* a field distinguishing what U01 vs. U03 physically represent (e.g. building zone or floor level) in the reference source.
3. **Kumar (KU02 — 1 row):** "RC" names material only; no floor-type qualifier anywhere in the label or the source BoM tab, and 6+ RC floor families compete in the manifest. *Would unblock with:* a structural system name/description in the Kumar source material (the BoM tab lists concrete grade and volume, not a system name).
4. **Zeitz (Z01-Z04 — 4 rows):** the single `zeitz` manifest's geometry (28.0m span, 4 floors, 44,000 m2/floor) matches none of the 4 references' individually-published geometries. *Would unblock with:* 4 separate manifest runs, each at its own reference's actual span/floor-count/area (a `control_file_zeitz_PT.yaml` already exists for one of the four but is unused by the observation matrix's `manifest_run` column) — this is a **manifest-generation gap**, not a mapping-logic gap, and is out of scope for this task (no production/manifest changes were made).
5. **Warneford 2-Way RC Slab floor_rebar (W06, W34, W54 — 3 rows, quality-flagged not unresolved):** the mapping itself is unambiguous, but `floor_rebar_mass_kg` for the `two_way_slab` family is ~134,456 t against a sibling `floor_concrete_mass_kg` of ~11,266 t (an 11.9x reinforcement-to-concrete ratio; the identical value recurs unchanged across all three spans, which is itself another red flag). This is a **separate, apparently pre-existing production defect** in the two-way-slab rebar calculation, discovered incidentally while building this mapping. Per this task's restriction against production-code changes, it was not investigated further or fixed — flagged here as a candidate for a future, separately-scoped correction, and excluded from the metrics below with full visibility rather than silently dropped.

## Phase 4 — Candidate validation metrics (resolved, non-flagged rows only; n=79)

Signed error = `(model_mass_t - ref_mass_t) / ref_mass_t x 100`. In-band = `-20% <= signed error <= +10%`. `ref_mass_t` never altered; denominators below are exactly the uniquely-mapped, non-flagged row counts — no unresolved row is silently folded into an "in-band" or "out-of-band" count.

| population | n | in-band | in-band % | MAE (%) | median abs error (%) | bias (mean signed, %) |
|---|---|---|---|---|---|---|
| **Overall** | 79 | 35 | 44.3% | 23.3 | 19.8 | -5.8 |
| **Calibration-set** (calibration_included + included_after_boundary_transformation) | 34 | 15 | 44.1% | 30.1 | 19.9 | -18.0 |
| **Validation-only** | 45 | 20 | 44.4% | 18.2 | 19.8 | +3.4 |

Per this task's restrictions, the numbers above are reported as computed and are **not** the basis for any further model change — no claims are made here about what they "mean" for release readiness beyond what Codex's independent evaluation (of the underlying production corrections, on the separate frozen combined-candidate branch) already covers.

## Before/after movement relative to base commit `87ba17d`

Running the identical mapping methodology (same script, same design-option rules, same boundary transformations) against the true `87ba17d` baseline manifests (`outputs/candidate_baseline_20260715/`, generated earlier in this session) instead of the frozen candidate:

| population | n resolvable at baseline | n resolvable at candidate | newly resolvable only at candidate |
|---|---|---|---|
| Overall (non-flagged) | 14 | 79 | 65 |
| Calibration-set | 4 | 34 | 30 |
| Validation-only | 10 | 45 | 35 |

**Of the 14 rows resolvable at *both* baseline and candidate, the signed error is identical to the decimal place for all 14** (all are `2Way RC Slab` Warneford rows — a `beam_requirements=primary` family that was never affected by either frozen correction because it always used the pre-existing RC code-check rescue path, independent of both bugs — or MKA rows, which are an imperial-unit case study unaffected by the metric-only floor-load-unit correction). This is the expected, correct signature of two precisely-scoped corrections: **zero unintended movement on rows the corrections were never meant to touch**, and a large expansion in what can be evaluated at all (65 additional rows, including the entirety of the two total-outage manifests `warneford_9.0` and `hawkins`, which contributed 0 resolvable rows at baseline).

Baseline overall metrics (14 rows, for reference only — too small and structurally unrepresentative a sample to compare meaningfully against the 79-row candidate figure): MAE 24.3%, median 14.0%, bias +14.7%, in-band 50.0% (7/14).

## Compliance with restrictions

- No obs_id ever appears inside a filter condition; all filters key off `(case_study, design_option)` or `(component, edca_field)`.
- `ref_mass_t` is never read before a candidate is selected — confirmed by code structure: `resolve_output_column()` and `find_rule()` never receive `ref_mass_t` as an argument.
- No parameter was fit; every constant (structural_class strings, NUM_FLOORS, the 8 reused boundary transformations) is copied from an existing, cited file.
- No reference value, acceptance band, or `final_status` was altered — `excluded_noncomparable` rows keep that exact status verbatim.
- No production code (`edca_code/`) was touched by this task.
