# Calibration readiness decision — 2026-07-28 (independent adversarial gate review)

## DECISION: **NOT READY**

No factor family clears the bar. Nothing was fitted. Every `central_value` in
`RECOMMENDED_ADJUSTMENT_FACTORS.yaml` remains null and `activated: false`.

---

## Exact blockers

### Blocker 1 (release-blocking, new) — the exclusion overlay does not reach any real population

`scripts/observation_mapping/validation_exclusions.py` is a correct gate in isolation
(`metric_eligible()` and `calibration_observations()` do what the closure claims). But:

1. **The mapping matches nothing today.** `build_integrated_validation_metrics.py` globs
   `**/*component_reconciliation.csv`. Exactly two such files exist in the repo:
   `outputs/mka_C_revised_20260724/mka_design_c_component_reconciliation.csv`
   (`case_id = MKA_Design_C` only) and `outputs/validation_closure/validation_component_reconciliation.csv`
   (no `case_id`, no `component` column at all). **No Warneford reconciliation file exists.**
   All nine rules therefore match zero rows and hit `if not mask.any(): continue` — a silent
   no-op. The exclusion has never actually excluded anything.
2. **Bypassing it is silent, not loud.** The mapping is an *optional* third CLI argument; the
   two-argument form documented in the module's own docstring computes MAE, signed bias, median
   error, ±10%/±20% and pass/fail counts with **no exclusions applied** and exits 0.
3. **Two live factor-fitting populations still contain the excluded rows.**
   - `outputs/calibration_v1/final_observation_status_matrix.csv` marks W19, W22, W47, W50, W67,
     W70 — six of the nine Category E observations — as `final_status = calibration_included`.
     `scripts/build_calibration_v1.py` fits `secondary_beam_steel_quantity_allowance` (expected
     3.40) from exactly that set and never reads the exclusion mapping.
   - `outputs/mass_validation_salvage_v2/mass_calibration_registry.csv` carries a **fitted,
     published** `perimeter_framing_allowance = 3.4` on `secondary_beam / steel`, with
     `calibration_rows = 6`, `held_out_rows = 0` — the excluded population, with zero holdout.
   - `calibration_specs/secondary_beam_quantity_calibration_spec.json` records a fitted
     `3.02` whose stated `fitting_population` is verbatim "6 Warneford steel secondary-beam
     cases (Hollowcore ×3, CLT+steel ×3)".
4. **Pre-exclusion metric snapshots remain authoritative-looking.**
   `outputs/mass_validation_salvage_v2/mass_validation_summary.csv` publishes
   Warneford 59/76 = 77.6% in band, MAE 9.44%, and
   `mass_validation_row_results.csv` shows five of the six excluded rows as
   `acceptance_status = PASS` after the 3.4 multiplier. These are precisely the pass/fail
   credits Category E is meant to remove.
5. **Filename collision.** With a mapping, `build_integrated_validation_metrics.py` writes
   `<run_root>/integrated_observation_results.csv` — the same path
   `build_integrated_observation_results.py` writes *without* exclusions. Last writer wins.

Per the task's own rule ("exclusion filtering inconsistent across metric paths" blocks a family),
this blocker alone blocks **every** family, not just secondary beams.

### Blocker 2 — no frozen analytical baseline
`diagnostics/pre_adjustment_baseline_20260728/` still contains no `VALIDATION_SCOPE_MAPPING.csv`
or `VALIDATION_SCOPE_SCHEMA.md`. There is no defensible "before" to fit against. Unchanged from
round 2.

### Blocker 3 — no cross-validation or weighting machinery exists
No leave-one-case-out, no cluster-aware holdout, no equal-case-study weighting and no
quantity-weighted metric implementation exists anywhere in the repo. The only fitted secondary
parameters report `held_out_rows = 0`. A "cluster-aware leave-one-case-out" estimate cannot be
produced because the code to produce it does not exist.

### Blocker 4 — open/unfixed workbook cells on the affected families
From `WORKBOOK_FORMULA_AUDIT.csv` `status`:
- `6.6x6.6 / 6.6x7.5 / 6.6x9.0 !T35` and `!T36` (EDCA-side primary and secondary steel beam) =
  `dormant_future_risk`, **not** `confirmed_fixed_authoritative` → blocks
  `secondary_beam_scope_factor` and `primary_beam_*` independently of the exclusion.
- `6.6x6.6!AN40` = `confirmed_open_authoritative` (screed-scope-asymmetry) → blocks
  `screed_extent_assumption`.
- `6.6x9.0!AC48` = `confirmed_open_authoritative` (broken `#REF!`) → taints the Steel+CLT 9.0
  option total display.

### Blocker 5 — unresolved scope mappings
All six of PM-01…PM-06 in `REFERENCE_BOUNDARY_MATRIX.csv` remain `PROVISIONAL_NOT_APPROVED`.
PM-06 (punching-shear / integrity reinforcement) is the decisive one for the reinforcement
families: if the reference slab-rebar totals include punching-shear and integrity steel and EDCA
does not, every RC slab-rebar residual is biased negative by **one shared mechanism across all
cases** — exactly the shared bias that would be misread as a fittable factor.

### Blocker 6 — insufficient independent case studies for every candidate
From `EFFECTIVE_EVIDENCE_BY_FACTOR_FAMILY.csv`. After clustering, every candidate is either
single-case-study or overwhelmingly dominated by Warneford:

| family | effective A units | effective B units | independent case studies |
|---|---|---|---|
| secondary_beam_scope_factor (steel) | 0 | 0 (all 9 regraded D) | 0 |
| secondary_beam_scope_factor_timber | 0 | 2 | 1 (Warneford) |
| column_practical_minimum | 24 | 3 | 3 (Warneford, MKA, UCSB) |
| glulam_column_allowance | 0 | 1 | 1 (MKA) |
| screed_extent_assumption | 0 | 0 | 0 |
| rc_slab_reinforcement | 12 | 0 | 2, but 11:1 Warneford-dominated |
| rc_column_reinforcement | 13 | 0 | 2, but 12:1 Warneford-dominated |
| rc_beam_reinforcement | 3 | 0 | 1 |
| pt_tendon_allowance | 3 | 0 | 1 |

The "12 effective units from 2 case studies" figures are a single building plus one corroborating
row. They are not two independent draws.

---

## Families explicitly blocked, by name

`secondary_beam_scope_factor` (→ reclassified `excluded_non_comparable`),
`secondary_beam_scope_factor_timber`, `column_practical_minimum`, `glulam_column_allowance`,
`screed_extent_assumption`, `primary_beam_span_catalog_repair` (never-fit, mechanical repair),
`hawkins_not_modelled_coverage` (zero fitting population by construction),
`zeitz_bay_normalization`, and the reinforcement families implied by the closure —
`rc_slab_reinforcement`, `rc_column_reinforcement`, `rc_beam_reinforcement`,
`pt_tendon_allowance`.

## Narrow corrective actions, in order

1. Make bypass loud: `apply_exclusions()` must raise on any rule matching zero rows; the mapping
   argument to `build_integrated_validation_metrics.py` must be mandatory; `metric_eligible()`
   must refuse a frame with no overlay-applied marker.
2. Produce the Warneford `*_component_reconciliation.csv` files so the nine rules actually bind,
   and add a test asserting 9/9 rule matches against the real dataset.
3. Reclassify W19/W22/W47/W50/W67/W70 to `excluded_noncomparable` in
   `outputs/calibration_v1/final_observation_status_matrix.csv`; withdraw
   `perimeter_framing_allowance = 3.4`, `timber_connection_secondary_framing_allowance = 1.4`
   and `calibration_specs/secondary_beam_quantity_calibration_spec.json` (3.02); stamp
   `mass_validation_summary.csv` as superseded.
4. Resolve PM-06 from `edca_code` (does the slab reinforcement routine emit punching-shear or
   integrity steel?). This is answerable from the code alone and is the single highest-value
   unblock for the reinforcement family.
5. Only then produce the frozen baseline and implement cluster-aware leave-one-case-out.

## First family to test once unblocked

**`rc_slab_reinforcement`** — 12 effective independent Grade A units, the largest Grade A
population of any family, the task's stated reinforcement priority, and its single blocker
(PM-06) is answerable from `edca_code` without new source data. Second: `column_practical_minimum`
(24 effective A units, 3 case studies) — but note the package's own `current_outputs/` disagrees
with the SHA-verified `AUTHORITATIVE_BASELINE` on **column** family/variant and column masses
across all three Warneford spans (beam quantities are byte-identical), so the column population
is not yet stable.

## Task 8

Not reached. `CANDIDATE_FACTOR_TESTS.csv` and `FACTOR_EFFECTS_BY_CASE.csv` left untouched as null
placeholders. No value was fitted, calculated or inferred in this session.
