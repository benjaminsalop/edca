# Final gate review — Codex secondary-framing closure and calibration readiness
**2026-07-28 · independent adversarial review · branch `codex/ucsb-short-span-pt`**

Package reviewed: `diagnostics/secondary_framing_closure_20260728/`
(**untracked in git** — `git status` reports it, and every sibling `diagnostics/` package, as `??`.
Nothing in the closure is committed.)

Production code was **not** edited. Only files in
`diagnostics/independent_calibration_review_20260728/` were written.

---

## Headline

| Question | Answer |
|---|---|
| Are the 9 exclusions correct as a set? | **Yes** — they match my prior register exactly, row for row |
| Is the stated reason correct? | **No** — the workbook contradicts "combined package" |
| Was any eligible observation wrongly excluded? | **No** |
| Are any comparable rows wrongly *left in*? | **Yes** — 2 Glulam+CLT secondary rows with identical provenance |
| Does exclusion filtering reach every metric/fitting path? | **No** — it reaches none of them today |
| Calibration readiness | **NOT READY** |

---

## Task 1 — Verification of the nine Category E exclusions

All nine rows in `VALIDATION_EXCLUSION_MAPPING.csv` were checked against
`COMPARABILITY_REGISTER.csv`, the authoritative Warneford workbook cells, and the downstream
populations. Full per-row detail is in `CODEX_SECONDARY_CLOSURE_REVIEW.csv`.

**Identity and arithmetic: clean.** All nine reconcile exactly:
- Reference: `reference_quantity_kg_3_floors / 3000` equals my register's per-level tonnage to
  <1e-3 t for all nine (280, 336, 460 / 354.954, 338.069, 673.898 / 455.829, 393.130, 947.310 t).
- EDCA: `edca_quantity_kg_3_floors / 3000` equals my register's unadjusted EDCA quantity for all
  nine.
- `AUTHORITATIVE_BASELINE.csv` `original_signed_error_pct` reproduces my register's
  `signed_error_pct` (e.g. −67.805, −73.171, −70.605 for the 6.6 m span).
- Cells cited (`6.6x6.6!C36/C45/C51` etc.) are the exact cells in my register's `ref_cell` column.

**Match to my prior cluster analysis: exact, no discrepancy.** My register holds exactly **11**
Warneford secondary-framing rows: 9 labelled `Secondary steel beam` (steel) and 2 labelled
`Secondary beam` (Glulam+CLT, 6.6 and 9.0 — the 7.5 sheet has no Glulam option). Codex excluded
precisely the 9 steel rows. **No row is additional; no row is missing** relative to what my
register would predict for the steel family.

The duplicate-prediction structure is confirmed and is *tighter* than the exclusion needed:
EDCA's secondary-steel prediction is **byte-identical between the Composite and Hollowcore options
within each span** (90.1451 t/level at 6.6, 79.3277 at 7.5, 141.7417 at 9.0), and the CLT
prediction is exactly 1.5× (6.6), 2.0× (7.5) and 5/3× (9.0) the composite value — i.e. a pure
line-count multiple of the same unit prediction. The nine rows carry at most **three** distinct
EDCA predictions, from **one** building, against **one** reference document.

**Source evidence for "unresolved combined framing package": NOT SUPPORTED.**
`SECONDARY_FRAMING_ROOT_CAUSE.md` argues the literals "have no reconstructable quantity precedents
or ownership definition". That much is true and I verified it: `C36`, `C45`, `C51` on all three
sheets are hard-coded numbers with no formula and no cited takeoff. But the mapping's
`exclusion_reason` claims something stronger and different — that the literal *combines* multiple
framing scopes. Two pieces of evidence contradict it:

1. **The workbook itemises the scopes separately.** In the same option block the reference lists
   `Metal Deck (ComFlor 60)` (C32), `Slab` (C33), `Slab rebar` (C34), `Primary steel beam` (C35),
   `Secondary steel beam` (C36) and `Columns` (C37) as distinct lines. The source author clearly
   distinguished primary from secondary from deck from columns.
2. **Codex's own decomposition disproves the combination.**
   `LENGTH_SECTION_PACKAGE_DECOMPOSITION.csv` adds EDCA primary beams and composite deck to the
   EDCA secondary figure and still leaves `missing_package_or_unresolved_scope_kg` of 201,371 to
   1,668,690 kg. If the reference literal were the primary+secondary(+deck) package, that residual
   would close. It does not.

The **correct** ground for exclusion is: *undisclosed takeoff basis — no formula precedents, no
area basis, no member schedule, no member-ownership definition, therefore the comparison boundary
is unverifiable in either direction.* On that ground the exclusion is sound and I uphold it. The
label and reason text should be restated (see `CODEX_IMPLEMENTATION_REQUEST.md` R3-04).

**Visibility in outputs and metric exclusion: not demonstrated.** `current_outputs/` contains raw
EDCA run artefacts only (`summary_assemblies_ranked*`, takeoffs, `validation_line_items.csv`) for
`warneford_6.6/7.5/9.0`. There is **no observation-level or metric CSV anywhere in the package**,
and no `integrated_validation_metrics.csv` exists anywhere in the repo. Exclusion from MAE, signed
bias, median error, ±10%, ±20%, pass/fail and factor-fitting is therefore established **by code
reading only** — the gate in `metric_eligible()` is correct, but it has never been executed
against real data. Cross-validation exclusion cannot be established at all: no leave-one-case-out
code exists.

---

## Task 2 — Exclusion propagation audit

`EXCLUSION_PROPAGATION_AUDIT.csv` — 25 paths. Only **four** files in the entire repo mention the
exclusion mechanism. The single authoritative mechanism the task requires does not exist; bypasses
are silent, not loud.

**The decisive finding: the mapping matches nothing.** `build_integrated_validation_metrics.py`
globs `**/*component_reconciliation.csv`. Exactly two such files exist —
`outputs/mka_C_revised_20260724/mka_design_c_component_reconciliation.csv` (`case_id =
MKA_Design_C` only) and `outputs/validation_closure/validation_component_reconciliation.csv`
(which has neither a `case_id` nor a `component` column). **No Warneford reconciliation file
exists.** All nine rules therefore match zero rows and hit `if not mask.any(): continue`. The
overlay is a no-op on every dataset in the repo.

**Silent bypasses (each produces a number rather than an error):**
- The exclusion mapping is an *optional* third CLI argument; the 2-argument form documented in the
  script's own docstring computes every headline metric with no exclusions and exits 0.
- `metric_eligible()` defaults missing eligibility columns to `True` — an un-overlaid frame is
  fully eligible.
- Filename collision: the exclusion-aware and non-exclusion-aware builders both write
  `<run_root>/integrated_observation_results.csv`.

**Confirmed active bypasses with live numbers:**
- `outputs/calibration_v1/final_observation_status_matrix.csv` marks **W19, W22, W47, W50, W67,
  W70** — six of the nine — as `final_status = calibration_included`.
  `scripts/build_calibration_v1.py` fits `secondary_beam_steel_quantity_allowance` (expected 3.40)
  from that set and never consults the exclusion mapping.
- `outputs/mass_validation_salvage_v2/mass_calibration_registry.csv` publishes a fitted
  `perimeter_framing_allowance = 3.4` on `secondary_beam / steel`, `calibration_rows = 6`,
  `held_out_rows = 0`, MAE 69.68% → 8.50%.
- `calibration_specs/secondary_beam_quantity_calibration_spec.json` records a fitted `3.02` whose
  `fitting_population` is verbatim "6 Warneford steel secondary-beam cases (Hollowcore ×3,
  CLT+steel ×3)". Its config key `SECONDARY_BEAM_QUANTITY_CALIBRATION` is **not** implemented
  anywhere in `edca_code/`, so it is not live in production — but it stands unmarked as an
  apparently valid result.
- `outputs/mass_validation_salvage_v2/mass_validation_row_results.csv` shows five of the six
  excluded rows as `acceptance_status = PASS` after the multiplier;
  `mass_validation_summary.csv` publishes Warneford **59/76 = 77.6% in band, MAE 9.44%** on that
  basis.

Twelve further scripts (workbook generation, release packaging, consistency audit, candidate
evaluation, observation-table and closure builders) construct populations with no exclusion hook
and no assertion.

`tests/test_validation_exclusions.py` passes (5/5, verified) but exercises a synthetic two-row
frame with one hand-written rule. No test asserts that the nine real rules bind to real data, that
an unmatched rule errors, or that the unexcluded invocation is rejected.

---

## Task 3 — Visibility and semantics

`apply_exclusions()` is well designed on the points it covers: it copies rather than mutates,
leaves `modeled_quantity` and `reference_quantity` untouched, adds
`boundary_classification`, `calibration_eligible`, `pass_fail_eligible`,
`validation_exclusion_reason` and `mapping_version`, sets
`acceptance_status = excluded_boundary_mismatch` (a real label, not zero/blank/pass), and a test
confirms the input file is byte-identical afterwards. Excluded rows cannot reach pass/fail totals
because `metric_eligible()` gates the `scored` frame.

**Where it fails the task's requirement.** The distinctions the task asks for are mostly not
representable:
- `not_modeled`, `reference_zero`, `reference_blank`, `missing_output` and `failed_run` have **no
  labels at all** in this vocabulary. The Hawkins/Zeitz coverage gaps (PM-05, six spurious −100%
  rows) remain indistinguishable from genuine prediction errors.
- `zero_feasible_assembly` is *counted* (`n_zero_feasible_assembly_observations`) from a column
  `zero_feasible_assembly` that **no producer in the repo writes**, so it silently reports 0.
- `unknown_boundary` / `no_reference_value` are folded into one "provisional" count.

**Vocabulary collisions — four parallel schemes now classify the same observations:**
`validation_exclusions.py` (`excluded_boundary_mismatch`, `E_UNRESOLVED_COMBINED_PACKAGE`);
`calibration_v1_parameter_spec.json` (`calibration_included`,
`included_after_boundary_transformation`, `validation_only`, `excluded_noncomparable`);
`mass_validation_row_results.csv` (`Comparable` / `Calibration` / `Held-out validation` /
`Reference unavailable`); and the closed vocabulary enforced by
`tests/test_observation_status_vocabulary.py` — which explicitly **prohibits the substring
"unresolved"** in a status, the very word the new class name uses. W19 is simultaneously
`E_UNRESOLVED_COMBINED_PACKAGE` and `calibration_included` depending on which file you read.

---

## Task 4 — Reconciliation with the comparability register

`COMPARABILITY_REGISTER_FROZEN.csv` (307 rows, new columns
`codex_exclusion_mapping_id`, `codex_exclusion_mapping_version`,
`codex_boundary_classification`, `grade_before_codex_exclusion`, `grade_change_justification`).

- **Grade carried before this exclusion: B**, for all nine. Not D, not C. Grade totals move
  A 122 / **B 43 → 34** / C 9 / **D 133 → 142**.
- **Was the regrade to D justified?** Yes, but not for the reason given. It is *not* merely a
  duplication or data-availability artefact being relabelled: the nine literals genuinely have no
  disclosed basis, which is real boundary incomparability. It is *also* a duplication artefact —
  nine rows, three predictions, one building, one document — and both facts are recorded. What is
  **not** justified is the specific claim of scope combination, which the workbook and Codex's own
  decomposition both refute.
- **No Grade A row was excluded.** All nine were Grade B; the exclusion touches nothing graded A.
- **Remaining secondary-framing rows still eligible:** the two `Secondary beam` (Glulam+CLT) rows
  at `6.6x6.6!C58` (198 t) and `6.6x9.0!C58` (291.079 t). These are **not** a genuinely distinct,
  decomposable boundary — they are neighbouring rows from the same workbook option blocks with
  **identical hard-coded-literal provenance** to the nine excluded cells. They are flagged in the
  frozen register as a reviewer inconsistency and must not be fitted; they are the entire fitting
  population of the live `timber_connection_secondary_framing_allowance = 1.4`
  (`held_out_rows = 0`). Neighbouring `Primary steel beam` and `Columns` rows *are* separately
  itemised and are graded A, but are same-building-correlated with the excluded set.

---

## Task 5 — Effective evidence by factor family

`EFFECTIVE_EVIDENCE_BY_FACTOR_FAMILY.csv` (12 families). Repeated Warneford rows are **not**
counted as independent evidence; effective units are distinct
(`case_study_cluster_id` × `edca_prediction_cluster_id`) pairs among rows flagged
`independent_calibration_unit = y`.

| family | raw incl. | raw excl. | eff. A units | eff. B units | indep. case studies |
|---|---|---|---|---|---|
| secondary_beam_scope_factor (steel) | 0 | 9 | 0 | 0 | 0 |
| secondary_beam_scope_factor_timber | 2 | 0 | 0 | 2 | 1 |
| column_practical_minimum | 29 | 0 | 24 | 3 | 3 |
| glulam_column_allowance | 1 | 0 | 0 | 1 | 1 |
| screed_extent_assumption | 10 | 0 | 0 | 0 | 0 |
| primary_beam_span_catalog_repair | 15 | 0 | 14 | 1 | 2 |
| rc_slab_reinforcement | 19 | 0 | 12 | 0 | 2 (11:1 Warneford) |
| rc_column_reinforcement | 13 | 0 | 13 | 0 | 2 (12:1 Warneford) |
| rc_beam_reinforcement | 3 | 0 | 3 | 0 | 1 |
| pt_tendon_allowance | 3 | 0 | 3 | 0 | 1 |
| hawkins_not_modelled_coverage | 0 | 6 | 0 | 0 | 0 |
| zeitz_bay_normalization | 4 | 0 | 0 | 0 | 0 |

**The duplication problem generalises.** The mistake the secondary-beam exclusion prevents is
present in every other family. `rc_column_reinforcement` looks like 13 Grade A observations; 12 are
Warneford and 1 is UCSB. `rc_slab_reinforcement`: 11 Warneford, 1 UCSB. `rc_beam_reinforcement` and
`pt_tendon_allowance` are single-case-study. Only `column_practical_minimum` reaches three
buildings, and even there most rows are Warneford. **No family has two genuinely balanced
independent case studies.**

---

## Task 6 — Is secondary framing closed?

**Excluded as non-comparable, for all nine observations — not physically corrected, not
internally reconciled.** There is no per-observation combination: the treatment is uniform.

I did **not** reopen the physical investigation, and the check that would justify reopening was run
and passed:
- All nine paths in `PHYSICAL_OUTPUT_INTEGRITY_SHA256.csv` hash clean against the working tree
  (three `summary_assemblies_ranked.csv`, three `summary_assemblies_ranked_mass.csv`, three
  control files).
- `AUTHORITATIVE_BASELINE.csv` signed errors reproduce my register exactly.
- All **50 beam-related columns** in the package's own `current_outputs/warneford_{6.6,7.5,9.0}/
  summary_assemblies_ranked_mass.csv` are byte-identical to the SHA-verified baseline. Codex's
  reconstruction and the EDCA production quantity **agree**.

`UNIVERSAL_PHYSICAL_FIX_TESTS.csv` rejects six candidate physical corrections on stated grounds
(enumeration convention, spacing, perimeter framing, shared-line/floor scaling, serviceability),
and `PHYSICAL_GEOMETRY_TRACE.csv` documents an internally consistent interior-line rule. I accept
this: no scalar, spacing change or heavier section is justified by the source.

**One caveat found in passing.** The same `current_outputs/` files **differ from the baseline in
the column family** — `column_family`, `column_variant`, `column_steel_mass_kg`,
`column_timber_mass_kg`, `total_material_mass_kg` and derived per-m² fields all differ across all
three spans. Beams do not. This is not a secondary-framing issue and does not reopen this closure,
but it means the package ships two runs that disagree on columns, and the
`column_practical_minimum` population is not yet stable.

---

## Task 7 — Calibration readiness decision

**NOT READY.** Full reasoning in `CALIBRATION_READINESS_DECISION.md`. Six blockers:

1. **Exclusion filtering reaches no metric path** and bypass is silent (Task 2). Under the task's
   own rule this blocks *every* family, because no metric population in the repo is trustworthy.
2. No frozen analytical baseline (`diagnostics/pre_adjustment_baseline_20260728/` still lacks
   `VALIDATION_SCOPE_MAPPING.csv` / `VALIDATION_SCOPE_SCHEMA.md`).
3. No leave-one-case-out, no cluster-aware holdout, no equal-case-study or quantity weighting code
   exists; the only fitted secondary parameters report `held_out_rows = 0`.
4. Workbook cells feeding the affected families are not `confirmed_fixed_authoritative`:
   `T35`/`T36` (all three sheets) are `dormant_future_risk`; `6.6x6.6!AN40` and `6.6x9.0!AC48` are
   `confirmed_open_authoritative`.
5. All six of PM-01…PM-06 remain `PROVISIONAL_NOT_APPROVED`. PM-06 is systematically directional
   and would be misread as a fittable factor.
6. Fewer than two balanced independent case studies for every family (Task 5).

Blocked by name: `secondary_beam_scope_factor` (→ `excluded_non_comparable`),
`secondary_beam_scope_factor_timber`, `column_practical_minimum`, `glulam_column_allowance`,
`screed_extent_assumption`, `primary_beam_span_catalog_repair` (never-fit),
`hawkins_not_modelled_coverage`, `zeitz_bay_normalization`, `rc_slab_reinforcement`,
`rc_column_reinforcement`, `rc_beam_reinforcement`, `pt_tendon_allowance`.

**First family to test once unblocked: `rc_slab_reinforcement`** — largest Grade A population
(12 effective independent units), matches the task's reinforcement priority, and its single
blocker (PM-06: does the EDCA slab reinforcement routine emit punching-shear or integrity steel?)
is answerable from `edca_code` alone with no new source data.

---

## Task 8 — Factor fitting

**Not reached.** No family cleared the bars, so nothing was fitted. No value was calculated,
inferred or estimated in this session. `CANDIDATE_FACTOR_TESTS.csv` and
`FACTOR_EFFECTS_BY_CASE.csv` were left untouched as null placeholders.
`RECOMMENDED_ADJUSTMENT_FACTORS.yaml` keeps `activated: false` throughout (verified: zero
occurrences of `activated: true`).

---

## Files written by this review

`CODEX_SECONDARY_CLOSURE_REVIEW.csv` · `EXCLUSION_PROPAGATION_AUDIT.csv` ·
`COMPARABILITY_REGISTER_FROZEN.csv` · `EFFECTIVE_EVIDENCE_BY_FACTOR_FAMILY.csv` ·
`CALIBRATION_READINESS_DECISION.md` · `RECOMMENDED_ADJUSTMENT_FACTORS.yaml` (statuses only) ·
`CODEX_IMPLEMENTATION_REQUEST.md` (R3 addendum) · this file.

No file outside `diagnostics/independent_calibration_review_20260728/` was modified. The EDCA
pipeline was not run. `tests/test_validation_exclusions.py` was executed read-only (5 passed).
