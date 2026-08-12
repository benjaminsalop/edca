# Codex Baseline Package — Review Checklist

Purpose: a **mechanical** pass/fail/blocked review to run the moment Codex's frozen-baseline
package lands. Every item is checkable by inspection or by a command — none requires judgement
about whether a residual is "reasonable".

Prepared by the independent calibration-methodology review, 2026-07-28 (round 2).
Scope: **mass only**. Carbon out of scope.

**How to use.** Fill the `result` field with exactly one of `pass` / `fail` / `blocked`.
`blocked` means the package does not yet contain what the item checks — it is not a soft pass.
Record the evidence (path, cell, command output) in `evidence`. Do not fill any field in
advance; all are deliberately empty.

---

## A. Package integrity

### A1 — Required files exist
- **How to check:** list the baseline directory. Confirm the presence of: the frozen prediction
  set (one row per `COMPARABILITY_REGISTER.csv` row), a run manifest, `VALIDATION_SCOPE_SCHEMA.md`,
  `VALIDATION_SCOPE_MAPPING.csv`, and the comparable-output extraction CSV.
- **Fail if:** any is absent, or the prediction set has fewer rows than the register minus
  declared coverage-gaps.
- `result:` &nbsp; `evidence:`

### A2 — Hashes and provenance populated
- **How to check:** the manifest records, for the pipeline run, the commit SHA, control files,
  and catalog hashes; and for every reference workbook read, the filename, SHA256 and sheet list.
  Grep for empty/placeholder hash fields.
- **Fail if:** any hash field is empty, `TODO`, or a filename without a digest.
- `result:` &nbsp; `evidence:`

### A3 — Dirty-state disclosure complete
- **How to check:** the manifest states whether the working tree was clean at run time, and if
  not, lists every modified/untracked path. Cross-check against `git status --porcelain` at the
  recorded SHA.
- **Fail if:** the run was made from a dirty tree and the manifest does not enumerate the
  modifications. (At the time of writing this repo has ~45 modified tracked files including
  `edca_code/scripts/*` and `inputs/canonical/*`, so a silent "clean" claim is a fail.)
- `result:` &nbsp; `evidence:`

### A4 — Authoritative workbook versions referenced
- **How to check:** the recorded workbook SHA256s match the OneDrive authoritative copies, **not**
  `inputs/reference_workbooks/`. Reference values (round 2):
  - `Structural_BoM_Validation_Comparison_Format_Final.xlsx` (27 Jul) `14c29cf6...`
  - `Structural_BoM_Validation_Final.xlsx` (28 Jul superset) `e7f9ccf2...`
  - `UCSB_Comparison_populated.xlsx` (27 Jul) `fd41d261...`
  - `Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` (27 Jul) `b9a87481...`
  Full digests in `WORKBOOK_COPY_PROVENANCE.csv`.
- **Fail if:** any hash matches a stale repo copy (`a4574edf...`, `da57bd75...`, `67ca3b38...`)
  or a round-1 `*_corrected_v1.xlsx` (`1e5f5605...`, `6b0f6fee...`, `156fdbba...`).
- **Also fail if:** the package does not state which BoM workbook (27-Jul vs 28-Jul superset)
  it treats as authoritative.
- `result:` &nbsp; `evidence:`

---

## B. Run correctness

### B1 — Selected variants match accepted controls
- **How to check:** for every case, the selected variant id in the baseline equals the variant
  recorded in the accepted control file under `setup/control_files/`. Diff the two lists.
- **Fail if:** any case selects a variant not present in its accepted control, or the control
  file used is not the one named in the manifest.
- `result:` &nbsp; `evidence:`

### B2 — Zero-feasible cases explicit
- **How to check:** any case/design for which no feasible variant exists is emitted with an
  explicit zero-feasible status, not as an absent row and not as a zero quantity.
- **Fail if:** a case silently disappears from the output, or a zero-feasible case is
  indistinguishable from a case predicting zero mass.
- `result:` &nbsp; `evidence:`

### B3 — Full vs comparable totals kept separate
- **How to check:** each case carries two clearly named totals — the full EDCA total and the
  comparable-scope subtotal — and they are never conflated in any summary. Confirm the column
  names differ and that any reported error uses the comparable subtotal.
- **Fail if:** one total is reported, or the comparable subtotal is derived by an undocumented
  subtraction.
- `result:` &nbsp; `evidence:`

---

## C. Scope mapping

### C1 — Comparable mappings versioned
- **How to check:** `VALIDATION_SCOPE_MAPPING.csv` carries a version identifier, and every
  register row references a mapping id. Mappings live in data, not in spreadsheet formulas.
- **Fail if:** any comparable value depends on a formula written inside an `.xlsx`.
- `result:` &nbsp; `evidence:`

### C2 — Unresolved mappings fail visibly
- **How to check:** force one mapping to `unresolved` and re-run the comparison step. The
  affected rows must emit no signed error and a visible blocked status.
- **Fail if:** the row silently defaults to full inclusion, full exclusion, or a zero.
- **Specific rows to inspect:** the six provisional mappings `PM-01`..`PM-06` in
  `REFERENCE_BOUNDARY_MATRIX.csv`. Any of them still marked `PROVISIONAL_NOT_APPROVED` must be
  blocking, not silently applied.
- `result:` &nbsp; `evidence:`

### C3 — Not-modelled is distinct from predicted-zero
- **How to check:** search the baseline for signed errors of exactly `-100%`. For each, confirm
  EDCA genuinely predicted zero rather than not modelling the component.
- **Fail if:** any of the six known coverage-gap rows appears as a `-100%` error:
  `Hawkins!U5, U8, U14, U15, U16` and `Zeitz!U14`.
- `result:` &nbsp; `evidence:`

### C4 — Already-fixed workbook defects are not counted as residuals
- **How to check:** confirm no residual traces to a cell listed in section 2.1 of
  `CODEX_IMPLEMENTATION_REQUEST.md` (the `confirmed_fixed_authoritative` rows of
  `WORKBOOK_FORMULA_AUDIT.csv`, 46 of 86).
- **Fail if:** the MKA `/8` divisor, the `kumar_tool` cross-reference, the six pasted
  option-header rows, `Kumar!D52`, `Kumar!C42`, the Warneford `SUM(X:AC)` totals, or
  `UCSB!AO2/AP2` appear as EDCA accuracy results.
- `result:` &nbsp; `evidence:`

---

## D. Adjustment neutrality

### D1 — Adjustment contributions all zero / disabled
- **How to check:** grep the adjustment configuration for any non-null `central_value`; confirm
  every factor reports `activated: false` and a zero/identity contribution in the output.
- **Fail if:** any factor carries a number, however labelled ("provisional", "illustrative",
  "sensitivity"). All eight candidates in `RECOMMENDED_ADJUSTMENT_FACTORS.yaml` must remain null.
- `result:` &nbsp; `evidence:`

### D2 — Neutral layer is byte-identical to the baseline
- **How to check:** run with the adjustment layer enabled and all factors neutral; diff against
  the frozen baseline.
- **Fail if:** the diff is non-empty.
- `result:` &nbsp; `evidence:`

### D3 — No case-specific behavior in mechanics or factor code
- **How to check:** grep the mechanics and adjustment modules for case names and identifiers —
  `warneford`, `ucsb`, `mka`, `kumar`, `hawkins`, `zeitz`, `hafez`, and any case id — outside of
  configuration loading and logging.
- **Fail if:** any branch, constant or lookup in mechanics or factor code keys on a case
  identity. Case-specific data belongs in control files, never in mechanics.
- `result:` &nbsp; `evidence:`

### D4 — AISC `max_span` is treated as a catalog repair, not a factor
- **How to check:** confirm the `max_span` item appears only as a catalog/mechanical repair and
  never as an entry in an adjustment table with a numeric value.
- **Fail if:** it appears as an empirical factor under any name.
- `result:` &nbsp; `evidence:`

---

## E. Reconciliation coverage

### E1 — Secondary-beam reconciliation includes cross-case regression
- **How to check:** the secondary-beam reconciliation covers more than Warneford. Confirm at
  minimum that MKA and Kumar composite/steel-framed designs are included, and that a regression
  check exists which would fail if a secondary-beam change moved a non-Warneford case.
- **Fail if:** the only evidence is Warneford. Per the independence analysis, the Warneford
  secondary-beam population reduces to **2** independent EDCA predictions after cross-span
  duplication is removed — that is not a basis for any conclusion.
- `result:` &nbsp; `evidence:`

### E2 — Workbook extraction reads the approved comparable values
- **How to check:** the extraction step reads the comparable values named in the approved
  mapping, keyed on case/design/component/material — not by hardcoded cell address. Verify by
  inserting a row into a tool sheet and confirming the extraction still resolves correctly.
- **Fail if:** extraction breaks, or silently returns a neighbouring cell, when sheet rows shift.
  This is not hypothetical: between generations the MKA tool rows moved `15 -> 17`, `26 -> 30`,
  `50 -> 54`, and the sheets were renamed.
- `result:` &nbsp; `evidence:`

### E3 — Effective independence is reported, not raw row counts
- **How to check:** any claim about evidence volume cites effective independent calibration
  units, not register rows. Round-2 figures: Grade A **103 units from 4 case studies** (not 122
  rows); Grade B **21 units from 2 case studies** (not 43 rows). Source:
  `EFFECTIVE_INDEPENDENT_EVIDENCE_SUMMARY.csv`.
- **Fail if:** the package presents 122 Grade A rows as 122 independent pieces of evidence.
- `result:` &nbsp; `evidence:`

---

## Sign-off

| field | value |
|---|---|
| reviewer | |
| date | |
| baseline package path | |
| baseline commit SHA | |
| items pass | |
| items fail | |
| items blocked | |
| overall verdict | |

An overall verdict of **accept** requires zero `fail` and zero `blocked` on every item in
sections A, C and D. Sections B and E may carry `blocked` items provided each is individually
listed as an outstanding request.
