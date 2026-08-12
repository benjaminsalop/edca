# Pre-Baseline-Freeze Summary — Independent Review, Round 2

Date: 2026-07-28. Scope: **mass only**; carbon out of scope.
Purpose: harden the round-1 deliverable set by re-verifying every claim against the
**authoritative** workbooks, and hand Codex a package that separates *already-fixed workbook
defects* from *real EDCA residuals*.

This round performed **verification only**. No adjustment factor was fitted, calculated or
inferred. No production code, catalog or original workbook was modified.

---

## 1. Confirmed OPEN defects in authoritative workbooks

Four items are open in a current authoritative file. Each was read cell-by-cell this round.

### 1.1 `Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` (27 Jul) — `6.6x6.6!AN40`

```
6.6x6.6!AN40 = =IF(OR(C40="",T40=""),"",C40-T40)          <- missing -T42
6.6x7.5!AN40 = =IF(OR(C40="",T40=""),"",C40-T40-T42)
6.6x9.0!AN40 = =IF(OR(C40="",T40=""),"",C40-T40-T42)
```

`T42` is the EDCA **Screed** line: `S42 = "Screed"`, fed by `Y42 = =summary_6_6!AG54*2400/1000/3`
(column Y header "Screed"), value **819.36 t/level**. The reference has no screed line on this
option (`C42` blank); `C40 = 1764 t/level` absorbs screed into "Slabs".

- `AN40` `+369.95` -> `-449.41 t/level`; `AO40` `+20.97%` -> `-25.48%`.
- **Propagates**: `AN40` -> `AN39 = =SUM(AN40:AN46)` (option total) -> `AO39`.
  Option total `+687.71` -> `-131.65 t/level`, i.e. `+28.50%` -> `-5.46%`.
- **Does not** propagate to the Warneford `Comparison` sheet (carbon only). There are **zero**
  conditional-formatting rules in any sheet of any of the four workbooks, and no pass/fail
  summary cells.

### 1.2 `UCSB_Comparison_populated.xlsx` (27 Jul) — `Sheet1!D11`, `D12` (DORMANT)

`=C11/3` and `=C12/3` against a **2-level** building. Correct divisor **2**, triangulated from
three independent cells: `UCSB_Project_Assumptions` "Stories above grade" = 2; `Sheet1!V1` header
"Weight (2 levels)"; siblings `D3..D10` all `/2`.

Dormant: the only dependents are `AO11/AP11/AO12/AP12`, guarded by `IF(OR(D11="",U11=""))`, and
`U11`/`U12` are **empty** — EDCA produces no UCSB beam quantity (catalog granularity gap).
Verified by regex scan: no other cell in the workbook references `D11` or `D12`.

### 1.3 Six spurious `-100%` observations — `Hawkins!U5,U8,U14,U15,U16` and `Zeitz!U14`

`Hawkins!U5` is literal `0`; `U8/U14/U15/U16` are empty; `AO = =IFERROR(U-D,"")` and
`AP = =IFERROR(AO/D,"")` therefore yield `-D` and `-100%`. **This got worse upstream:**
authoritative `Zeitz!U14/V14` now carry a live formula evaluating to `0` (`AP14 = -100%`), where
the stale repo copy held the honest text `"not modeled - no PT case in zeitz_tool"`.

### 1.4 `Warneford 6.6x9.0!AC48 = =summary_9_0!#REF!*7850*5690/1000`

Still broken upstream. **Carbon column only — out of mass scope**, no mass cell depends on it.
(Note: this corrects a prior belief that the Warneford `AC48 #REF!` had been repaired.)

### Also newly found this round

- `MKA!C27` in the 27-Jul copy uses a **0.04 ft** slab thickness (`=0.04*279532*0.0283168466*2.4`),
  giving `AP27 = +629%`. The 28-Jul workbook uses `(3/12)` ft and reports `+16.7%`. **Reference-side
  workbook error, not an EDCA defect.** Open in 27-Jul, fixed in 28-Jul.
- `Zeitz!D6 = =319/3` while `D10/D14/D18 = C/4`. The reference-side level count is internally
  inconsistent and unsourced. **Unresolved — not to be fitted.**
- Warneford screed scope is **not uniform within one sheet**: rows 20/42 have no reference screed
  line, but rows 53/60 do (`C53 = C60 = 939 t/level`). Two different mappings are needed.
- All three round-1 `*_corrected_v1.xlsx` copies contain **no cached values** (openpyxl-written);
  every formula reads as `None` under `data_only=True`. They are unusable as a data source.

---

## 2. Stale-repository-only defects — NOT current EDCA residuals

`inputs/reference_workbooks/` is a full generation behind. Sheets were renamed upstream
(`MKA_CISC_Comparison` -> `MKA`, `Kumar_BoM_Comparison` -> `Kumar`,
`Hawkins_DLCA_Comparison` -> `Hawkins`, `Zeitz_Parking_Comparison` -> `Zeitz`) and a `Hafez`
sheet was added. **46 of 86** audit rows are `confirmed_fixed_authoritative`:

| defect | repo copy | authoritative |
|---|---|---|
| MKA level divisor `U6,U7,U8,U14,U20,U23,U27,U37,U39,U48,U50` | `/8` | `/7` — fixed |
| MKA `U50` cross-study reference | `=(kumar_tool!AC2)*2400/1000/8` | `=(mka_tool!AC2)*2400/1000/7` — fixed |
| 6 pasted rows `Kumar!C5,C34`, `MKA!C5,C19,C32,C43` | Warneford constants (`C5`/`C32` byte-identical across two case studies) | `=SUM(...)` roll-ups of own child rows — fixed |
| `Kumar!D52` | `=366.47` | `=(164.65+201.827)/12` — fixed |
| `Kumar!C42` | `3850.72` (volume as weight) | `=3850.72*2400/1000` — fixed |
| Warneford `T2,T8,T16,T24,T31,T39,T48,T55` x3 sheets | `=SUM(X:AC)` | `=SUM(W:AB)` — fixed |
| `UCSB Sheet1!AO2,AP2` | DIV/0 on a metadata row | empty — fixed |

An exhaustive regex scan of **every formula in both authoritative BoM copies** for wrong-tool-sheet
references returned **zero** hits. The single contamination hit in the entire scan was the repo
copy's `MKA_CISC_Comparison!U50`.

A further **25 of 86** rows are `dormant_future_risk` — the flagged short SUM ranges do persist
upstream, but every omitted cell is a hard literal `0`, so no displayed value is currently wrong.

Audit status distribution (86 rows): `confirmed_fixed_authoritative` 46,
`dormant_future_risk` 25, `confirmed_open_authoritative` 10, `unresolved` 4,
`repo_copy_stale_only` 1.

---

## 3. Effective independent calibration units

**Do not present 122 Grade A rows as 122 independent pieces of evidence.**

| grade | raw register rows | effective independent units | distinct case studies |
|---|---|---|---|
| A | 122 | **103** | 4 |
| B | 43 | **21** | 2 |
| C | 9 | 3 | 2 |
| D | 133 | 70 | 5 |

Independence unit = distinct (`case_study_cluster_id` x `edca_prediction_cluster_id`) pair,
excluding rows that are byte-identical repeats of another row's EDCA prediction and rows that are
option/assembly totals derived by summation from sibling rows in the same register.

Correlation structure identified (columns now in `COMPARABILITY_REGISTER.csv`):
- **45 duplicate-prediction groups covering 126 rows** — mostly Warneford, where the same catalog
  family is selected across the 6.6 / 7.5 / 9.0 span sheets and the EDCA side is byte-identical.
- Option/assembly TOTAL rows are sums of their own sibling component rows.
- All rows within a case share **one** reference document, so their source-method uncertainty is
  fully shared. The true ceiling on building-level evidence is **6 case studies from 6 reference
  documents**.

Per-row `recommended_calibration_weight = 1/cluster_size` is recorded as **bookkeeping for future
use**. It is a weight, not an adjustment factor, and nothing consumes it.

Consequence for the factor candidates: `glulam_column_allowance` (2 fit rows) and
`secondary_beam_scope_factor_timber` (2 rows) reduce to 1-2 units after clustering. The Warneford
secondary-beam population reduces to **2** independent EDCA predictions.

---

## 4. Unresolved scope mappings

Six provisional proposals are recorded in `REFERENCE_BOUNDARY_MATRIX.csv` with
`mapping_status = PROVISIONAL_NOT_APPROVED`. Every `allocation_basis` is drawn from the closed set
`source_explicit | geometry_reconstruction | component_decomposition | assumption | unresolved`.
**No fitted fraction appears in any of them.**

| id | issue | allocation_basis | grade if accepted |
|---|---|---|---|
| PM-01 | Zeitz per-bay normalization; undocumented `/4400`; `D6 = /3` vs `D10/D14/D18 = /4` | `geometry_reconstruction` | C |
| PM-02 | Warneford screed absorption — inconsistent *within* a sheet | `component_decomposition` | B / C |
| PM-03 | MKA PT slab bundles strand with concrete; `U39` uses concrete only | `component_decomposition` | A |
| PM-04 | Kumar `C52 = =(164.65+201.827)` "Rebar, Rod, Light Sections" — split unattributed | `unresolved` | D now, B if isolated |
| PM-05 | Hawkins / Zeitz zero-vs-not-modelled (6 rows) | `source_explicit` | excluded (coverage gap) |
| PM-06 | Punching-shear studs / integrity reinforcement scope, unstated everywhere | `unresolved` | B at best |

PM-06 is the systematic risk: if the reference includes this steel and EDCA does not, every RC
slab-rebar residual carries the same directional bias across cases — precisely the shared bias
that would be mistaken for a fittable factor.

---

## 5. Blocking requests for Codex

Full detail with acceptance tests in `CODEX_IMPLEMENTATION_REQUEST.md`.

**Blocking (calibration cannot start):**
- **R0-A** frozen analytical baseline — `diagnostics/pre_adjustment_baseline_20260728/` does not exist.
- **R0-B** reference-data / workbook hashes; and a decision on whether the 27-Jul or the 28-Jul
  superset BoM workbook is authoritative.
- **R0-C** validation-scope schema + engine; unresolved mappings must fail visibly.
- **R0-D** programmatic comparable-output extraction (current path is hardcoded cell addresses and
  hardcoded densities; row addresses shifted `15->17`, `26->30`, `50->54` between generations).
- **R0-E** neutral adjustment architecture, byte-identical to baseline when neutral.
- **Section 2.1** — the 46 already-fixed workbook defects must not be counted as EDCA residuals.
- **W1** — Warneford `6.6x6.6!AN40`.
- **M3** — not-modelled must be distinguishable from predicted-zero (6 spurious `-100%` rows).
- **PM-01..PM-06** for the rows each covers.

**Non-blocking:** W2 (UCSB `D11/D12`, dormant), W3 (carbon-only `#REF!`), M1 (AISC `max_span`
catalog repair — **never** an empirical factor), M2 (catalog granularity gap), H1.

**H1 — the "weekend -2 ledger" does not exist.** Searched `diagnostics/`, `calibration_specs/`,
root markdown and the project memory directory for `ledger` and `weekend`. The only related
artifacts are `diagnostics/warneford_production_repair_20260727/COLUMN_ROOT_CAUSE.md` and
`COLUMN_TRACE.csv`, which compare a pre-weekend to a post-weekend output directory and conclude
there is **no** material column regression. Recorded as absent and explicitly non-blocking.

---

## 6. Explicit confirmations

### 6.1 No factor values were fitted this round

`RECOMMENDED_ADJUSTMENT_FACTORS.yaml` holds **8** candidates. Every one has
`central_value: null`, `sensitivity_range: null`, `fitted: false`, `activated: false`.
Five are `blocked_pending_codex_baseline`; three (`screed_extent_assumption` -> PM-02,
`hawkins_not_modelled_coverage` -> PM-05, `zeitz_bay_normalization` -> PM-01) are
`blocked_pending_scope_resolution` with a named blocking mapping. `CANDIDATE_FACTOR_TESTS.csv` and `FACTOR_EFFECTS_BY_CASE.csv` were
not populated. The AISC `max_span` item is labelled
`classification: MECHANICAL_CATALOG_REPAIR_NOT_AN_EMPIRICAL_FACTOR`, `never_fit: true`.

No number in any deliverable was obtained by regression, optimisation, averaging of residuals, or
back-solving. Every quantity cited is either a cell value read directly from a workbook or an
arithmetic consequence of a stated formula change.

### 6.2 No production code or original workbook was modified

Verified by `git status` and by SHA256 comparison at the end of this round.

- **Writes this round were confined to** `diagnostics/independent_calibration_review_20260728/`
  and a session scratchpad outside the repo.
- **Original repo workbooks unchanged** (identical to the session-start digests):
  - `inputs/reference_workbooks/Structural_BoM_Validation_Comparison_Format_Final.xlsx` `a4574edf...`
  - `inputs/reference_workbooks/UCSB_Comparison_populated.xlsx` `da57bd75...`
  - `inputs/reference_workbooks/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` `67ca3b38...`
- **Authoritative OneDrive workbooks unchanged** — `14c29cf6...`, `e7f9ccf2...`, `fd41d261...`,
  `b9a87481...`. They were copied to a scratchpad and read there; the originals were never opened
  for writing.
- **No new corrected workbook copy was created.** The one defect still open upstream (W1) is
  already represented in the existing round-1 Warneford corrected copy; no new confirmed defect
  warranted a new copy.
- `edca_code/`, `inputs/canonical/`, `inputs/source/presets/`, ranking logic, carbon factors,
  secondary-beam logic, column logic and protected outputs were **not touched**. The 45 modified
  tracked files and the `outputs/resync_20260721/` deletions shown by `git status` were all
  present at session start and are not attributable to this round.
- **The EDCA pipeline was not run.**

---

## 7. Deliverables in this directory

| file | change this round |
|---|---|
| `WORKBOOK_FORMULA_AUDIT.csv` | 81 -> **86** rows; added `status`, `reverification_note_20260728b`, `authoritative_28jul_state`, `reverified_by`, `reverified_on`. All 81 re-verified against the authoritative copies, not relabelled. |
| `DEFECT_REVERIFICATION_20260728B.csv` | **NEW.** Full re-derivation of the five high-impact defect families. |
| `COMPARABILITY_REGISTER.csv` | added `case_study_cluster_id`, `reference_source_cluster_id`, `edca_prediction_cluster_id`, `independent_calibration_unit`, `duplicate_or_correlated_observation`, `duplication_reason`, `cluster_size`, `recommended_calibration_weight`. |
| `EFFECTIVE_INDEPENDENT_EVIDENCE_SUMMARY.csv` | **NEW.** Raw vs effective counts by grade. |
| `REFERENCE_BOUNDARY_MATRIX.csv` | added 11 mapping columns and 6 `PM-01..PM-06` provisional rows. |
| `CORRECTED_WORKBOOK_CHANGELOG.csv` | all 95 entries classified: 1 substantive-and-still-needed, 72 substantive-but-superseded, 22 cosmetic/no numeric effect. |
| `WORKBOOK_COPY_PROVENANCE.csv` | **NEW.** SHA256 for original / authoritative / corrected copies plus what changed in each. |
| `CODEX_IMPLEMENTATION_REQUEST.md` | rewritten, prioritised, every request carries evidence + expected behavior + files + acceptance test + blocks-calibration flag. |
| `CODEX_BASELINE_REVIEW_CHECKLIST.md` | **NEW.** 16-item mechanical pass/fail/blocked checklist. |
| `RECOMMENDED_ADJUSTMENT_FACTORS.yaml` | 6 -> 8 candidates, all null; two blocking states distinguished. |
| `*_corrected_v1.xlsx` | **unchanged.** Superseded — see W4. |
