# Codex Implementation Request

From: independent calibration-methodology review, round 2, 2026-07-28.
Scope: **mass only**. Carbon is out of scope.
Every claim below was re-derived this round by reading cells in the **authoritative OneDrive
workbooks**, not from the round-1 notes. Nothing here is a broad-audit request.

Authoritative workbook directory (read-only, never written to by this review):
`~/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/`

| file | date | sha256 (first 16) |
|---|---|---|
| `Structural_BoM_Validation_Comparison_Format_Final.xlsx` | 27 Jul | `14c29cf68aaebada` |
| `Structural_BoM_Validation_Final.xlsx` | 28 Jul (superset) | `e7f9ccf2a5e61832` |
| `UCSB_Comparison_populated.xlsx` | 27 Jul | `fd41d261c10d8bc0` |
| `Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` | 27 Jul | `b9a87481e86c8cfe` |

Full hashes, including the stale repo copies and the round-1 corrected copies, are in
`WORKBOOK_COPY_PROVENANCE.csv`.

---

# 1. Blocking production infrastructure

These block **all** calibration work. Nothing downstream can proceed until they land.

## R0-A — Frozen analytical baseline

- **Evidence:** `diagnostics/pre_adjustment_baseline_20260728/` does not exist (re-verified by
  directory listing 2026-07-28). There is no "before" state against which any adjustment could
  be evaluated.
- **Expected behavior:** a single immutable directory containing the unadjusted EDCA prediction
  for every case/design/component/material row that appears in `COMPARABILITY_REGISTER.csv`,
  emitted by one pipeline run, with the run's commit SHA, control files, and catalog hashes
  recorded alongside.
- **Files likely involved:** `edca_code/scripts/run_edca.py`, `setup/control_files/*.yaml`,
  a new `diagnostics/pre_adjustment_baseline_<date>/`.
- **Acceptance test:** re-running the recorded command at the recorded commit reproduces every
  prediction byte-identically; a diff of two independent runs is empty.
- **Blocks calibration:** **YES.**

## R0-B — Reference-data and workbook hashes

- **Evidence:** all three `inputs/reference_workbooks/*.xlsx` copies differ by SHA256 from the
  authoritative OneDrive copies, and the BoM workbook is a whole generation behind (sheets
  renamed `MKA_CISC_Comparison` -> `MKA`, `Kumar_BoM_Comparison` -> `Kumar`,
  `Hawkins_DLCA_Comparison` -> `Hawkins`, `Zeitz_Parking_Comparison` -> `Zeitz`; a `Hafez`
  sheet added). Several large "residuals" computed from the repo copies are already-fixed
  workbook defects — see section 2.
- **Expected behavior:** the baseline records, for every reference workbook it reads, the
  filename, SHA256, modification date and sheet list; and the pipeline refuses to run if a
  workbook hash does not match the recorded one.
- **Files likely involved:** `inputs/reference_workbooks/`, `scripts/observation_mapping/*.py`,
  baseline manifest.
- **Acceptance test:** mutating one byte of a reference workbook causes the baseline build to
  fail loudly with the expected-vs-actual hash, not to silently produce different numbers.
- **Blocks calibration:** **YES.**
- **Decision needed from you:** which BoM workbook is authoritative — the 27-Jul
  `..._Comparison_Format_Final.xlsx` or the 28-Jul `Structural_BoM_Validation_Final.xlsx`
  superset (9 additional case studies, a full Hafez sheet, a `Validation_Index`, and two MKA
  reference-side fixes the 27-Jul copy lacks). This review has audited the 27-Jul copy in full
  and the 28-Jul copy only where it touches the four defect families.

## R0-C — Validation-scope schema and engine

- **Evidence:** no `VALIDATION_SCOPE_SCHEMA.md` or `VALIDATION_SCOPE_MAPPING.csv` exists
  anywhere in the repo. Six distinct scope transformations are currently improvised inside
  spreadsheet formulas (section 4), and at least one of them is applied inconsistently across
  three sibling sheets of the same workbook.
- **Expected behavior:** scope mappings are declared as versioned data, not as spreadsheet
  formulas; the engine emits, per row, which components are on each side of the boundary and
  whether the mapping is resolved.
- **Files likely involved:** new schema + engine module; `COMPARABILITY_REGISTER.csv`;
  `REFERENCE_BOUNDARY_MATRIX.csv` (six `PM-01..PM-06` provisional proposals are drafted there
  for you to accept, reject or amend — none is approved).
- **Acceptance test:** a row whose mapping is `unresolved` produces **no** signed error and a
  visible blocked status; it must not default to full inclusion or full exclusion.
- **Blocks calibration:** **YES.**

## R0-D — Comparable-output extraction

- **Evidence:** every EDCA-side quantity in every workbook is produced by a hand-written cell
  formula that hardcodes both the tool-sheet cell address and the density
  (e.g. `MKA!U39 = =(mka_tool!AC17)*2400/1000/7`). Round 1 found a formula pointing at the
  wrong case study's tool sheet entirely; row addresses shifted between generations
  (`mka_tool!AC15` -> `AC17`, `AC26` -> `AC30`, `BX50` -> `BX54`). This is not a reproducible
  extraction path.
- **Expected behavior:** comparable EDCA totals are extracted programmatically from the
  pipeline output, keyed on case/design/component/material, and written to a versioned CSV that
  the workbook (or the report) consumes. Densities come from the EDCA output, not from the
  formula.
- **Files likely involved:** `scripts/observation_mapping/`, new extraction module.
- **Acceptance test:** for every register row, the extracted value equals the workbook's
  EDCA-side value to within floating-point tolerance, **or** the discrepancy is reported. Zero
  silent mismatches.
- **Blocks calibration:** **YES.**

## R0-E — Neutral adjustment architecture

- **Evidence:** `RECOMMENDED_ADJUSTMENT_FACTORS.yaml` holds 8 candidates, all with
  `central_value: null`, `fitted: false`, `activated: false`. No mechanism exists to carry a
  factor without applying it.
- **Expected behavior:** an adjustment layer that is structurally present but numerically
  inert — every contribution zero/identity, every factor individually toggleable, and the
  adjusted and unadjusted totals both reported side by side.
- **Files likely involved:** new adjustment module; must **not** touch mechanics, ranking,
  catalogs or secondary-beam/column logic.
- **Acceptance test:** with the layer enabled and all factors at their neutral values, output
  is byte-identical to the frozen baseline.
- **Blocks calibration:** **YES.**

---

# 2. Confirmed workbook / data defects

**Caveat, stated rather than assumed:** it is not established that workbook generation is in
Codex's scope. If it is not, treat this section as information the baseline must *account for*
(by pointing at the authoritative copies and by not counting fixed defects as residuals), not
as an instruction to edit spreadsheets. This review did not modify any original or authoritative
workbook.

Full evidence: `DEFECT_REVERIFICATION_20260728B.csv`; per-cell statuses in
`WORKBOOK_FORMULA_AUDIT.csv` (86 rows, `status` column).

## 2.1 Already fixed upstream — DO NOT carry as EDCA residuals

| id | cells | repo copy | authoritative 27-Jul |
|---|---|---|---|
| D1 | `MKA!U6,U7,U8,U14,U20,U23,U27,U37,U39,U48,U50` | `/8` | `/7` — **fixed** |
| D2 | `MKA!U50` | `=(kumar_tool!AC2)*2400/1000/8` | `=(mka_tool!AC2)*2400/1000/7` — **fixed** |
| D5 | `Kumar!C5,C34`, `MKA!C5,C19,C32,C43` | pasted Warneford constants (`C5` and `C32` byte-identical across two different case studies) | `=SUM(...)` roll-ups of each sheet's own child rows — **fixed** |
| — | `Kumar!D52` | `=366.47` hardcoded | `=(164.65+201.827)/12` — **fixed** |
| — | `Kumar!C42` | `3850.72` (a volume labelled as weight) | `=3850.72*2400/1000` — **fixed** |
| — | `Warneford T2,T8,T16,T24,T31,T39,T48,T55` x3 sheets | `=SUM(X:AC)` | `=SUM(W:AB)` — **fixed** |
| — | `UCSB Sheet1!AO2,AP2` | DIV/0 formulas on a metadata row | empty — **fixed** |
| — | `MKA!C27` | 0.04 ft slab thickness (27-Jul) | `=(3/12)*279532*...` in the 28-Jul workbook; `AP27` moves +629% -> +16.7% — **fixed in 28-Jul only** |

A whole-workbook regex scan of every formula in both authoritative BoM copies for wrong-tool-sheet
references returned **zero** hits.

**Request:** the baseline must not report any of these as an EDCA accuracy result.
- **Acceptance test:** no residual in the baseline traces to any cell in this table.
- **Blocks calibration:** **YES** — these are large enough to dominate a fit.

## 2.2 Still open in an authoritative workbook

### W1 — `Warneford 6.6x6.6!AN40` missing the screed term (highest impact open defect)

- **Evidence:** `6.6x6.6!AN40 = =IF(OR(C40="",T40=""),"",C40-T40)`, while `6.6x7.5!AN40` and
  `6.6x9.0!AN40` both read `...C40-T40-T42`. `T42` is the EDCA **Screed** line
  (`S42 = "Screed"`, fed from column Y "Screed", `= summary_6_6!AG54*2400/1000/3`), 819.36 t/level.
  The reference has no screed line on this option (`C42` blank); `C40 = 1764` absorbs it.
- **Expected behavior:** like-for-like comparison, i.e. reference slab vs EDCA slab + screed,
  applied by a declared mapping (`PM-02`) rather than by an ad-hoc formula term.
- **Propagation (checked this round):** `AN40` -> `AN39 = =SUM(AN40:AN46)` (option total) ->
  `AO39 = =IFERROR(AN39/C39,"")`. It does **not** reach the Warneford `Comparison` sheet, which
  is carbon-only. There are **zero** conditional-formatting rules anywhere in the workbook and
  no pass/fail summary cells.
- **Impact:** Slabs row `+20.97%` -> `-25.48%`; hollowcore option total `+28.50%` -> `-5.46%`.
  Note the direction: this makes the slab line *worse* and the option total *better*.
- **Files likely involved:** the Warneford workbook (if in scope) or the scope-mapping layer.
- **Acceptance test:** all three span sheets apply the identical screed rule, and the rule's
  source is a declared mapping, not a formula.
- **Blocks calibration:** **YES** for any Warneford hollowcore observation.

### W2 — `UCSB Sheet1!D11`, `D12` divide by 3 for a 2-level building (dormant)

- **Evidence:** `D11 = =C11/3`, `D12 = =C12/3`, while `D3..D10` all use `/2`,
  `Sheet1!V1` is headed `"Weight (2 levels)"`, and `UCSB_Project_Assumptions` states
  `Stories above grade = 2`. Correct divisor is **2**.
- **Dormant:** only dependents are `AO11/AP11/AO12/AP12`, guarded by
  `IF(OR(D11="",U11=""))`; `U11`/`U12` are empty because no catalog family produces a UCSB beam
  quantity. Verified by regex scan — no other cell references `D11` or `D12`.
- **Expected behavior:** fix before any UCSB beam prediction exists, or the first beam number
  will be graded against a denominator 50% too small.
- **Acceptance test:** `D11 = =C11/2`, `D12 = =C12/2`; UCSB level count sourced from one place.
- **Blocks calibration:** **NO** today. **YES** the moment UCSB beams are predicted.

### W3 — `Warneford 6.6x9.0!AC48 = =summary_9_0!#REF!*7850*5690/1000`

- Still broken in the authoritative copy. **Carbon column only — out of mass scope.** No mass
  cell depends on it. Recorded for completeness; no action requested for the mass salvage.
- **Blocks calibration:** **NO.**

### W4 — Round-1 corrected copies are unusable as a data source

- **Evidence:** all three `*_corrected_v1.xlsx` were written by openpyxl, which discards cached
  formula results; every formula cell reads as `None` under `data_only=True`. They were also
  derived from the **stale repo copies**.
- **Request:** do not consume them. Of their 95 changes, exactly **1** is still needed (W1);
  see `CORRECTED_WORKBOOK_CHANGELOG.csv`.
- **Blocks calibration:** **NO**, provided nothing reads them.

---

# 3. Candidate mechanical defects

Only items with direct evidence. These are EDCA-code/catalog matters, kept deliberately separate
from sections 2 and 4.

## M1 — AISC `max_span` catalog defect

- **Evidence:** recorded in the closure memory for 2026-07-21 as the shared root cause of the
  MKA-B / Zeitz-PT / Warneford long-span primary-beam under-sizing.
- **Expected behavior:** repair the section catalog's `max_span` data and re-run.
- **Files likely involved:** the AISC section catalog under `inputs/`; beam selection logic.
- **Acceptance test:** long-span primary beams select a section whose true permissible span
  covers the demand; the three affected cases move without any multiplier being introduced.
- **Classification:** **mechanical/catalog repair. Never an empirical factor.** It must not
  appear in any adjustment table with a numeric value, under any name.
- **Blocks calibration:** **NO** (independent repair), but it must land before residuals for
  those rows are interpreted.

## M2 — Catalog granularity gap: no thin-slab / short-span-beam family

- **Evidence:** UCSB `Sheet1!U11`/`U12` (Beam Concrete, Beam Rebar) are empty — EDCA produces
  no beam quantity at all for the beamed-PT remap, against reference values of 110.93 t and
  4.13 t. This is a coverage gap, not a prediction error.
- **Expected behavior:** either a catalog family that covers the case, or an explicit
  not-modelled state (see M3) so the gap is reported as coverage, never as accuracy.
- **Acceptance test:** UCSB beam rows are reported as coverage-gap, not as a residual.
- **Blocks calibration:** **NO**, but affects the effective evidence count.

## M3 — Not-modelled must be distinguishable from predicted-zero

- **Evidence:** authoritative `Hawkins!U5` is literal `0`; `U8`, `U14`, `U15`, `U16` are empty;
  `AO = =IFERROR(U-D,"")` and `AP = =IFERROR(AO/D,"")` therefore evaluate to `-D` and `-100%`.
  Five spurious `-100%` observations. Worse: authoritative `Zeitz!U14`/`V14` now carry a live
  formula evaluating to `0`, so `AP14 = -100%`, where the stale repo copy at least held the
  honest text `"not modeled - no PT case in zeitz_tool"`. That is **six** spurious `-100%` rows.
- **Expected behavior:** three distinct states — (i) EDCA predicted zero, (ii) EDCA did not
  model this component, (iii) reference has no value. Only (i) may produce a signed error.
- **Files likely involved:** output schema; scope engine; workbook generation if in scope.
- **Acceptance test:** zero rows in the baseline report `-100%` for a component EDCA does not
  model. The six known rows are reported as coverage-gap.
- **Blocks calibration:** **YES** — a `-100%` floor of six rows will bias any aggregate fit.

---

# 4. Mapping-engine requirements

Six unresolved transformations. Provisional proposals `PM-01`..`PM-06` are drafted in
`REFERENCE_BOUNDARY_MATRIX.csv` with `mapping_status = PROVISIONAL_NOT_APPROVED`. Each carries
`allocation_basis` drawn only from
`source_explicit | geometry_reconstruction | component_decomposition | assumption | unresolved`.
**No fitted fraction appears in any of them.**

| id | issue | allocation_basis | engine capability required |
|---|---|---|---|
| PM-01 | Zeitz per-bay vs per-level normalization; undocumented `/4400`; reference `D6 = =319/3` while `D10/D14/D18 = C/4` | `geometry_reconstruction` | a first-class "spatial subset" comparison basis (one bay of area A over N levels) alongside `per_level` and `total`; otherwise mark Zeitz unmappable |
| PM-02 | Warneford screed absorption — and it is **not** uniform: rows 20/42 have no reference screed line, rows 53/60 do (`C53 = C60 = 939 t/level`) | `component_decomposition` | per-row declaration that one reference line maps to the SUM of two EDCA components; refusal to emit a comparison when the mapping is absent |
| PM-03 | MKA PT slab bundles strand with concrete; `U39` uses concrete only, while sibling `U37` demonstrates the workbook can add a steel term | `component_decomposition` | many-to-one material mapping with per-term densities taken from EDCA output |
| PM-04 | Kumar `C52 = =(164.65+201.827)`, "Rebar, Rod, Light Sections" — the split is unattributed | `unresolved` | a PARTIALLY-IN-SCOPE state that emits a comparison-blocked flag instead of a number |
| PM-05 | Hawkins/Zeitz zero-vs-not-modelled (six rows) | `source_explicit` | the three-state distinction in M3; coverage-gap rows excluded from all error statistics |
| PM-06 | Punching-shear studs and structural-integrity reinforcement — no workbook states whether the reference slab-rebar figure includes them | `unresolved` | a declared scope-uncertainty attribute that does not change the number, propagates as an uncertainty band, and **blocks that row from factor fitting** |

PM-06 deserves emphasis: if the reference includes this steel and EDCA does not, every RC
slab-rebar residual is biased in the same direction by the same mechanism across cases — exactly
the shared bias that would be mistaken for a fittable factor.

- **Acceptance test for the set:** each of PM-01..PM-06 is either accepted with a declared
  `allocation_basis` and a source citation, or left unresolved and visibly blocking. No mapping
  silently defaults.
- **Blocks calibration:** **YES** for the rows each covers.

---

# 5. Non-blocking historical reconstruction

## H1 — The "weekend -2 ledger": no such artifact found

Searched the repo (`diagnostics/`, `calibration_specs/`, root markdown) and the project memory
directory for `ledger` and `weekend`. **No "weekend -2 ledger" exists.** The only related
artifacts are `diagnostics/warneford_production_repair_20260727/COLUMN_ROOT_CAUSE.md` and
`COLUMN_TRACE.csv`, which compare a pre-weekend output directory
(`outputs/final_summaries_6f2e913/warneford_6.6`) against a post-weekend one
(`outputs/summaries/warneford_6.6`) and conclude there is **no** material column regression —
the only differences are the intentionally corrected RC capacity metadata fields.

- **Request:** if a "-2 ledger" is expected to exist, say where; otherwise treat this as absent
  and closed.
- **Blocks calibration:** **NO. Explicitly non-blocking.**

---

# Not requested

No broad re-audit. No carbon work. No changes to ranking logic, carbon factors, secondary-beam
logic, column logic, catalogs, or protected outputs. No adjustment-factor implementation with a
numeric value — all eight candidates stay `blocked_pending_codex_baseline` or
`blocked_pending_scope_resolution`.

---

# ADDENDUM — 2026-07-28 (round 3, post secondary-framing closure gate review)

The secondary-framing closure at `diagnostics/secondary_framing_closure_20260728/` is **accepted
as a decision** but **rejected as implemented**. Two narrow defects remain. Physical
reconstruction is NOT reopened: `PHYSICAL_OUTPUT_INTEGRITY_SHA256.csv` verifies clean against all
9 referenced files, `AUTHORITATIVE_BASELINE.csv` signed errors reproduce
`COMPARABILITY_REGISTER.csv` exactly, and all 50 beam columns in the package's own
`current_outputs/` are byte-identical to the SHA-verified baseline for all three spans.

## R3-01 — The exclusion overlay reaches no real dataset, and bypassing it is silent
**Blocks calibration: YES (all families).**

1. `build_integrated_validation_metrics.py` globs `**/*component_reconciliation.csv`. Only two
   such files exist: `outputs/mka_C_revised_20260724/mka_design_c_component_reconciliation.csv`
   (`case_id = MKA_Design_C` only) and `outputs/validation_closure/validation_component_reconciliation.csv`
   (no `case_id` / `component` columns). **No Warneford reconciliation file exists**, so all 9
   rules match zero rows, hit `if not mask.any(): continue`, and the overlay is a no-op. The
   exclusion has never excluded anything.
2. The mapping is an **optional** 3rd CLI argument. The 2-argument form documented in the
   module's own docstring emits MAE, bias, median, ±10/±20 and pass/fail with **no exclusions**
   and exits 0.
3. With a mapping the script writes `<run_root>/integrated_observation_results.csv` — the same
   path `build_integrated_observation_results.py` writes **without** exclusions. Last writer wins.
4. `metric_eligible()` defaults missing eligibility columns to `True`, so an un-overlaid frame is
   treated as fully eligible.

**Requested (validation-only, no production change):** raise on any rule matching zero rows; make
the mapping argument mandatory; require an overlay-applied marker column before `metric_eligible()`
returns; write the annotated export to a distinct filename; produce the Warneford
`*_component_reconciliation.csv` files; add a test asserting 9/9 real-rule matches against the
real dataset.

## R3-02 — Three live artefacts still fit or publish factors on the excluded population
**Blocks calibration: YES.**

- `outputs/calibration_v1/final_observation_status_matrix.csv` marks **W19, W22, W47, W50, W67,
  W70** — six of the nine Category E rows — as `final_status = calibration_included`.
  `scripts/build_calibration_v1.py` fits `secondary_beam_steel_quantity_allowance` (expected 3.40)
  from exactly that set and never reads the exclusion mapping.
- `outputs/mass_validation_salvage_v2/mass_calibration_registry.csv` carries a published fitted
  `perimeter_framing_allowance = 3.4` (`secondary_beam / steel`, `calibration_rows = 6`,
  `held_out_rows = 0`) and `timber_connection_secondary_framing_allowance = 1.4`
  (`calibration_rows = 2`, `held_out_rows = 0`).
- `calibration_specs/secondary_beam_quantity_calibration_spec.json` records a fitted `3.02` whose
  `fitting_population` is verbatim the excluded six rows, with `in_band_after = 6`.
- `outputs/mass_validation_salvage_v2/mass_validation_summary.csv` publishes Warneford 77.6%
  in-band / MAE 9.44% including those calibrated rows; `mass_validation_row_results.csv` shows
  five of the six as `PASS`.

**Requested:** reclassify the six obs_ids to `excluded_noncomparable`; withdraw or mark superseded
the three fitted-factor artefacts and the pre-exclusion metric snapshots; make
`package_calibration_release.py` refuse to package a factor whose fitting population intersects
the exclusion mapping.

## R3-03 — Two secondary-framing rows with identical provenance were not excluded
**Blocks calibration: NO (advisory), but resolve before any timber factor.**

Cells `6.6x6.6!C58` and `6.6x9.0!C58` (label "Secondary beam", Glulam+CLT option) are hard-coded
literals with the same absent-precedent provenance as the nine excluded steel cells, yet remain
calibration-eligible and are the entire fitting population of the live `1.4` timber allowance.
Either exclude them on the same ground or state why their basis is disclosed and the steel ones'
is not.

## R3-04 — The stated exclusion reason is not supported by the source
**Blocks calibration: NO (documentation correctness).**

`VALIDATION_EXCLUSION_MAPPING.csv` says "Reference literal is an unresolved combined framing
package". The Warneford workbook itemises **`Primary steel beam`, `Secondary steel beam`,
`Columns` and `Metal Deck (ComFlor 60)` as separate lines in the same option block**, and Codex's
own `LENGTH_SECTION_PACKAGE_DECOMPOSITION.csv` shows that adding EDCA primary beams and deck
leaves a 0.20–1.67 Mkg residual — i.e. the literal is *not* that package. The defensible reason is
**undisclosed takeoff basis / unverifiable member ownership**, not combination. Please restate the
reason and consider renaming the class (`E_UNRESOLVED_COMBINED_PACKAGE` →
`E_UNDISCLOSED_TAKEOFF_BASIS`) before it propagates.

## R3-05 — Status-vocabulary fragmentation
**Blocks calibration: NO (advisory).**

Four parallel vocabularies now classify the same observations:
`validation_exclusions.py` (`excluded_boundary_mismatch`, `E_UNRESOLVED_COMBINED_PACKAGE`),
`calibration_v1_parameter_spec.json` (`calibration_included`, `included_after_boundary_transformation`,
`validation_only`, `excluded_noncomparable`), `mass_validation_row_results.csv`
(`Comparable` / `Calibration` / `Held-out validation` / `Reference unavailable`), and the closed
vocabulary enforced by `tests/test_observation_status_vocabulary.py` — which explicitly
**prohibits the substring "unresolved"** in a status, the very word the new class uses. There is
also no distinct label for `not_modeled`, `reference_zero`, `reference_blank`,
`zero_feasible_assembly`, `missing_output` or `failed_run` in the new overlay; only
`zero_feasible_assembly` is counted, and it is read from a column no producer writes.
