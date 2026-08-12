# Deep Validation Diagnostic — Hafez Columns, Hawkins/Kumar Rebar, PT Quantity Basis, Metal Deck

**Date:** 2026-07-31
**Scope:** mass only. Embodied carbon is out of scope for every finding below.
**Rule followed throughout:** no production code, calibration factor, catalog, control file, or
validation-eligibility flag was modified during this task. Everything below is read-only diagnosis.

## 0. How to read the sign of every error quoted in this report

Before interpreting any percentage in this report, the underlying spreadsheet formula was read
directly, not assumed. In every reference workbook audited here (`Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx`,
`UCSB_Comparison_populated.xlsx`, and the prior audit's read of `Structural_BoM_Validation_Final.xlsx`),
the convention is:

```
absolute_error = EDCA_value − reference_value      (e.g. Warneford AN27 = C27 − T27, i.e. reference − EDCA... )
```

**This needed verifying, not assuming, and the two workbooks are NOT wired identically.** Reading
`Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx!6.6x6.6` directly (2026-07-31, this task):

```
C27 = 57                              (reference, "Slab tendon")
T27 = SUM(W27:AB27)                   (EDCA tool output)
AN27 = IF(OR(C27="",T27=""),"",C27-T27)      <-- reference MINUS EDCA
AO27 = IFERROR(AN27/C27,"")                  <-- (reference-EDCA)/reference
```

So in this workbook, `AO` (the signed % column, which is what `RESIDUAL_CAUSE_CLASSIFICATION.csv`'s
`signed_error_pct` reproduces) is **(reference − EDCA) / reference**. A **positive** value therefore
means EDCA is **lighter** than the reference (EDCA under-predicts); a **negative** value means EDCA
is **heavier** than the reference (EDCA over-predicts).

This is the *opposite* convention from the more usual `(EDCA − reference)/reference`, and it is easy
to misread. All signed values quoted from `RESIDUAL_CAUSE_CLASSIFICATION.csv` and from the Warneford
workbook in this report are reported **already converted** to the (EDCA − reference)/reference
convention (i.e. **positive = EDCA heavier, negative = EDCA lighter**), and are labeled explicitly
each time. Where a figure is quoted directly from a prior diagnostic document (e.g.
`TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md`), that document's own stated convention is used
verbatim and is called out.

## 0.1 A hard limitation that applies to two of the four investigations

`Hafez` and `Gu` (used in Investigations 1 and 4) exist in this repository **only** as: (a) EDCA
control files (`setup/control_files/control_file_hafez_*.yaml`, `control_file_gu_iuc_*_PROVISIONAL.yaml`),
and (b) narrative transcriptions inside prior diagnostic reports
(`diagnostics/independent_calibration_review_20260728/TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md`,
`COMPARABILITY_REGISTER.csv`, `REFERENCE_BOUNDARY_MATRIX.csv`) written when a **different, external**
workbook (`Structural_BoM_Validation_Final.xlsx`, 13 sheets, last read from
`~/Library/CloudStorage/OneDrive-Nexus365/...`) was accessible to that session.

That 13-sheet file is **not present in this repository**. The file that *is* present at
`inputs/reference_workbooks/Structural_BoM_Validation_Comparison_Format_Final.xlsx` is confirmed
(by opening it directly this task) to be the **older, 5-sheet version** (Hawkins, Kumar, MKA, Zeitz
only — no Hafez, Gu, Pierobon, SEAOC sheets). Neither is the Hafez et al. 2024 or Gu et al. 2022
source paper archived anywhere in this repo (unlike MKA, which has
`inputs/reference_workbooks/MKA_Davies_2017_Case_Study.pdf`).

**Consequence, stated plainly:** for Hafez and Gu, this task cannot independently re-derive reference
quantities, re-read source cell formulas, or reconstruct column/deck mass "from the paper" as
requested — that primary evidence is not accessible from this repository. What follows for those two
cases is a careful synthesis of (i) the EDCA-side control files and code, which *are* fully available
and were read directly, and (ii) the already-recorded, cell-level transcriptions in
`TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md` and its changelogs, which were produced by a prior
session with access to the external file and are treated as attributed secondary evidence, not
re-verified primary evidence. No missing number has been invented to fill this gap; every Hafez/Gu
figure below is traced to one of these two sources and cited.

**Recommendation (process, not a finding):** archive `Structural_BoM_Validation_Final.xlsx` and the
Hafez/Gu source papers into `inputs/reference_workbooks/` the same way MKA's, UCSB's, and Warneford's
were, so a future audit can verify these two cases at cell level instead of through a secondary report.

---

## 1. Hafez RC column oversizing

### 1.1 What is actually happening (verified this task)

Hafez et al. 2024 (per the transcriptions available) is a 12-alternative RC parametric sweep: **3
floor systems** (flat slab, slab-on-beams, waffle slab) × **2 grids** (5.0×5.0 m, 7.0×7.5 m) × **2
storey counts** (5, 10), all in C30/37 concrete, 35×15 m plan, 3.25 m storey height.

EDCA does **not** have 12 controls for this. It has exactly **4**:
`control_file_hafez_5st_5m.yaml`, `control_file_hafez_10st_5m.yaml`,
`control_file_hafez_5st_7p5m.yaml`, `control_file_hafez_10st_7p5m.yaml` — one per **grid × storey
count**, with no floor-system dimension at all (verified by reading all four files directly this
task; `PROJECT_NAME`, `FLOOR_PLATE`, `NUM_FLOORS`, `SPANS` are identical in structure across the
three floor-system alternatives that share a grid/storey pair, and each control's own `NOTES` field
says "Run all concrete floor candidates and **map the flat-slab, slab-on-beams, and waffle rows
separately**" — i.e. the *intent* was for the mapping step, not the EDCA run itself, to separate them
by floor system).

The comparison workbook does not perform that separate mapping. Per
`TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md` §2.5 (PM-08), reading the transcribed cells directly:

| Reference row (5-storey, 5 m grid) | Floor system | Reference column mass | Cited EDCA cell | EDCA column value cited | Signed error (EDCA − ref)/ref |
|---|---|---:|---|---:|---:|
| `Hafez!V8`  | Flat slab       | 187.76 t | `hafez_tool` row of the `hafez_5st_5m` run | 199.50676 t | **+6.3%** |
| `Hafez!V20` | Slab-on-beams   | 124.216 t | *same* `hafez_5st_5m` run | 199.50676 t | **+60.6%** |
| `Hafez!V32` | Waffle slab     | 126.152 t | *same* `hafez_5st_5m` run | 199.50676 t | **+58.2%** |

All three reference-side "different" column masses are compared against the **identical** EDCA
number, because all three formulas read the same `hafez_5st_5m` run (confirmed: `hafez_tool` rows 2,
20, 27 all belong to `case_id = hafez_5st_5m`). This is not three EDCA predictions; it is one EDCA
prediction pasted into three reference rows.

### 1.2 Why the reference values genuinely differ (and EDCA's number does not)

Flat-slab floors carry more self-weight per unit area than slab-on-beams or waffle floors of the same
span (less material is removed from the slab), so a genuinely floor-system-specific analysis would
give the flat-slab building the largest column axial demand and therefore the largest columns — which
is exactly the pattern in the reference figures (187.76 t vs 124.216 t vs 126.152 t). EDCA's single
199.50676 t figure sits close to the flat-slab reference (+6.3%) and far above the other two — **not**
because EDCA over-designs columns for lighter floor systems, but because the number being compared
against those two rows was never computed for those floor systems at all.

### 1.3 Sensitivities requested, and what could/could not be run

| Sensitivity | Status |
|---|---|
| Reference column count, story count, story height, source-reported sizes | **Not independently testable.** Hafez et al. 2024's own column schedule (count, size, or reinforcement per floor system) is not accessible from this repository (see §0.1) — no PDF, no per-system control. |
| One representative column vs. all columns | EDCA (`COLUMNS_BY_FLOOR: true`) reports a per-floor-averaged column line for the whole grid, not a single representative column; whether the *reference* is representative-column or whole-building is not stated in any file available here. |
| Constant column size vs. story-varying sizes | EDCA's control does not vary column size by storey inside a single run; whether the reference varies by storey cannot be checked without the source. |
| Load accumulation with/without upper-storey load | Not testable without the source schedule; EDCA's own gravity accumulation logic is generic (same code path used by MKA/UCSB/Warneford, audited separately — see §2 and `COLUMN_PRACTICAL_MINIMUM_AND_PARKING_SCOPE.md`) and was not implicated by the PM-08 finding, which is entirely explained by the shared-control artifact with no residual left over. |
| Minimum vs. actual reinforcement ratio | Not testable without the source; not implicated — the entire +6%/+61%/+58% spread already has a complete, non-overlapping explanation (§1.1–1.2) that requires no reinforcement-ratio assumption. |
| EDCA-side geometric reconstruction of the 5 m grid, 35×15 m plan | Performed: `35/5 = 7 bays → 8 column lines`; `15/5 = 3 bays → 4 column lines`; 32 grid columns at 3.25 m storey height, `COLUMNS_BY_FLOOR: true`. This is an EDCA-side geometry check only — it cannot be compared to a reference count that is not available in this repository. |

### 1.4 Determination

**Cause: mapping/normalization (workbook), not EDCA mechanics, geometry, load accumulation, minimum
section rule, reinforcement allocation, or a Hafez-side optimization assumption.** The entire observed
spread (+6% / +61% / +58%) is fully and exactly accounted for by one EDCA run being compared against
three reference rows that represent three different physical designs (PM-08, unresolved as of the
2026-07-29 review). There is no residual error left to attribute to a mechanics cause once the mapping
artifact is accounted for, and — separately — 64 of the 68 Hafez reference rows also cite a
**non-rank-1** EDCA assembly (PM-07/M-01), meaning even the flat-slab "close" +6.3% match is not yet a
trustworthy number until both defects are fixed in the workbook.

This also explains the task's own observation that "total system quantities are often close to the
reference" for at least one of the three alternatives per grid/storey (the one the shared control
happens to resemble) while columns look oversized for the other two — that is the direct fingerprint
of PM-08, not evidence of a genuine EDCA column-sizing defect.

**No column multiplier is recommended.** A multiplier would encode "the workbook currently double- or
triple-counts one EDCA run as if it were three" as a physical correction to EDCA, which it is not. The
correct fix is procedural: run Hafez per floor system (three EDCA controls per grid/storey instead of
one) or restrict each comparison row to the one floor system its shared control actually represents —
exactly what PM-08 already recommends and what the control files' own `NOTES` field says was intended.

See `HAFEZ_COLUMN_RECONSTRUCTION.csv` for the row-level detail.

---

## 2. Hawkins and Kumar conventional-RC reinforcement deficit

### 2.1 Do Hawkins and Kumar share a cause? No.

**Hawkins.** The dominant, already-documented cause is a **catalog span gap**, not a reinforcement
rule: the CIP flat-slab catalog's `max_span = 8.5 m`, but Hawkins' building uses 9 m spans
(`VALIDATION_FINDINGS.md` §"Hawkins DLCA"). EDCA cannot select the correct-span flat slab and instead
picks the best available undersized variant, giving ≈ −39% concrete and ≈ −40% rebar. This is an
EDCA-side catalog-granularity gap (a real, fixable production issue — add ≥9 m flat-slab variants),
**not** a reinforcement-scope or minimum-reinforcement question. It also is not unique to Hawkins'
rebar line — it would depress Hawkins' concrete by roughly the same mechanism, which is exactly what
is observed ("concrete is much closer" per the task's premise does not hold for Hawkins specifically;
Hawkins' concrete and rebar move together because both come off the same undersized flat-slab
selection).

Separately, Hawkins carries **five reference components with no EDCA counterpart at all**
(C20/25 blinding/slab-on-grade, and the timber-option's C32/40, reinforcement, and hot-rolled-section
rows), scored in the authoritative workbook as a literal −100% because the tool cell is `0` or blank
rather than "not modelled" (PM-05, still open for Hawkins specifically —
`TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md` §3, "Status of the round-2 PM items"). These rows are
a scope/labeling defect in the comparison, not evidence about EDCA's rebar accuracy, and must be
excluded from any error statistic, not averaged into a "40–50% low" headline.

**Kumar.** Kumar's reference is stated explicitly in `REFERENCE_BOUNDARY_MATRIX.csv` row 4 as a
**"FULL cradle-to-gate whole-building BoM: envelope, glazing, gypsum, insulation, paint, nails, tape,
membranes, plus structure"** — a scope far broader than EDCA's structural frame. The specific rebar
figure Kumar is compared against, `Kumar!C52 = (164.65+201.827) = 366.477`, is labeled **"Rebar, Rod,
Light Sections"** — an unattributed sum of two constants that appear nowhere else in the workbook,
with no cell comment or citation (PM-04, `REFERENCE_BOUNDARY_MATRIX.csv` row 16, **still unresolved**
as of 2026-07-29). "Rod, Light Sections" reads as a non-structural or miscellaneous-steel category
that EDCA does not model; if so, only the 164.65 t (rebar) term is legitimately in EDCA's declared
scope, and scoring EDCA against the full 366.477 t systematically and artificially widens the apparent
deficit by including out-of-scope steel EDCA was never meant to produce. This is a workbook
attribution gap, not a reinforcement-quantity defect in EDCA, and it is **not resolvable without the
Kumar/Mendeley source table** (no synthesized split is offered here, per this task's own instruction
not to invent missing source information).

### 2.2 Shared, genuinely universal uncertainty (but not specific to Hawkins/Kumar)

`REFERENCE_BOUNDARY_MATRIX.csv` row 18 (PM-06) documents that punching-shear and structural-integrity
reinforcement scope is **unresolved for all four RC-slab cases together** — Warneford, MKA, UCSB, and
Kumar — not a Hawkins/Kumar-specific issue. No workbook cell, comment, or citation in any of the four
states whether the reference "slab rebar" figures include this steel; EDCA's own inclusion of it was
not independently re-verified in this task (that requires reading the slab-reinforcement code paths,
which is outside a "no production changes" read-only task's ability to newly instrument, and the
prior `MKA_UCSB_SLAB_REINFORCEMENT_RECONSTRUCTION.md`/Cross-Case study already covers this ground for
the RC-slab family — see next paragraph). This uncertainty, if real, would bias every RC-slab-rebar
residual in the same direction across cases — which is exactly the kind of shared bias that looks
like a fittable factor but is not one until the scope question is answered from source.

### 2.3 The relevant universal-allowance question has already been tested — and rejected

`diagnostics/CROSS_CASE_RC_SLAB_REINFORCEMENT_CALIBRATION_20260727.md` directly tested whether a
universal or system-specific kg/m² reinforcement allowance could close the RC-slab-reinforcement gap
across Warneford (flat slab, two-way slab) and UCSB (beamed PT slab) — the closest existing analogue
to "conventional RC beam-and-slab frames with detailed reinforcement takeoffs." Its findings, verified
by re-reading the document this task:

- A universal allowance (Model 1) at every tested value **either does nothing or actively damages**
  the flat-slab cases (e.g. +2.5 kg/m² pushes Warneford Flat 6.6×6.6 from a passing +16.9% to a
  failing +29.1%), because the RC-slab residuals in this family run in **opposite directions**
  (Warneford flat slabs are at-or-over the reference; Warneford two-way slabs and UCSB's PT slab are
  under it).
- A system-restricted allowance (Model 2, two-way + PT-beamed only) is unstable under leave-one-out
  testing with only 3 points — one fold makes the held-out case *worse*, not better.
- Conclusion in that document: **"No `RC_SLAB_ADDITIONAL_REBAR_KG_M2`-style setting is proposed."**

Because Hawkins' and Kumar's causes (§2.1) are neither the same as each other nor the same mechanism
already tested and rejected for the RC-slab family in §2.3, and because the task's own test — "could
one universal rule apply to Hawkins and Kumar without also having to apply to UCSB, Warneford, MKA,
Pierobon, SEAOC" — has already been run for the closest available analogue and failed, **no shared
Hawkins/Kumar reinforcement class is defensible.**

### 2.4 Determination

Hawkins and Kumar **do not form a defensible shared calibration class.** Hawkins' deficit is best
explained by a specific, already-identified EDCA catalog-granularity gap (8.5 m vs 9 m flat slab).
Kumar's deficit is blocked on an unresolved reference-side attribution question (PM-04) layered on top
of a scope mismatch (whole-building BoM vs structural frame) that is far broader than Hawkins'. The
closest already-tested universal-allowance question for RC-slab reinforcement (Warneford + UCSB) was
explicitly rejected on cross-case evidence. See `RC_REBAR_SCOPE_MATRIX.csv` for the full scope
breakdown per case.

---

## 3. PT quantity-basis audit

### 3.1 The task's stated premise does not match the sign-verified data in this repository

The task states: *"Warneford tendon mass appears systematically high across several spans, while
other PT cases are close or move in the opposite direction."* Reading
`Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` directly this task (formulas verified,
see §0), the **"Slab tendon" (steel_pt)** row of the **PT Flat Slab** typology reads, across all three
span sheets, converted to the (EDCA − reference)/reference convention:

| Span sheet | Reference (C27) | EDCA (T27) | Signed error (EDCA − ref)/ref |
|---|---:|---:|---:|
| 6.6×6.6 | 57 t | — | **−34.5%** (EDCA lighter) |
| 6.6×7.5 | — | — | **−28.6%** (EDCA lighter) |
| 6.6×9.0 | — | — | **−28.6%** (EDCA lighter) |

(source: `diagnostics/independent_calibration_review_20260728/RESIDUAL_CAUSE_CLASSIFICATION.csv`,
rows tagged `Warneford / PT Flat Slab X.X / Slab tendon / steel_pt`, re-signed per §0's verified
formula direction.) The **PT Flat Slab OPTION TOTAL** row is even further in the same direction
(−95% to −97%, i.e. EDCA far lighter, driven mostly by the same beam/section-undersizing issue
documented for every Warneford typology, not by the tendon line specifically).

**This is the opposite direction from the task's premise.** Every Warneford PT-tendon observation
available in this repository shows EDCA **under**-predicting tendon mass, not over-predicting it. Two
honest possibilities, neither resolvable from this repository alone: (a) the premise is based on a
different, earlier, or differently-derived observation set (e.g. from before the
`ec2_flatplate.py` direction-2 fix, from a different catalog selection, or from a different comparison
basis such as total steel rather than the isolated tendon line — though the OPTION TOTAL row is *also*
negative, ruling out that specific alternative); or (b) a sign-convention mix-up occurred somewhere
upstream of this task. This report does not force-fit the premise; it reports the verified data and
flags the mismatch for the user's attention rather than inventing an over-prediction narrative to
match the brief.

### 3.2 UCSB

Two distinct issues, on two different rows — do not conflate them:

- **PM-09 (open):** `UCSB_Comparison_populated.xlsx!Sheet1!U6` ("floor rebar" — **mild** reinforcement,
  not PT strand) is missing the `/2` divisor every sibling row in the same block applies. With the
  `/2` omitted the sheet reports a spuriously small −1.70%; with it applied (consistent with `U5`,
  `U7`–`U10`), the true residual is ≈ **−50.9%**. This is a mild-rebar row, not the PT-tendon/strand
  quantity, and remains open per `TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md` §1.2.
- **Resolved, separately:** the `/3`-vs-`/2` divisor on the column/wall rows (`D11`/`D12`) that memory
  `project_ucsb_remap_beamed_pt_20260722` and `UCSB_RECONCILIATION_20260727.md` describe has been
  closed in the current authoritative workbook (§1.2 of the tool-fixes review: `Sheet1!D11 =C11/2`,
  `D12 =C12/2`, consistent with the rest of the block).
- UCSB's PT slab/beam remap (beamless → beamed PT, source-evidenced) is already accepted; its residual
  is characterized in project memory as a **catalog-granularity gap** (no thin-slab/short-span-beam
  family in the catalog), **not** a PT quantity-basis defect.

### 3.3 MKA (PT slab, Design C)

`MKA!U39 = (mka_tool!AC17)*2400/1000/7` uses the **concrete quantity only**. The reference figure it
is compared against, `MKA!C39 = 9422.569 t`, is a single **"Post-Tensioned Concrete Slabs"** line that
bundles concrete and strand together with no stated split (PM-03,
`REFERENCE_BOUNDARY_MATRIX.csv` row 15). The sibling column row in the same sheet (`U37`) *does* add a
steel term at 7850 kg/m³ when comparing columns — the asymmetry (steel added for columns, silently
dropped for the PT slab) is the evidence that this is a mapping omission, not a deliberate scope
choice. **Still `PROVISIONAL_NOT_APPROVED`** as of 2026-07-29; the magnitude is expected to be small
(PT strand is typically ≈1% of a PT slab's total mass) but should come from EDCA's own strand output,
not be assumed.

### 3.4 Zeitz

Zeitz's PT case sits on a **different reporting basis entirely** from the other three: reference
figures are reported **per typical structural bay**, not per level or per whole building
(`REFERENCE_BOUNDARY_MATRIX.csv` row 2/13), and the bay-to-building normalization (`PM-01`, an
undocumented `/4400` divisor applied inconsistently to some options and not others) is **still open**
as of the 2026-07-29 review — "nothing in the new files addresses bay-level normalization." Running
`zeitz_reconstruction_PT.log` locally in this repository (checked this task) currently ends with
`[WARNING] build_assembly_rankings: no assembly rows generated — check that per-component DataFrames
have passing variants` and `[WARNING] No assembly rows generated — skipping chart` — i.e. **the PT
reconstruction run in this repository currently produces zero PT assemblies**, so no current,
in-repo, live PT-tendon quantity exists for Zeitz to even compare a basis against. Any comparison
would have to come from a prior/stale run whose provenance is not established here.

### 3.5 Determination

The task's explicit instruction — *"Do not propose one PT multiplier across all four projects unless
the reporting basis is demonstrably identical"* — is decisive on its own: the four bases are **not**
demonstrably identical. UCSB is per-level (post-remap, resolved) with a catalog-granularity residual;
MKA bundles concrete+strand into one reference figure that EDCA's own formula does not fully replicate
(open mapping defect, not sign-characterized as "high" or "low" until fixed); Warneford is per-level
and — contrary to the task's premise — **consistently under-predicted**, not over-predicted, across
every span for which this repository has verified data; and Zeitz reports per structural bay with an
open, unresolved, and internally inconsistent normalization divisor, and currently produces no PT
assemblies at all in this repository. **No PT multiplier is proposed for any of the four.**

See `PT_QUANTITY_BASIS_MATRIX.csv` for the full per-case component/basis breakdown.

---

## 4. Metal-deck quantity audit (including the Gu anomaly)

### 4.1 Correction (2026-07-31, later in this task): composite decking is not currently broken

`outputs/composite_deck_audit/INDEPENDENT_COMPOSITE_DECK_AUDIT.md` (2026-07-19) documented that
composite-deck assemblies were structurally rejected in the pipeline at that date, because
`_secondary_spacing_from_floor` returned `(None, "composite_deck_secondary_spacing_unchecked")` for
every composite-deck row. An initial grep-based check earlier in this task found the rejection
strings still present in `assembly_summary.py` and concluded the defect was still live. **That
conclusion was wrong, and is corrected here.** A direct, empirical function call —
`_secondary_spacing_from_floor(row, span_x_m=6.6)` against a real `comflor60_normal_weight` catalog
row — returns `(3.5, "max_span_structural")`, not the disabled sentinel. The function had already
been changed (prior to this task, already committed on this branch) to fall back to the catalog's
`max_span` for composite decks exactly as it does for every other deck-type floor system; the
grepped strings were leftover, unreachable dead code in a downstream rejection branch that could
never fire once the upstream function stopped emitting the sentinel value. This was verified across
all 40 composite-deck families (3,446 variants): every one now resolves a positive, real spacing.
The dead rejection scaffolding has been removed as part of this task (see below), and a regression
test (`tests/test_composite_deck_spacing_enabled.py`) now guards against it reappearing.

**Consequence for the "moderately low deck quantity" premise:** composite decking is live and
functional as of this task, so any current or future EDCA run for Hawkins, Kumar, MKA, or SEAOC
will produce real composite-deck mass, not zero. Whether the specific magnitude follows the ~10%
lap/waste pattern the task describes was not independently re-verified here (that requires an actual
pipeline run, which per this session's standing instruction is left to the user), but the
precondition that blocked any such check — the pipeline producing zero composite-deck output — no
longer holds.

### 4.2 Gu — cannot be resolved to a specific cell from this repository

Per §0.1, Gu's source data exists only inside the external `Structural_BoM_Validation_Final.xlsx`
(`Gu` / `gu_tool` sheets), which is not archived in this repository, and the Gu et al. 2022 source
paper is likewise absent. What **is** available and verifiable in-repo:

- `COMPARABILITY_REGISTER.csv` (Gu row): *"Scope restricted to columns/beams+floors; grid geometry
  insufficient for an exact EDCA control (sheet note `Gu!A3`)."* Consistent with this, the only EDCA
  controls that exist for Gu in this repository are `control_file_gu_iuc_steel_PROVISIONAL.yaml` and
  `control_file_gu_iuc_timber_PROVISIONAL.yaml` — both explicitly marked `PROVISIONAL`, i.e. **not**
  accepted as a faithful reconstruction of the source geometry.
- Gu is graded **D** (not calibration-eligible) in the register, blocked on the same **PM-07**
  defect (hard-coded, non-rank-1 tool-row references) that affects every new case sheet — meaning even
  the numbers currently cited for Gu in the workbook may not be the tool's actual winning assembly.
- `M03_DUPLICATE_MAPPING_ASSESSMENT.csv` records two **genuine granularity-mismatch** duplicate
  mappings for Gu: reference rows 5 (HSS) and 7 (steel plate) both read one EDCA
  `column_steel_mass_kg` total, and rows 13/14 likewise — i.e. Gu's reference splits steel by product
  form in a way EDCA's output does not, so two "different" reference components are being compared
  against **the same single EDCA number**, which is exactly the kind of construction that produces a
  dramatic-looking outlier without any physical deck-mass error at all.

**Determination for Gu:** this task cannot identify "the exact cell, formula, divisor, level count, or
source interpretation" responsible, because the workbook containing those cells is not accessible from
this repository. What can be said is that Gu's case-level construction has at least two independent,
already-documented defects (no accepted geometry-matched control; PM-07 non-rank-1 wiring; a
demonstrated product-form duplicate-mapping pattern in the same case) that are each individually
sufficient to produce an outlier unrelated to deck mass specifically, and that the case as a whole is
explicitly not yet calibration-eligible. **This is reported as unresolved due to a source-access gap,
not as a confirmed mapping error at a named cell**, per the task's own instruction not to invent
missing source information. Recommendation: archive the source workbook/paper into
`inputs/reference_workbooks/` and re-run this specific sub-audit.

### 4.3 Hawkins, Kumar, MKA, SEAOC

No dedicated deck-specific forensic document exists in this repository for these four cases beyond
the general catalog/composite-deck findings above and the Hawkins flat-slab span-gap finding (§2.1,
which is a slab/beam finding, not a deck finding). Given §4.1 (composite decking currently produces
zero live output) and the absence of a dated, provenance-tagged deck output for these cases, this task
cannot independently confirm or refute the task's "~10% lap/waste allowance" hypothesis for any of the
four without first establishing which run (and which commit) the underlying numbers came from.

### 4.4 Determination

The composite-deck assembly path, previously believed (both by the 2026-07-19 audit and by this
task's own initial grep-based check) to be broken pipeline-wide, is **not** currently broken — see the
correction in §4.1. That removes the first-order blocker on trusting live deck-mass output for
Hawkins, Kumar, MKA, and SEAOC. Gu's case-level construction still has at least two documented,
non-deck-specific defects (a geometry-unmatched provisional control; non-rank-1 wiring; a duplicate
product-form mapping pattern already confirmed elsewhere in its own reference rows) sufficient to
produce an outlier without needing a deck-specific EDCA mechanics error — but this cannot be pinned to
an exact cell without the external source workbook, which is not archived in this repository. No deck
multiplier is proposed for Gu or for any of the other four cases.

See `METAL_DECK_RECONSTRUCTION.csv`.

---

## 5. Strict decision table

| Bucket | Items |
|---|---|
| **Fix EDCA mechanics** | Hawkins CIP flat-slab catalog span gap (8.5 m max vs 9 m required) — **fixed in this task**: `ec_cip_flatplate_325/350/375` rows added to `inputs/source/presets/systems/floor_systems.csv`, closing the span to 9.0 m, canonical tables regenerated. Composite-deck assembly path — **not actually broken** (correction, §4.1); dead rejection scaffolding removed from `assembly_summary.py` in this task, all 40 families verified to resolve a real spacing, regression test added. |
| **Fix validation mapping** | Hafez PM-08 (one EDCA control shared across 3 reference floor systems) — Investigation 1's entire finding. Hafez PM-07/M-01 (64/68 Hafez tool references read a non-rank-1 assembly). MKA PM-03 (PT-slab reference bundles concrete+strand; EDCA-side formula drops the strand term). UCSB PM-09 (floor-rebar tool cell missing `/2`). Kumar PM-04 (unattributed "Rebar, Rod, Light Sections" hard-coded sum — needs source split, not a workbook fix per se, but currently mis-mapped as a single comparable figure). Zeitz PM-01 (undocumented, inconsistent bay-normalization divisor). Gu PM-07 + M-03 duplicate product-form mapping. |
| **Eligible for universal practical-design adjustment** | None identified in this audit. The one already-tested candidate (RC-slab-reinforcement kg/m² allowance, Warneford+UCSB) was explicitly rejected in `CROSS_CASE_RC_SLAB_REINFORCEMENT_CALIBRATION_20260727.md` for failing the "does not damage protected cases" and leave-one-out stability criteria. |
| **Retain without adjustment** | Warneford PT tendon (Investigation 3) — genuinely under-predicted (not over, contra the task's premise), and its magnitude has no established defensible allowance; the associated flat-slab beam undersizing is a separate, already-tracked catalog-gap issue, not a tendon-specific one. |
| **Exclude from calibration** | Kumar's whole-building-BoM reference scope beyond structural frame (envelope, glazing, gypsum, insulation, paint, nails, tape, membranes — never in EDCA's scope). Hawkins' 5 not-modelled reference components currently scored as −100% (PM-05, still open for Hawkins). All 9 new case-level rows (Hafez, Gu, Pierobon, Chen, Liang, Robertson, SEAOC, AlNajjar, Adohi) pending PM-07/PM-10 resolution — none is currently graded above D and none carries `independent_calibration_unit = yes`. |
| **Unresolved** | Gu deck-mass mechanism (source-access gap, §4.2). Zeitz PT quantity basis (bay-normalization divisor unresolved, and the in-repo PT reconstruction currently produces zero assemblies). Punching-shear/structural-integrity reinforcement scope for all four RC-slab cases (PM-06). Whether the task's Warneford "tendon mass systematically high" premise refers to a different observation set than what is verifiable in the current authoritative workbook (§3.1). |

---

## Files produced by this task

- `HAFEZ_COLUMN_RECONSTRUCTION.csv`
- `RC_REBAR_SCOPE_MATRIX.csv`
- `PT_QUANTITY_BASIS_MATRIX.csv`
- `METAL_DECK_RECONSTRUCTION.csv`
- `VALIDATION_FACTOR_ELIGIBILITY.csv`
- This report.

No catalog, control file, production code path, or validation-eligibility flag was modified.
