# Tool Fixes and Methodology Review — 2026-07-29

Independent audit round 3. Scope: **mass only** (carbon out of scope for every decision below).

Inputs read fresh this round (read-only):

| File | mtime | Status |
|---|---|---|
| `Structural_BoM_Validation_Final.xlsx` | 2026-07-29 10:26 | **New authoritative BoM file.** Supersedes `Structural_BoM_Validation_Comparison_Format_Final.xlsx` (2026-07-27 11:06) |
| `UCSB_Comparison_populated.xlsx` | 2026-07-28 16:37 | Updated since round 2 |
| `Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` | 2026-07-29 10:29 | Updated since round 2 |

All three live in
`~/Library/CloudStorage/OneDrive-Nexus365/Benjamin Salop - MSc Materials/Reports and Presentations/Tool Documentation and Validation/`.

---

## 1. What changed in the three workbooks since round 2

### 1.1 `Structural_BoM_Validation_Final.xlsx` — 9 new case studies confirmed

Sheet inventory confirms the brief. The old file had 5 comparison sheets (Hawkins, Kumar, MKA,
Zeitz, Hafez) + 5 `*_tool` sheets. The new file has **13 comparison sheets + 13 `*_tool` sheets +
`Validation_Index`**:

| New sheet | Tool sheet | Reference rows | Source |
|---|---|---|---|
| `Gu` | `gu_tool` (10 data rows) | 14 | Gu et al. 2022, Tables 3–4 |
| `Pierobon` | `pierobon_tool` (36) | 17 | Pierobon/Ganguly 2019 |
| `Chen` | `chen_tool` (41) | 12 | Chen et al. 2026, Table 1 |
| `Liang` | `liang_tool` (36) | 23 | Liang et al. 2020, Table 1 |
| `Robertson` | `robertson_tool` (34) | 22 | Robertson et al. 2012, Table 3 |
| `SEAOC` | `seaoc_tool` (12) | 18 | SEAOC 2015 CS-1 / CS-5 / CS-8 |
| `AlNajjar` | `alnajjar_tool` (3) | 5 | Al-Najjar & Dodoo 2023 |
| `Hafez` | `hafez_tool` (112) | 68 | Hafez et al. 2024 supp. Table ST-1 |
| `Adohi` | `adohi_tool` (10) | 2 | Hemmati 2024, Adohi Hall |

`Hafez` also grew from 54 rows (old file) to 82 rows — it now carries all 12 C30/37 alternatives
(3 floor systems × 2 grids × 2 storey counts), and `hafez_tool` is populated where it was empty
(1×1) in the old file.

`Validation_Index` states the intended convention explicitly:
> "Main sheet links to rank=1 row for each case_id."

That convention is **not** what the formulas do — see defect M-01 below.

### 1.2 `UCSB_Comparison_populated.xlsx` — two round-2 items closed, one still open

**Closed — the `/3` vs `/2` divisor.** Round 2 recorded `D11`/`D12` as dividing by 3 in a
2-level building (dormant risk). Current file:

```
Sheet1!D11  =C11/2      Sheet1!D12  =C12/2
```

Consistent with `D5..D10`. Resolved.

**Closed — spurious −100% rows.** The comparison formulas are now guarded:

```
Sheet1!AO3  =IF(OR(D3="",U3=""),"",U3-D3)
Sheet1!AP3  =IF(OR(D3="",U3=""),"",(U3-D3)/D3)
```

Rows 3, 4, 11–16 (foundation, beams, roof/bridge steel) now return `""` instead of `−1`.
This is the correct treatment of "not modelled" vs "modelled as zero".

**STILL OPEN — the missing `/2` on floor rebar.** Every tool cell in the block divides by 2
except one:

```
U5  =UCSB_tool!AC17*2400/1000/2      (floor concrete)
U6  =UCSB_tool!AE17*7850/1000        (floor rebar)   <-- NO /2
U7  =UCSB_tool!CC17*2400/1000/2      (wall concrete)
U8  =UCSB_tool!CE17*7850/1000/2      (wall rebar)
U9  =UCSB_tool!BP17*2400/1000/2      (column concrete)
U10 =UCSB_tool!BR17*7850/1000/2      (column rebar)
```

With the `/2` omitted the sheet reports **−1.70%** (`AP6 = -0.017006`) for floor rebar. Applying
the `/2` for consistency gives ≈ **−50.9%**. This is the identical mechanism recorded in commit
`64a3812` ("Trace UCSB −1.70% claim to a missing /2 in the authoritative workbook") and it has
**not** been corrected in the current file. It is also consistent with the project-memory finding
that UCSB floor rebar is genuinely out of band (previously measured ≈ −76%), not within ±2%.

Logged as **PM-09** in `REFERENCE_BOUNDARY_MATRIX.csv`.

### 1.3 `Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx` — round-2 defect closed

**Closed — `6.6x6.6!AN40` missing `-T42`.** Round 2 recorded this. Current file:

```
6.6x6.6!AN40  =IF(OR(C40="",T40=""),"",C40-T40-T42)
6.6x6.6!AN18  =IF(OR(C18="",T18=""),"",C18-T18-T20)
```

The screed-absorption subtraction is present and consistent across both hollowcore and waffle
sections. This is the transformation that **PM-02** proposed; its status is updated to
`RESOLVED_IMPLEMENTED_IN_AUTHORITATIVE_WORKBOOK_20260729`.

**Also improved.** The same `IF(OR(...="",...=""),"",...)` guard used in UCSB is now applied
throughout `AN`/`AO`, so Warneford no longer emits spurious −100% rows either.

**Checked and cleared (not a defect).** `AN16 = SUM(AN18:AN22)` skips row 17 — row 17 is the note
row "Assumed in Granville calculation file", not a component. Correct.

**Noted, out of scope.** The `AP` (Carbon Contrast) SUM ranges are systematically shorter than the
matching `AN` (Weight Contrast) ranges — e.g. `AN39 =SUM(AN40:AN46)` vs `AP39 =SUM(AP40:AP43)`,
in all 8 sections of all 3 sheets. Weight columns are correct. Carbon is out of scope; recorded
here only so it is not rediscovered.

---

## 2. Tool defects

### 2.1 FIXED — NaN-truthiness misclassification in `variant_selector._is_rc_column_variant`

This is the **same defect family** as the RC-column misclassification fixed earlier this session in
`run_edca.py` and `assembly_summary.py`, and it was present in code added during this session.

**File:** `edca_code/scripts/core/variant_selector.py`

**Before:**
```python
def _is_rc_column_variant(v: SystemVariant) -> bool:
    props = v.properties
    material = str(props.get("material_family") or v.material_family or "").strip().lower()
    concrete = str(props.get("material_concrete_id") or v.material_refs.get("material_concrete_id") or "").strip()
    rebar = str(props.get("material_rebar_id") or v.material_refs.get("material_rebar_id") or "").strip()
    return bool(rebar and (concrete or material == "concrete"))
```

**Mechanism.** `repositories.py:197` builds every variant as `properties=dict(row)` where `row`
comes from `pd.read_csv(...).to_dict(orient="records")` (`repositories.py:435`), so a missing
catalog id arrives as `float('nan')`, not `None`. `float('nan')` is truthy, so
`nan or ""` returns `nan`, `str(nan)` returns the **non-empty** string `"nan"`, and both `concrete`
and `rebar` test as present. `material_refs` is always `{}` (`repositories.py:196`), so there is no
second chance. Result: **every** column variant is classified RC.

**Measured before/after** against the real catalog (`inputs/canonical/column_variants.csv`, 3634 rows):

```
column variants:            3634
classified RC BEFORE fix:   3634      <-- 100%
classified RC AFTER  fix:    549      <-- rows that genuinely carry a rebar id
```

**Consequence had it been live.** `_is_rc_column_variant` gates two things:
`_ok_column_capacity_or_storeys` (line 201) short-circuits to the storey proxy, so the real axial
demand check is skipped for all 3085 steel/timber variants; and the sort key (line 155) collapses
to `inf` for every variant, destroying the lightest-adequate ordering that the `[:20]` cap relies
on. That is structurally the same failure as the Warneford column under-report.

**After:**
```python
def _clean_id_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    return str(value).strip()

def _first_id(*values: Any) -> str: ...

def _is_rc_column_variant(v: SystemVariant) -> bool:
    props = v.properties
    material = _first_id(props.get("material_family"), v.material_family).lower()
    concrete = _first_id(props.get("material_concrete_id"), v.material_refs.get("material_concrete_id"))
    rebar    = _first_id(props.get("material_rebar_id"),    v.material_refs.get("material_rebar_id"))
    return bool(rebar and (concrete or material == "concrete"))
```

**Verification.** Before/after counts above; `py_compile` clean;
`import edca_code.scripts.run_edca, ...core.catalog_evaluator, ...core.run_edca` all succeed.

**HONEST LIMITATION — this fix does not move any validation number.** I built the import graph
from the live entry point (`edca_code/scripts/run_edca.py`, the module used by the run commands in
`VALIDATION_FINDINGS.md:137`). It reaches 30 modules; `variant_selector` and `catalog_evaluator`
are **not** among them — they are reachable only from the separate `edca_code/scripts/core/run_edca.py`
engine. No case re-run was performed because there is nothing for it to demonstrate. I am stating
this explicitly because the round-2 gate review (`FINAL_SECONDARY_CLOSURE_AND_READINESS_REVIEW.md`)
found that a previous change was reported as effective when its mechanism never reached a live
path. This is a latent-trap removal, not a validation improvement.

### 2.2 Verified still holding — the two fixes from earlier this session

`outputs/summaries/zeitz_mass_timber/summary_assemblies_ranked_mass.csv` (2026-07-29 00:45),
rank = 1:

```
timber_mass_kg          1,183,413
column_timber_mass_kg      31,806
steel_mass_kg                   0
concrete_mass_kg                0
```

Genuine all-timber assembly including timber columns. The mass-timber hard-fail is gone and the
773-row `timber_volume` completion is holding.

Catalog re-scan confirms the volume-completion family is closed:

| Catalog | rows | rows with ALL volume/mass fields null |
|---|---|---|
| `beam_systems` / `beam_variants` | 14198 | 0 |
| `column_systems` / `column_variants` | 3634 | 0 |
| `floor_systems` / `floor_variants` | 23216 | 0 |

### 2.3 FLAGGED, NOT FIXED — 403 timber floor rows carry no timber volume

**Evidence.** In `inputs/canonical/floor_systems.csv`, 403 rows have
`material_family = 'timber'` and `material_timber_id` populated, but `timber_volume` is null. The
only volume they carry is `screed_volume = 0.19685 ft³` — the universal 60 mm concrete topping.

| `floor_type` | rows | derivable in-catalog? |
|---|---|---|
| `i_joist_floor` (Boise Cascade BCI) | 285 | **No** — `slab_depth`/`overall_depth` both null; the row note says "Depth not reliably captured from PDF table extraction". I-joist volume additionally needs flange/web dimensions that are not in the catalog at all. |
| `lvl_joist_floor` (Roseburg RigidLam) | 112 | **Possibly** — `slab_depth = 0.79167 ft` = 9.5 in matches the `1p5x9p5` token in `floor_system_id`, and spacing is in the same id (`oc12`/`oc16`/`oc19p2`/`oc24`). Volume per unit floor area = joist width × depth ÷ spacing. But the **width** exists only inside the id string, not as a field. |
| `clt_floor` (Kalesnikoff, cropped table) | 6 | **No** — note says "Product name/thickness not visible in cropped screenshot". |

**Why this is worse than an exclusion.** The zero-volume guard is component-scoped:

```python
# edca_code/scripts/run_edca.py:3554
if component == "beam":
    ...
    d["pass_has_volume"] = _any_positive
```

with the rationale at line 3552–3553: *"They pass all structural checks (max_span=NaN) and produce
zero carbon, so they always 'win' the optimizer. Exclude them."* Floors and columns get **no such
check**. A floor row here has `screed_volume > 0`, so any total-volume test passes; it would be
selected and reported as a timber floor contributing **only the concrete topping and zero timber**
— a silent under-mass rather than a `no_volume_data` rejection.

**Why I did not fix it.**
1. **Not currently realised.** I scanned every `winners_codechecked.csv` and
   `summary_assemblies_ranked_mass.csv` under `outputs/` (and the top-300 ranks of all 44
   `outputs/summaries_old/*` case runs) for these 403 `floor_system_id`s: **0 hits**. The exposure
   is latent, not active.
2. Deriving the 112 LVL rows requires parsing section width out of the id string — a step beyond
   the "fields already present" bar that the 773-row fix met, and it would leave 291 rows
   (I-joist + CLT) still broken.
3. Extending `pass_has_volume` to floors/columns is a selection-filter change; per the brief I am
   recording it as a recommendation rather than applying it.

**Recommendations, in priority order.**
- **(a)** Extend the `pass_has_volume` guard to floor and column components, testing the volume of
  the row's own declared `material_family`. Blast radius is measurably small: 403 of 23216 floor
  rows and 0 column rows fail this test today.
- **(b)** Source joist section geometry for the 285 Boise BCI rows and CLT thickness for the 6
  Kalesnikoff rows from the manufacturer literature (external data — do not synthesise).
- **(c)** Optionally back-fill the 112 Roseburg LVL rows from the id tokens, but only alongside (a),
  and only with the derivation recorded in the row note.

### 2.4 Searched and cleared — no other live-path instances of either defect family

- **NaN truthiness.** Grepped all 30 live-path modules for `... or ""` / `... or 0` on
  catalog/row values. The surviving instances (`assembly_summary.py:190, 231, 273, 326, 359-360`;
  `run_edca.py:191, 273, 341, 2075, 2612`) all feed the result straight into an equality or
  set-membership test (`== "imperial"`, `in {"mm", ...}`, `"aci_" in ...`). A NaN there produces the
  literal `"nan"`, which matches nothing and falls through to the intended default. Benign.
  The `_clean_id_str` helper is correctly used at every site where the result is tested for
  emptiness (`run_edca.py:167-189, 297-311`; `assembly_summary.py:288-309, 2478-2536`).
- **`_as_float(...) or float("inf")`** at `variant_selector.py:122, 156`: `_as_float` already drops
  NaN to `None` (line 279), so this only mis-sorts a variant whose capacity is exactly `0.0` — which
  should sort last anyway. Not a defect; left alone.
- **Missing derived volume/mass.** Zero rows in any of the 6 catalogs are missing *all* volume
  fields. The only material/volume inconsistency anywhere is the 403 rows in §2.3.

### 2.5 Checked and cleared — the "EDCA column mass is insensitive to floor system" signal

`Hafez!V8`, `V20` and `V32` (columns, 5-storey, 5 m grid, for flat slab / slab-on-beams / waffle)
all evaluate to the identical **199.50676 t** against three different reference values (187.76 /
124.216 / 126.152 t → +6% / +61% / +58%). This looked like a tool defect — column demand ignoring
floor self-weight. It is not. All three formulas read rows of the **same** `hafez_5st_5m` EDCA run
(`hafez_tool` rows 2, 20, 27). It is a workbook mapping artefact. Logged as **PM-08**.

---

## 3. Methodological issues

### M-01 (NEW, CRITICAL) — hard-coded tool row references bypass the stated rank=1 convention

`Validation_Index` says the sheets link to the rank=1 row. Most formulas do this properly via
`INDEX(...MATCH(1,(A=case_id)*(D=1),0))`. But **245 direct cell references** of the form
`<case>_tool!<COL><ROW>` are also present, and **141 of them (58%) point at a row whose `rank` is
not 1**.

Distribution: Hafez 64, Pierobon 14, Liang 14, SEAOC 8, Robertson 4, MKA 3, Kumar 2, Hawkins 1,
Zeitz 1 (counted per reference occurrence).

Worked example, `Hafez` flat slab, 5 storeys, 5 m grid, story-slab concrete + rebar:

| Source | `hafez_tool` row | rank | tool total | vs reference 1165.75 t |
|---|---|---|---|---|
| **What the workbook cites** (`Hafez!V6`) | 2 | **11** | 1463.7 t | **+25.6%** |
| **Actual rank=1 winner** | 26 | 1 | 1288.2 t | **+10.5%** |
| rank 3 | 19 | 3 | 1019.6 t | −12.5% |

The cited deviation is both wrong and, in this case, worse than the tool's real prediction. The
sign of the error is not predictable, so this cannot be treated as a conservative bias.

**Effect on any headline.** A naive "% in band" over
`Structural_BoM_Validation_Final.xlsx` is not a statement about EDCA. 58% of directly-referenced
observations measure an arbitrary non-winning assembly. Logged as **PM-07**.

### M-02 (NEW, HIGH) — workbook-side assumptions presented as tool output

Some "tool" cells contain no tool output at all:

```
Pierobon!V11  =(pierobon_tool!AF28)/1000*0.03      "Floor reinforcement"
Pierobon!V18  =pierobon_tool!AF37/1000*0.03        "Floor reinforcement"
Liang!V8      =liang_tool!AF34/1000*0.03           "Floor rebar"
```

These are a flat 3%-of-concrete-mass assumption applied by the spreadsheet. EDCA computes floor
rebar directly; substituting a hand assumption and then scoring EDCA against it measures the
assumption, not the tool. These three rows must be removed or relabelled before any calibration use.

### M-03 (NEW, HIGH) — many-to-one formula mappings

Distinct reference components share one tool formula, so several rows are not independent
observations:

| Sheet | Rows | Shared target |
|---|---|---|
| `AlNajjar` | r6, r7, r8, r9 (concrete, steel, reinforcement, TOTAL) | the same whole-assembly `CZ` total |
| `SEAOC` | r17 (superstructure concrete), r18 (superstructure reinforcement) | the same whole-assembly `CZ` total |
| `Liang` | r15 (CMU) = r16 (TOTAL); r26 = r27 | the same whole-assembly `CZ` total |
| `Robertson` | r10 (shear walls/cores) = r11 (load-bearing walls); r21 = r22 | `CB` |
| `Gu` | r5 (HSS) = r7 (steel plate); r13 = r14 | `BU` |

Duplicate-formula row counts per new sheet: Hafez 19, Robertson 6, SEAOC 6, Liang 5, AlNajjar 3,
Gu 2, Chen 1. Any "% in band" that counts these separately inflates the denominator with
correlated rows — the exact concern the clustering columns in `COMPARABILITY_REGISTER.csv` exist
to capture.

### M-04 (NEW, MEDIUM) — reference/tool boundary mismatches scored as agreement

- `Chen!V9`, `V15`: reference is *"Foundation and slab-on-grade concrete"* (4300 t / 4500 t) but
  the tool cell reads `chen_tool!AF29` / `AF32`, which is suspended-floor topping concrete.
  Reported −28.9% / −19.7% is a scope artefact, not an accuracy measurement.
- `SEAOC!V9`, `V16`, `V22`: reference *"TOTAL structure and foundation"*; tool side sums
  superstructure only (`SUM(V5:V6)`, `SUM(V10:V13)`, and `=V19` alone for CS-8, which is the wood
  subtotal only). Guaranteed-negative rows.
- `Adohi!V5`, `V6`: reference is *"TOTAL structural mass including foundations"*; tool side sums
  four superstructure columns. Reported −85.6% / −70.5%. The sheet's own note (`Adohi!A3`) says
  *"Do not use for element-level pass/fail"*.

### M-05 (NEW, MEDIUM) — Hafez: one control, three floor systems

See §2.5. Four EDCA controls (`hafez_5st_5m`, `hafez_10st_5m`, `hafez_5st_7p5m`,
`hafez_10st_7p5m`) are compared against 12 reference alternatives, so 8 of the 12 are scored
against a run that models a different floor system. Logged as **PM-08**.

Separately, flat-slab *Beam* rows (`Hafez!V7, V13, V43, V49`) have a nonzero reference
(122.35 / 244.7 / 154.5 / 309 t) against a structurally-zero tool value (EDCA flat plate is
beamless) → four hard −100% rows. This is the same not-modelled-vs-zero question as PM-05.

### M-06 (NEW, LOW) — `hawkins!U13`/`V13` internally inconsistent

```
U13 =(hawkins_tool!AG53+(0.15*1600*6))*2000/1000/6
V13 =(hawkins_tool!AF53)/1000
```

`U` and `V` read different source columns (`AG53` vs `AF53`), `V13 ≠ U13 × 6` (864 vs 3840),
a literal `0.15*1600*6` is injected, and the density is 2000 kg/m³ where every other concrete row
in the sheet uses 2400. It is the only row in the sheet with a hard-coded magic number. Should be
regenerated or removed.

### Status of the round-2 PM items

| ID | Case | Status after this round |
|---|---|---|
| **PM-01** zeitz bay normalisation | Zeitz | **Still open.** Nothing in the new files addresses bay-level normalisation. |
| **PM-02** warneford screed absorption | Warneford | **RESOLVED.** `AN40 = ...C40-T40-T42`, `AN18 = ...C18-T18-T20` now present in the authoritative file. Status updated in `REFERENCE_BOUNDARY_MATRIX.csv`. |
| **PM-03** MKA PT strand bundling | MKA C | **Still open.** No change. |
| **PM-04** kumar hard-coded D52 | Kumar | **Still open.** No change; and `kumar!V14`/`V41` are now also implicated in M-01 (rank 7 and rank 11). |
| **PM-05** hawkins zero vs not-modelled | Hawkins | **PARTIALLY RESOLVED.** UCSB and Warneford now guard with `IF(OR(D="",U=""),"",...)`. `hawkins` still uses bare `IFERROR(U5-D5,"")` against a literal 0 or blank, so rows 5, 8, 14, 15, 16, 19, 20, 21 still report −100%. Not resolved for Hawkins/Zeitz; the same pattern now also appears in Hafez (4 rows). |
| **PM-06** punching shear / integrity reinforcement | ALL | **Still open.** No change. |
| **PM-07** tool row selection bypasses rank=1 | ALL new cases | **NEW.** |
| **PM-08** hafez one control, three floor systems | Hafez | **NEW.** |
| **PM-09** UCSB floor rebar missing `/2` | UCSB | **NEW** (re-opened; previously commit `64a3812`). |

Also worth recording: `hawkins` rows 19–21 place the *"TOTAL structural material quantity"*
reference into column J ("Other"), a material column, with no tool counterpart — three more
structural −100% rows.

---

## 4. Are the new case studies ready for the comparability register?

**No — not as graded calibration evidence.** They have been appended to
`COMPARABILITY_REGISTER.csv` as **9 case-level rows at grade D**, with
`independent_calibration_unit = no` and `recommended_calibration_weight = 0`, explicitly blocked on
**PM-07**. Observation-level rows are deliberately withheld: with 58% of direct tool references
reading a non-winning assembly, generating ~180 observation rows now would freeze wrong numbers
into the register.

Per-case measurements behind the grading:

| Case | ref rows | rows with a numeric tool value | non-rank-1 refs | duplicate-formula rows | grade if PM-07 fixed |
|---|---|---|---|---|---|
| Gu | 14 | 6 | 0 | 2 | C (source note: grid geometry insufficient for an exact control) |
| Pierobon | 17 | 17 | 14 | 0 | B, after removing the two 0.03 assumption rows (M-02) |
| Chen | 12 | 6 | 0 | 1 | C (foundation↔topping mis-map, M-04) |
| Liang | 23 | 9 | 14 | 5 | C, after removing the 0.03 assumption row |
| Robertson | 22 | 6 | 4 | 6 | D — source does not report rebar separately |
| SEAOC | 18 | 10 | 8 | 6 | C |
| AlNajjar | 5 | 1 | 0 | 3 | D — whole-building only, 4 of 5 rows map to one total |
| Hafez | 68 | 44 | 64 | 19 | **B — the highest-value addition**, once PM-07 and PM-08 are both fixed |
| Adohi | 2 | 2 | 0 | 0 | D — sheet's own note forbids element-level use |

**Independence.** Gu, Chen, Liang, Robertson, Pierobon, AlNajjar and Adohi are all
timber-vs-conventional comparative LCA studies of mid-rise buildings and correlate with the
existing Zeitz and Kumar clusters at the *design-question* level, though they are independent
publications. Hafez is the genuinely new axis: a 12-cell parametric sweep of RC floor systems ×
span × storey count, which is the only new evidence that varies grid and height systematically.
Cluster ids `CS_*` / `REF_*` / `EDCA_*` have been assigned; `duplicate_or_correlated_observation`
is set to `pending` for all 9 because correlation cannot be assessed until the tool side is
reading the right rows.

**Ordered path to making them usable:**
1. Regenerate every case sheet with the `INDEX/MATCH` rank=1 form (PM-07). Mechanical, no new
   source data needed.
2. Split the Hafez controls per floor system, or restrict each block to the system its control
   models (PM-08).
3. Delete or relabel the three `*0.03` pseudo-tool rows (M-02).
4. Collapse the many-to-one mappings (M-03) so the register's cluster columns are meaningful.
5. Apply the UCSB/Warneford `IF(OR(...=""))` guard to `hawkins`, `zeitz` and the Hafez beam rows
   (PM-05).

---

## 5. Files changed by this round

| File | Change |
|---|---|
| `edca_code/scripts/core/variant_selector.py` | Added `_clean_id_str` / `_first_id`; rewrote `_is_rc_column_variant` to be NaN-safe. 3634→549 RC classifications. **Non-live-path.** |
| `diagnostics/.../COMPARABILITY_REGISTER.csv` | Appended 9 case-level rows (307→316 data rows). No existing row altered or renumbered. |
| `diagnostics/.../REFERENCE_BOUNDARY_MATRIX.csv` | Status updates to PM-02 and PM-05 (evidence appended, not overwritten); appended PM-07, PM-08, PM-09. |
| `diagnostics/.../TOOL_FIXES_AND_METHODOLOGY_REVIEW_20260729.md` | This report. |

No workbook was written to. No catalog file, ranking rule, carbon factor or protected fixture was
modified. No pipeline case was re-run — §2.1 has no live effect to demonstrate, and §2.2 was
verified from existing 2026-07-29 00:45 output.

## 6. Bottom line on calibration readiness

**Still NOT READY**, and for a new reason. Round 2 concluded not-ready on exclusion-mechanism
grounds. The three workbooks have genuinely improved — PM-02 is closed, the UCSB `/3` divisor is
closed, and the not-modelled-vs-zero guard is now correct in two of three files. But the new
authoritative BoM file, which roughly triples the case count, has a construction defect (M-01)
that makes 58% of its directly-referenced observations non-attributable to EDCA, and one previously
documented workbook error (the UCSB floor-rebar missing `/2`, which is what produces the "−1.70%"
figure) is still present. Neither is an EDCA defect — both are fixable in the spreadsheet without
new source data.


---

# Addendum A — M-01 / M-02 / M-03 remediation, 2026-07-29 (applied)

Applied to a **copy only**. `Structural_BoM_Validation_Final.xlsx` was opened read-only and is
byte-identical afterwards (sha256 `f47c50b6…415eb3c3`, mtime 2026-07-29 10:26 unchanged); the same
is true of `UCSB_Comparison_populated.xlsx` and
`Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx`, neither of which was touched this round.

Deliverable: `Structural_BoM_Validation_Final_corrected_v1.xlsx`, same OneDrive directory.

## A.1 Sanity check first — `Hafez!V6`

| | formula | tool row | rank | value | vs reference 1165.75 t |
|---|---|---|---|---|---|
| before | `=(hafez_tool!AB2+hafez_tool!AD2)/1000` | 2 | **11** | 1463.720 t | **+25.6 %** |
| after | `=IFERROR((INDEX(hafez_tool!$AB$2:$AB$5000,MATCH(1,(hafez_tool!$A$2:$A$5000="hafez_5st_5m")*(hafez_tool!$D$2:$D$5000=1),0))+INDEX(hafez_tool!$AD$2:$AD$5000,MATCH(…)))/1000,"")` | **26** | **1** | 1288.214 t | **+10.5 %** |

Matches the worked example in §M-01 exactly.

## A.2 M-01 — relink counts

My re-inventory of the original file finds **308 relative `<case>_tool!<COL><ROW>` references in 144
cells**, of which **164 references in 81 cells** point at a non-rank-1 row. This differs from the
245/141 stated in §M-01; the discrepancy is a counting convention (§M-01 appears to have counted a
narrower column set) and is recorded rather than reconciled. Both counts describe the same defect.

Result in the corrected copy:

| | references | cells |
|---|---|---|
| non-rank-1 before | 164 | 81 |
| **relinked to rank=1 INDEX/MATCH** | **158** | **76** |
| deliberately left unchanged | 6 | 5 |

The 5 unchanged cells:

- `Pierobon!V11`, `Liang!V8` — M-02 assumption cells; the brief forbids touching their formulas.
- `mka!V39`, `mka!V48`, `mka!V50` — **cannot be resolved.** They read `mka_tool` rows 17 and 2,
  both `case_id = mka_D`, and the pasted `mka_tool` block contains **no rank-1 row for `mka_D`**
  (ranks present: 3,4,6,7,8,10,12,13,14,15,16,17). Fixing these requires re-pasting a complete
  `mka_D` export; no formula rewrite can do it.

Rewrite form follows the workbook's existing correct pattern verbatim
(`IFERROR(INDEX(<tool>!$COL$2:$COL$5000,MATCH(1,(<tool>!$A$2:$A$5000="<case_id>")*(<tool>!$D$2:$D$5000=1),0))…,"")`),
with the `case_id` taken from the row the formula previously pointed at, so case mapping is preserved
and the sheet stays correct if the tool block is re-pasted in a different order. `fullCalcOnLoad` is
set; openpyxl does not evaluate formulas, so all formula cells in the copy carry no cached value
until Excel recalculates. New values were nevertheless computed in Python directly from the
`<case>_tool` cached data and are recorded per cell.

Changelog: `M01_RELINK_CHANGELOG.csv` (79 rows).

## A.3 **Material finding — the relink makes the headline numbers substantially worse, and reveals a deeper defect**

Across the 63 relinked `V`-column cells with a numeric reference:

| | in band (±20 %) | improved | worsened |
|---|---|---|---|
| before (non-rank-1 rows) | 19 / 63 | — | — |
| **after (true rank-1 rows)** | **9 / 63** | 13 | 38 |

38 of 63 got worse and many land on exactly −100 %. Cause, verified on `hafez_5st_5m`:

```
hafez_tool row 2  (rank 11, previously cited): floor ec_cip_flatplate_225,
                                               column ec_gravity_column_350x350 (RC), beam none
hafez_tool row 26 (rank 1,  now cited):        floor ec_cip_twoway_200,
                                               column steico_lvl_r_75x400_stud_column (LVL),
                                               beam  hasslacher_gl32h_160x600_beam (glulam)
```

The reference is an **all-C30/37 reinforced-concrete** building. The rank-1 (lowest-carbon) EDCA
assembly is a **timber-column, glulam-beam hybrid**, so `column_concrete_mass_kg` and
`column_rebar_mass_kg` are both 0 and the comparison returns −100 %.

**Consequence.** M-01 as written — "link to rank = 1" — is necessary (it is the workbook's own stated
convention) but **not sufficient**. Rank 1 is the lowest-carbon assembly over the *whole* catalogue,
not the lowest-carbon assembly *of the reference's structural system*. Scoring an RC reference
against an unconstrained material-agnostic winner is not an accuracy measurement of EDCA either.
The correct construction is a **system-constrained control**: restrict the EDCA run (or the MATCH
criterion) to the reference's structural class, then take rank 1 within it. Until that is done,
**neither** the pre-fix numbers **nor** the post-fix numbers in this workbook are usable as
calibration evidence, and the "% in band" statistic should not be quoted from either version.
This strengthens, not weakens, the round-3 conclusion of **NOT READY**.

Recommended new item **PM-10**: rank-1 selection is unconstrained by structural system; case controls
must be system-constrained before any case sheet is scored.

## A.4 M-02 — relabel applied, formulas untouched

Three assumption cells (`Pierobon!V11`, `Pierobon!V18`, `Liang!V8`) keep their formulas and values
byte-for-byte. Their **tool-side labels** — columns `T` and the mirrored `AN` — now read e.g.

```
Floor reinforcement (WORKBOOK ASSUMPTION - 3% of concrete mass, NOT EDCA output)
```

6 label cells across the 3 rows: `Pierobon!T11`, `Pierobon!AN11`, `Pierobon!T18`, `Pierobon!AN18`,
`Liang!T8`, `Liang!AN8`. Reference-side labels (column `B`) are unchanged — those rows *are*
legitimate reference quantities; only the tool side is fictitious.
Changelog: `M02_RELABEL_CHANGELOG.csv`.

## A.5 M-03 — investigated, nothing edited

`M03_DUPLICATE_MAPPING_ASSESSMENT.csv`, 29 groups: **23 genuine_error, 6 intentional_reuse, 0 unclear.**

- **genuine_error, wiring omission (fixable in-sheet):** `SEAOC` r17/r18 and `AlNajjar` r6/r7/r8 read
  the all-materials total `CZ` when material-specific totals (`CN` concrete, `CP` rebar, `CT` steel)
  exist and are used elsewhere. `Liang` r15 and r26 point "concrete masonry units" — a material EDCA
  does not model — at the whole-building total, duplicating the adjacent TOTAL row.
- **genuine_error, granularity mismatch (must be merged, not rewired):** `Gu` r5/r7 and r13/r14
  (steel split by product form vs one `column_steel_mass_kg`); `Robertson` r10/r11 (shear
  walls/cores vs load-bearing walls vs one `lateral_concrete_mass_kg`).
- **genuine_error, PM-08:** all 16 `Hafez` groups of 3. Reference values differ by up to 27 % within
  a group, so this is not re-use. 12 of the 16 were *latent* before the relink (the direct refs
  happened to hit different non-rank-1 rows of the same case) and become explicit after it — the
  relink did not create the problem, it exposed it.
- **intentional_reuse / not-a-defect:** unfilled template scaffolding rows with `case_id = ""`
  (`Gu` 19-24, `Hafez` 77-82, `Adohi` 11-16 — 18 rows that must be excluded from any observation
  count); `Chen` r8/r14 (the repeated string is the literal `=""`, the correct not-modelled
  treatment); `Pierobon` (zero duplicates).
- **Two review items corrected:** `Robertson` r21/r22 are **not** duplicates — r21 reads `CB`
  (lateral concrete), r22 reads `CJ` (lateral timber). `Chen`'s single "duplicate" is the `=""`
  pair. Both are withdrawn from §M-03.

## A.6 Out of scope, untouched this round

The 403-row timber-floor `timber_volume` gap (§2.3), `edca_code/`, all catalogs, ranking logic,
carbon factors, and every protected output. No pipeline case was run.
