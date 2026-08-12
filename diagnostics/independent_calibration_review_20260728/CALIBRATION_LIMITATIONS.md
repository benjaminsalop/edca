# Calibration Limitations — open uncertainties and what blocks Phases 3/4/7/8/10

Date: 2026-07-28. Mass only. Signed error `(EDCA − reference)/reference`; band `−20% … +10%`.

---

## 1. Hard blockers on factor testing and activation

| # | Blocker | Evidence | Blocks |
|---|---|---|---|
| B1 | No frozen analytical baseline. `diagnostics/pre_adjustment_baseline_20260728/` does not exist; no `VALIDATION_SCOPE_MAPPING.csv` or `VALIDATION_SCOPE_SCHEMA.md` anywhere in the repo. | `ls` + repo-wide `find`, 2026-07-28 | Phases 3, 4, 7, 8, 10 |
| B2 | The reference workbooks in `inputs/reference_workbooks/` are two generations stale and contain defects already fixed upstream. | `WORKBOOK_FORMULA_AUDIT.csv` row `STALE-REPO-COPY`; OneDrive copies dated 27–28 Jul vs repo 21–25 Jul | All numerical work |
| B3 | Effective sample size is much smaller than the row count. | §3 below | Any fitting |

---

## 2. Confirmed defects that change a reference quantity Codex's baseline must compare against

Ordered by magnitude of effect on signed error. Full detail in `WORKBOOK_FORMULA_AUDIT.csv`.

1. **MKA level divisor `/8` vs `/7`** — `MKA_CISC_Comparison!U6,U7,U8,U14,U20,U23,U27,U37,U39,U48,U50`. EDCA column divides by 8; the reference column D divides by 7 on every row (`C/D = 7.000`, and `Source_Subtotals!C19/D19 = 7.000`). Both authoritative OneDrive copies use `/7` on both sides; level count 7 is independently confirmed from Davies et al. 2017. **Every MKA residual is biased low by 12.5%.** Correcting moves metal deck `−26.31% → −15.78%` and Design C concrete columns `−29.82% → −19.79%`, both **into band**.
2. **MKA `U50` cross-study reference** — reads `kumar_tool!AC2` instead of `mka_tool!AC2`. Repo reports `−57.22%`; the authoritative copy reports `+1.63%` (in band). The entire residual is a workbook defect.
3. **MKA `D27` reference divisor** — `C27/D27 = 16.800`, not 7. Repo reports `+1431%`; the newest authoritative copy reports `+16.7%`.
4. **Warneford `6.6x6.6!AN40` missing `−T42`** — both sibling span sheets carry the screed-absorption term; the 6.6 sheet does not, so 819.36 t of EDCA screed is silently dropped. **Band-flipping:** option-row 39 signed error moves `−27.39%` (fail) → `+6.57%` (in band). This defect is present in the authoritative OneDrive copy too — **it is still open upstream.**
5. **UCSB `Sheet1!D11`/`D12` divide by 3** while every sibling row divides by 2 and the building has 2 above-grade levels. Present in the repo **and** the authoritative copy — **still open upstream.** No effect today (`U11`/`U12` are empty) but the reference is understated by 33% the moment Codex populates a beam quantity.
6. **Zeitz undocumented `/4400`** — `U6` and `U10` divide by it, `U18` does not, and no cell or note defines it. Bay areas differ per option (625.9 / 612.2 / 669.8 m²), so a single shared constant cannot be correct for all three.
7. **Cross-study contamination** — six rows in `Kumar_BoM_Comparison` (5, 34) and `MKA_CISC_Comparison` (5, 19, 32, 43) are Warneford option totals pasted into the wrong sheet, with the text `"t"` in the D cell and hardcoded numbers in U. They produce percentages like `−142192%` and poison any sheet-level aggregate.

---

## 3. Effective sample size — the most important methodological limitation

`COMPARABILITY_REGISTER.csv` has 307 rows. That number is misleading in three compounding ways:

- **Cross-span duplication.** 11 of 51 Warneford line items are **byte-identical across all three span sheets** (`ec_cip_twoway_250_47`, `flood_hc_200_t0_4`, `klh_floor_5s_130mm_tl_6`, ComFlor deck, screed, CLT). EDCA selected the same catalog family regardless of span, so these are **one prediction compared against three different references** — not three observations. Any statistic that treats them as independent triple-counts them.
- **Clustering.** Every row within one case+paper shares the same reference method, the same author's assumptions, and often the same source table. `cluster_id` in the register groups them. There are ~14 genuine clusters, not 307 observations.
- **Grade-D dominance.** 133 of 307 rows have no EDCA counterpart at all (Kumar's 49 envelope/finishes rows, MKA's foundations and walls, Hawkins' unmodelled components, UCSB's foundation and roof steel). These are scope facts, not accuracy measurements.

**Consequence:** leave-one-study-out is the only defensible validation scheme, and with ~14 clusters, at most one or two parameters can be fitted without overfitting.

---

## 4. Unresolved mappings — must NOT silently default to full inclusion or exclusion

Flagged explicitly because a silent default in either direction would change a headline number:

| Mapping | Why unresolved | Wrong-default risk |
|---|---|---|
| Warneford screed on hollowcore/waffle options | Reference has no screed line item; absorption into the slab row is applied on some sheets and not others | Excluding silently understates EDCA by 819–1092 t/level; including silently overstates it |
| Warneford `PT` line (`T43`, 11.4 t) | Never absorbed on any sheet, no reference counterpart | Currently dropped silently on all three sheets |
| MKA below-grade parking columns | Scope correction exists but is opt-in | See `COLUMN_PRACTICAL_MINIMUM_AND_PARKING_SCOPE.md` |
| Punching-shear studs and integrity reinforcement | No reference row states whether they are included | Directly affects the slab-reinforcement question that was already ruled out |
| MKA PT slab strand vs concrete | Reference row 39 does not separate them | Comparing EDCA concrete against a combined reference inflates the residual |
| Kumar `D52` (`=366.47`) | Bare hardcoded value; breaks the `/12` convention every sibling uses; no derivation given | `−95.63%` as written vs `−60.5%` under the sibling convention |
| Kumar `C` column on rows 14/16/42 | Stores volumes under a "Weight (total)" header | Any whole-building rollup reading C is wrong by a factor of ~2400 |
| Hawkins provenance | No page/table/figure cited anywhere in the sheet | Cannot verify any Hawkins reference quantity |
| Kumar provenance | No table/page cited | Same |

---

## 5. Grade-D exclusions that are scope facts, not failures

Five Hawkins rows (`U5, U8, U14, U15, U16`) and the three Hawkins TOTAL rows currently register as `−100%`, `−52.8%`, `−71.3%`, `−27.6%`. These are **not** accuracy results: EDCA models no quantity for those components, and the totals sum over them. They must be excluded from any headline statistic, not reported as failures.

---

## 6. What this session deliberately did NOT do

- Did not edit any production code, catalog, or ranking logic.
- Did not run the pipeline.
- Did not overwrite any original reference workbook; corrected copies carry the `_corrected_v1` suffix in this directory, with every cell change logged in `CORRECTED_WORKBOOK_CHANGELOG.csv`.
- Did not fit, test, select, or recommend any numerical adjustment-factor value.
- Did not analyse or repair carbon.
