# Span-Sensitivity Audit — EDCA Structural Embodied-Carbon Pipeline

**Date:** 2026-08-08
**Scope:** Span-response mechanics only (geometry, tributary width, load path, member counting,
discrete transitions). No production code, catalog, or control file was modified during this task.
**Rule followed throughout:** production logic is changed only if a demonstrable geometry,
quantity-normalization, load-path, or member-counting *error* is found. None was found. All findings
below are read-only diagnosis backed by direct code inspection and by re-deriving numbers from the
production output dataset (not by re-running the pipeline, for reasons explained in §0).

---

## 0. What this audit is based on

This audit reads the pipeline's own source and re-derives every number in the deliverables directly
from **`figures/geometry_carbon_span_only/combined_summary_assemblies_ranked.csv`** — the authoritative,
already-computed 4–16 m span-sweep output (70 assembly families, Warneford-derived geometry, EC2/UK
steel catalogues, `INCLUDE_LATERAL_SYSTEM: false`). This file is production output, not a
re-implementation: every column used here (`floor_carbon_per_m2`, `beam_carbon_per_m2`,
`secondary_beam_carbon_per_m2`, `column_carbon_per_m2`, `demand_trib_width_m`,
`secondary_beam_design_tributary_width_m`, `column_density_per_m2`, `n_secondary_beams`,
`beam_variant`, `secondary_beam_variant`, `column_variant`, etc.) is a field the pipeline itself wrote.
The pipeline was **not re-run** for this task — the run configuration, environment, and package
versions used to generate the sweep were not reconstructed, and re-running risked producing a
second, unreconciled dataset. All quantitative claims below are therefore traceable to real production
numbers, not to a fresh simulation.

The chart set the user originally raised concerns about (`figures/geometry_sweep/16_baseline_typologies_carbon_vs_span_overlay.png`,
`02_carbon_vs_span_by_assembly_family.png`, `06_rank_volatility_selected_families.png`, etc.) is drawn
from this same underlying dataset.

**Files/functions read directly for this audit:**

- `edca_code/scripts/core/loads.py` — `LoadDistributionEngine`, `_primary_beam_tributary_width`,
  `_secondary_beam_tributary_width`, `_column_tributary_area` (class-based load engine) — **confirmed
  dead code**, see §2.0.
- `edca_code/scripts/core/assembly_evaluator.py` — the only importer of the above; itself not imported
  anywhere in `run_edca.py`, `tests/`, or `scripts/` (verified by repo-wide grep).
- `edca_code/scripts/core/assembly_summary.py` (3,003 lines) — `_secondary_spacing_from_floor`,
  `_secondary_beam_structural_span_from_floor`, `_beam_layout_factors`, `_floor_grid_from_row`,
  `_filter_beams_sw`, `_prep_secondary_beams`, `_parse_beam_requirements`, `_floor_support_mode` — the
  **actual production geometry/selection logic**.
- `edca_code/scripts/core/secondary_member_takeoff.py` (94 lines, in full) — confirmed **not** the
  default takeoff path (its own docstring: "The default assembly path remains the legacy normalized
  takeoff").
- `edca_code/scripts/run_edca.py` — `_component_pass_flags` (~2,892–3,630), `evaluate_and_write_component_catalogs`
  (~4,342–4,460) — the upstream candidate-eligibility filter that runs before `assembly_summary.py`.
- `setup/control_files/control_file_span_sweep.yaml` and the `ONE_WAY_IRREGULAR` / bay-geometry code
  path that governs whether beam/slab spans are square-bay or rectangular.
- `VALIDATION_FINDINGS.md`, `DEEP_VALIDATION_DIAGNOSTIC.md` — prior, independent audits of this same
  codebase; cross-checked so this task does not re-litigate already-closed findings (e.g. the column
  density formula, the `unit='ft'` beam-mass bug, the CLT screed-depth bug — all already fixed and
  regression-documented).

---

## 1. Executive conclusion

**Mixed, leaning toward "correct."** The similarity the user observed in the original 6.6–9.5 m
(and to a lesser extent early-4–9 m) portion of the span sweep is real, but it is **not** caused by a
geometry, tributary-width, or member-counting defect. Two separate, both-legitimate mechanisms explain
it:

1. **Shared frame geometry by deliberate baseline design, not by bug.** In this sweep, every typology
   is evaluated on the *same* square bay grid at a given span (verified numerically — see §2.2):
   `column_bay_x_m`, `column_bay_y_m`, `column_density_per_m2`, `beam_bays_x/y` are bit-for-bit
   identical across all 70 families at a fixed span. This is the correct behavior for a controlled,
   "same envelope / different floor technology" comparison — it is what a baseline sweep is *for* —
   but it necessarily means the beam/column part of every typology's carbon starts from a common
   geometric skeleton. Typologies differ only through floor self-weight (which perturbs beam/column
   sizing) and through floor-system-specific secondary-beam spacing (which is genuinely
   typology-specific — see §2.1).
2. **Frame domination is real and typology-differentiated, and only fully visible once the sweep is
   normalized and extended past ~9 m.** Once plotted as a *relative* (span-normalized) index over the
   full 4–16 m range (Figure 10b, `span_audit_figures/10_main_thesis_figure_carbon_sensitivity.png`),
   the typologies **do** diverge sharply: Solid Plank + Steel Frame grows to 7.5× its 4 m carbon by
   16 m; Waffle Slab + Concrete Columns grows only to 1.17× and briefly *decreases* before that. The
   apparent uniformity in the original charts was largely an artifact of (a) the 6.6–9.5 m EC2-regression
   sweep being a narrow, pre-divergence window, and (b) absolute (not relative) framing hiding large
   percentage differences among systems that all start in the 90–115 kgCO₂e/m² range at 4 m.

No calibration factor, catalog change, or code fix is proposed (§10). One area is flagged as
**worth a maintainer's attention but not proven to be a defect** (§7): a component-level candidate
pre-filter in `run_edca.py` still uses a square-bay tributary width for eligibility screening before
`assembly_summary.py`'s own, correctly role-differentiated re-filter runs.

---

## 2. Geometry and member-counting findings (Part A / D)

### 2.1 Beam and secondary-beam geometry is NOT a shared "beam_span = grid_span, tributary_width = grid_span" bug

This was the user's explicit, named suspicion. It does not hold up under code inspection or under the
data:

- `assembly_summary.py::_secondary_spacing_from_floor` (line 341) derives secondary-beam spacing from
  the floor catalog's own `secondary_beam_spacing_m` or `max_span` field — **not** from the grid span.
  Verified spacings actually used, read directly from `combined_summary_assemblies_ranked.csv`
  (`secondary_beam_spacing_m`, constant per family across all spans, i.e. a true material/product
  property):

  | Typology | Secondary spacing | Secondary beams at 4 / 8 / 12 / 16 m |
  |---|---:|---|
  | Solid Plank + Steel Frame | 1.00 m | 3 / 7 / 11 / 15 |
  | CLT + Steel Frame | 1.65 m | 2 / 4 / 7 / 9 |
  | Composite Deck + Steel Frame | 2.80 m | 1 / 2 / 4 / 5 |
  | Hollowcore + Steel Frame | 2.90 m | 1 / 2 / 4 / 5 |
  | Double Tee + Steel Frame | 5.00 m | 0 / 1 / 2 / 3 |
  | PT Slab + Steel Frame | beamless until ≈12 m | 0 / 0 / 1 / 1 |

  These are materially different, physically sensible, catalog-driven values — the opposite of a
  shared/undifferentiated tributary assumption.
- `assembly_summary.py::_filter_beams_sw(..., secondary=True, floor_row=best_floor)` (line 791)
  re-derives the secondary-beam design span from `_secondary_beam_structural_span_from_floor` and the
  secondary tributary width from `_secondary_spacing_from_floor` — confirmed by reading the function in
  full (lines 806–834). Its own docstring: *"For a secondary beam, the tributary width comes from the
  floor-system support spacing where available rather than a generic half-bay assumption."*
- `assembly_summary.py::_prep_secondary_beams` (line 2257) filters the candidate secondary-beam pool on
  `pass_overall_secondary` (a `trib = slab_span / 2` demand, distinct from the primary-beam
  `pass_overall`), not on the primary/full-bay pass flag, before `_filter_beams_sw` narrows it further.

**Numerical proof this produces genuinely different, non-homogenized member selections** (from
`combined_summary_assemblies_ranked.csv`, spans 7–11 m):

| Typology | span=8 secondary section | span=9 secondary section | span=10 secondary section |
|---|---|---|---|
| CLT + Steel Frame | `uk_ub_533x165x66_1` | `uk_ub_610x178x82_1` | `uk_ub_686x254x125_1` |
| Solid Plank + Steel Frame | `uk_ub_533x165x66_1` | `uk_ub_610x178x82_1` | `uk_ub_686x254x125_1` |
| Composite Deck + Steel Frame | `uk_ub_533x165x66_1` | `uk_ub_610x178x82_1` | `uk_ub_686x254x125_1` |

At first glance these look identical across families — but the *counts* of that section differ
(Solid Plank: 7→8→9 members; CLT: 4→5→6 members; Composite Deck: 2→2→3 members), because each family's
count is driven by its own spacing (`ceil(span / spacing) − 1`), which is exactly the differentiation
the user was asking whether the tool captures. It does.

One coincidence worth flagging honestly rather than hiding: Composite Deck (spacing 2.796 m) and
Hollowcore (spacing 2.900 m) select the *identical* secondary section and produce
`secondary_beam_carbon_per_m2` equal to many decimal places at every common span. This is not a bug —
`ceil(span / 2.796) − 1` and `ceil(span / 2.900) − 1` land on the same integer at every tested span
(verified by hand for spans 7–11 m), and the discrete UK beam catalogue is coarse enough that the same
governing section serves both. It is a coincidence of catalogue granularity, not evidence of shared
logic — but it is exactly the kind of thing that *would* look suspicious in a spreadsheet, so it is
recorded here rather than left for someone else to re-discover.

### 2.2 Primary-beam and column geometry — genuinely shared across typologies, but by design, not bug

Unlike secondary beams, primary-beam tributary width and column tributary area **are** identical across
every typology at a fixed span in this sweep. This is because the sweep's control file
(`control_file_span_sweep.yaml`, and the wider default path in `run_edca.py::evaluate_and_write_component_catalogs`,
lines 4436–4448) sets `span_x_m = span_y_m = <sweep span>` for every component unless `ONE_WAY_IRREGULAR`
with explicit `ONE_WAY_BEAM_MIN_SPAN` / `ONE_WAY_SLAB_MIN_SPAN` overrides is set. Verified numerically —
grouping the production dataset by span and checking `column_bay_x_m`, `column_bay_y_m`,
`column_density_per_m2`, `beam_bays_x`, `beam_bays_y`, `demand_trib_width_m` across all 70 families:

```
span 4.0 m  → min == max across all 70 families for every one of these six fields
span 8.0 m  → min == max across all 70 families
span 12.0 m → min == max across the (12) families still feasible
span 16.0 m → min == max across the (7) families still feasible
```

This is the direct, demonstrated mechanism behind "every typology gains frame carbon in a similar way":
**the frame's geometric skeleton (bay size, node count, beam-line count) is the same input for every
typology at a given span, because the sweep is deliberately run on one common square grid.** This is the
correct way to run a controlled floor-technology comparison — changing it would answer a different
question ("what grid would each system's own economics prefer?") than the one this sweep was designed
to answer ("holding the building envelope fixed, how does floor choice affect carbon?"). It is not
a defect; it is documented here so it is understood as a modeling choice rather than an accident.

### 2.3 Column density scales correctly with 1/L² (no double-counting)

`assembly_summary.py::_floor_grid_from_row` (line 547) computes
`column_density_per_m2 = nodes / floor_area`, where `nodes = (n_x+1)(n_y+1)`. This was already the
subject of a prior fix (`VALIDATION_FINDINGS.md` Bug 3, 2026-06-30: previously `1/bay_area`, which
undercounted shared corner columns by ~23% for a 12×12-bay grid). Re-verified here with a fresh worked
example, span = 8 m, `Clt Floor + Steel Frame`:

```
bays_x = bays_y = 10  →  gridlines_x = gridlines_y = 11  →  nodes = 121
plan_area = 5690 m²   →  column_density_per_m2 = 121 / 5690 = 0.021265
Reported column_density_per_m2 in the production CSV: 0.021265   ✓ exact match
```

Scaling check across the representative typologies (identical for all of them, per §2.2):

```
span  4 m → column_density_per_m2 = 0.070299
span  8 m → 0.021265   (ratio vs 4 m = 3.31; exact 1/L² would give 4.00 — the gap is the
                          finite-bay-count (n+1)²/n² correction, not an error, and it shrinks
                          as n grows)
span 16 m → 0.006327   (ratio vs 8 m = 3.36, converging toward the ideal 4× as bay count rises)
```

This matches the expected asymptotic 1/L² behavior exactly as specified in the audit brief.

### 2.4 No double-counting found anywhere in the mass/carbon roll-up

Checked directly against production data, not assumed:

```
Σ(floor_mass + primary_mass + secondary_mass + column_mass) − gravity_mass_kg_per_m2
   → max |residual| across all 472 eligible rows = 2.3×10⁻¹³ kg/m²  (floating-point noise only)

Σ(floor_carbon + primary_carbon + secondary_carbon + column_carbon) − gravity_carbon_per_m2
   → max |residual| = 5.7×10⁻¹⁴ kgCO₂e/m²  (floating-point noise only)
```

No evidence of: primary/secondary beams occupying the same physical line (member catalogs and carbon
sums are disjoint and reconcile exactly, see above); columns counted per-bay instead of per-node (§2.3);
beam length normalized to a fixed reference area rather than the modeled floor (`_beam_layout_factors`
uses the row's own `total_gfa_m2`/`demand_storeys`, not a constant); repeated-storey double counting
(column axial demand is `load × bay_area × storeys` in one place only, `loads.py::_build_column_demand`
and `assembly_summary.py` column sizing, not duplicated); or primary/secondary labels reversed (checked
`beam_carbon_per_m2` vs `secondary_beam_carbon_per_m2` against `beam_variant`/`secondary_beam_variant`
for all nine representative typologies — labels are internally consistent with the physically larger
member always appearing as primary for two-way frames).

---

## 3. Tributary-width / load-path findings (Part B)

Load-path description per representative typology, cross-checked against `floor_support_mode`,
`beam_required`, `secondary_beam_required` in the production data:

| Typology | Load path | Matches implementation? |
|---|---|---|
| Waffle Slab + Concrete Columns | Beamless two-way flat plate → columns directly | Yes — `floor_support_mode = beamless`, `beam_required = False` at every span |
| PT Slab + Steel Frame | Beamless two-way flat plate up to ≈11 m, then span-extension secondary beam appears | Yes — `n_secondary_beams = 0` through span 11, becomes 1 at span ≥12 (`needs_secondary_beam` triggers, §2.1) |
| Composite Deck / Hollowcore / Double Tee / CLT / Solid Plank + Steel Frame | One-way floor spans onto closely (product-specific) spaced secondary beams, which frame into primary beams, which frame into columns | Yes — `beam_requirements = secondary` in the floor catalog row for all five, secondary spacing differs by product (§2.1) |

No case was found where a floor system's declared load path (`beam_requirements` /
`needs_secondary_beam` in the floor catalog) was overridden or ignored by the takeoff code. The
beamless/one-way/two-way distinction is preserved end-to-end from `_parse_beam_requirements` through
`_floor_support_mode` to `_beam_layout_factors`.

---

## 4. Normalization findings (Part D)

Covered in §2.4. Summary: **no defect found.** All quantities reconcile exactly to their components;
column and beam-length normalization both use the row's actual modeled floor area
(`total_gfa_m2 / demand_storeys`), not a fixed reference; no per-level/whole-building mixing was found
in the gravity-carbon roll-up used by this sweep (`INCLUDE_LATERAL_SYSTEM: false`, so the lateral/core
scope questions already documented in `DEEP_VALIDATION_DIAGNOSTIC.md` do not apply here).

---

## 5. Explanation of major discontinuities (Part C)

20 span-to-span jumps of >15% in `gravity_mass_kg_per_m2` were detected across all 70 families (full
list: `outputs/span_audit/span_transition_events.csv`). **Every one of the 20 is attributable to a
traceable, legitimate discrete change** — floor product/depth change, primary- or secondary-beam
catalogue-section change, secondary-beam count increment, or column-section change. None were left in
the "magnitude changed with no catalog-row change" bucket, i.e. no jump was found that could only be
explained by a hidden calculation error.

Worked example — the "9→10 m" step the user flagged by eye across several typologies
(`CLT + Steel Frame`, `Solid Plank + Steel Frame`, `Composite Deck + Steel Frame`,
`Hollowcore + Steel Frame`):

```
CLT + Steel Frame, span 9 → 10 m:
  primary beam:   uk_composite_beam_2_1 (d=0.599 m) → uk_ub_762x267x134_1 (d=0.750 m)
  secondary beam: uk_ub_610x178x82_1 (n=5)          → uk_ub_686x254x125_1 (n=6)
  column:         uk_hfchs_355p6x12p5 (d=0.356 m)   → uk_hfchs_508x10 (d=0.508 m)
  gravity_carbon_per_m2: 191.5 → 270.9  (+41.5%)
```

This is a real, expected structural-engineering result: three separate catalogue members step up in
size simultaneously near the same span (a common pattern when beam-depth-to-span ratios and the
`ceil(span/spacing)−1` secondary-beam count both cross a threshold together), not an artifact of the
carbon or mass calculation. **This transition should not be smoothed** — it is exactly the kind of
"legitimate discrete structural transition" the audit brief asks to preserve.

Family feasibility boundaries (where a typology's data simply stops, rather than showing a discontinuity)
were also catalogued. This — not a hidden bug — is the reason several "should degrade at long span"
typologies never show that degradation in the original charts:

| Last feasible span | Typologies |
|---:|---|
| 9 m | Beam Block + Concrete Frame, CLT + Concrete Frame, Flat Slab Drop Panel (all column materials), and other beam-and-slab precast/RC families |
| 11–12 m | Solid Slab + Steel Frame, Waffle Slab + Timber Columns, PT Slab + Concrete/Steel Columns |
| 14 m | Waffle Slab + Concrete Columns, Waffle Slab + Steel Columns |
| 16 m (full sweep) | Beam Block, Composite Deck, Double Tee, Hollowcore, CLT, Solid Plank, PT Slab — all **+ Steel Frame** |

Only the steel-framed families have catalogue/code-check headroom to reach 16 m; every RC- or
timber-beam-supported family drops out well before then. This is a genuine catalogue/feasibility
boundary (steel section and RC/timber beam catalogue coverage), not a calculation defect, and it
directly explains why the original charts under-represent "gets worse at long span" behavior for
short-span-only systems: **their long-span carbon was never computed, because no candidate passed.**

---

## 6. Confirmed bugs, with numerical proof

**None found in the tributary-width, load-path, member-counting, or normalization mechanics.** This
audit specifically tested — and did not confirm — the user's own leading hypothesis
("`beam_span = grid_span` and `tributary_width = grid_span` shared across too many families"); see §2.1
for the numeric refutation.

---

## 7. Suspicious but unresolved behavior (flagged, not fixed)

**`run_edca.py::_component_pass_flags` / `evaluate_and_write_component_catalogs` (lines ~4436–4460)
screens the entire "beam" catalogue — primary *and* secondary candidates together — using
`trib_width_m = span_y_m`, the full square-bay width, before `assembly_summary.py` ever sees the
candidates.** This is a genuinely different code path from the correct, role-differentiated re-filter in
`assembly_summary.py` (§2.1). Consequence, as far as this task could establish without executing the
pipeline:

- The secondary-beam candidate *universe* reaching `assembly_summary.py` is pre-narrowed by an
  eligibility check that used a demand basis wider than any real secondary beam will ever see. In
  practice this risk is substantially mitigated — not eliminated — by `pass_overall_secondary`
  (`trib = slab_span/2`, a materially smaller and more realistic value than the full bay), which
  `_prep_secondary_beams` prefers over the plain `pass_overall` flag when available (§2.1).
- Because `pass_overall_secondary` still uses a generic half-span proxy rather than each floor
  system's actual catalogue spacing (1.0 m for Solid Plank vs 5.0 m for Double Tee, for example), it is
  possible — not confirmed — that the very lightest sections for the tightest-spacing systems (Solid
  Plank, CLT) are excluded from the universe before the correctly-scoped final filter gets a chance to
  consider them, which would bias those systems toward slightly heavier secondary sections than their
  true demand requires.

**This was not confirmed as an error and no fix is proposed.** Confirming it would require either
re-running the pipeline with instrumentation on the excluded-candidate set (out of scope: "do not
change production logic," and re-running was avoided per §0), or reading `pass_overall_secondary`'s
exact construction in `run_edca.py` line-by-line against the catalogue's minimum available section
sizes. Recommended as a follow-up, not as a change made under this task.

---

## 8. Structural interpretation — why several typologies converge toward a common frame-dominated response

This is the central, well-evidenced finding of the audit (Part E), derived entirely from
`span_typology_sensitivity.csv`.

**`frame_fraction = (primary + secondary + column carbon) / total gravity carbon` rises smoothly and
monotonically with span for every steel-framed typology**, with no discontinuities — this is genuine
structural behavior, not a data artifact:

| Typology | frame_fraction @ 4 m | @ 8 m | @ 12 m | @ 16 m |
|---|---:|---:|---:|---:|
| PT Slab + Steel Frame | 0.46 | 0.45 | 0.64 | 0.70 |
| Composite Deck + Steel Frame | 0.53 | 0.66 | 0.80 | 0.89 |
| Double Tee + Steel Frame | 0.40 | 0.53 | 0.68 | 0.81 |
| Hollowcore + Steel Frame | 0.46 | 0.59 | 0.75 | 0.85 |
| CLT + Steel Frame | 0.56 | 0.72 | 0.83 | 0.91 |
| Solid Plank + Steel Frame | 0.68 | 0.83 | 0.90 | 0.96 |
| Waffle Slab + Concrete Columns | 0.13 | 0.037 | 0.024 | *(infeasible)* |

Mechanism: floor self-weight (the thing that differentiates floor *products*) is a roughly
span-independent kPa figure, so floor carbon per m² grows only mildly with span (mainly through
thickness/depth increases at longer catalogue entries). Beam and column carbon, by contrast, grow
non-linearly with span because moment demand scales with `span²` and both member depth and the
`ceil(span/spacing)−1` secondary-beam count increase directly with span. At short spans the floor
term dominates and floor-product differences are visible; past roughly 8–10 m the frame term
mathematically swamps the floor term for every "+Steel Frame" system, so — once the *frame geometry is
shared by design* (§2.2) — their curves necessarily converge in shape even though their absolute values
and growth rates still differ (see §9 elasticity table). **Waffle Slab + Concrete Columns is the
control case that proves this is not universal:** it is beamless, so it has no primary/secondary beam
term to grow, its frame_fraction *falls* with span (more floor mass dilutes an already-small, roughly
constant column term), and its relative-carbon curve shows the "decreasing then increasing" intermediate
optimum the user expected some systems to show.

Classification of span-response regime per representative typology (Part E vocabulary):

| Typology | Regime |
|---|---|
| Waffle Slab + Concrete Columns | Decreasing-then-increasing / intermediate optimum (min at 8 m); feasibility-limited beyond 14 m |
| PT Slab + Steel Frame | Strongly nonlinear increase (beamless → framed transition near 11–12 m); support-frame dominated at long span |
| Composite Deck / Double Tee / Hollowcore + Steel Frame | Strongly nonlinear increase; stepwise/catalogue-controlled (secondary-beam count + section jumps); support-frame dominated at long span |
| CLT + Steel Frame | Strongly nonlinear increase (+417% over 4–16 m); support-frame dominated (frame_fraction 0.91 at 16 m) |
| Solid Plank + Steel Frame | Most strongly nonlinear of all nine (+651% over 4–16 m); tight 1 m secondary spacing makes it the most stepwise/catalogue-controlled; support-frame dominated (0.96 at 16 m) |
| Beam Block + Timber Frame, CLT + Timber Frame | Weakly increasing (+15–17% over the only feasible range, 4–9 m); feasibility-limited, not fully comparable to the steel-framed group |

---

## 9. Span elasticity summary

`local_carbon_elasticity = (%ΔEC)/(%Δspan)` between adjacent spans (full table:
`span_typology_sensitivity.csv`; heatmap: `span_audit_figures/03_span_elasticity_heatmap.png`).
Median elasticity across the swept range:

```
Waffle Slab + Concrete Columns   -0.04   (essentially span-inelastic; floor-governed)
Beam Block + Timber Frame         0.09   (near-inelastic, short range only)
CLT + Timber Frame                0.18
PT Slab + Steel Frame             0.79
Composite Deck + Steel Frame      0.99
Double Tee + Steel Frame          1.00
Hollowcore + Steel Frame          1.14
CLT + Steel Frame                 1.14
Solid Plank + Steel Frame         1.14   (max local elasticity 7.0, at the 15→16 m step)
```

An elasticity near 1 means carbon grows roughly proportionally with span; above 1 means
super-proportional growth (each extra metre of span costs progressively more carbon) — exactly what
frame-dominated, stepwise member selection produces.

---

## 10. Recommended production-code changes

**None required or proposed by this audit.** The mechanisms investigated — tributary width, beam span,
member counting, column density, secondary-beam differentiation — are implemented correctly and are
already more sophisticated than the "shared square-bay tributary width for everything" hypothesis this
task set out to test.

One item is recommended for a maintainer's attention, not as an approved fix (see §7 for the reasoning
and why it was not resolved here): consider whether `run_edca.py`'s `pass_overall_secondary` half-span
proxy should be replaced with each floor system's actual catalogue secondary-beam spacing before the
candidate universe reaches `assembly_summary.py`, so the upstream eligibility screen and the downstream
selection logic use the same demand basis. This would need to be validated against the existing
Warneford/UCSB/Zeitz/MKA mass-calibration case studies before being adopted, per the standing rule in
`VALIDATION_FINDINGS.md` and `DEEP_VALIDATION_DIAGNOSTIC.md` that no change is accepted without a
before/after case-study comparison.

Also noted, not a code issue: `secondary_beam_depth_m` is not separately exposed in the production
export used here (the `beam_depth` column is shared/overwritten by whichever beam role was evaluated
last for a row) — `span_component_diagnostics.csv` records this field as equal to `beam_depth` with a
caveat rather than inventing a distinct value. If a future export adds a true
`secondary_beam_depth_m` column, the beam-geometry diagnostics (Figure 5) could be made section-specific
rather than using a length-normalized mass proxy.

---

## Answers to the two closing questions

**"Do the current broadly similar span-response curves arise primarily from correct structural
behavior, shared frame domination, or an implementation problem?"**

Primarily **shared frame domination**, and that domination is itself a direct, correct consequence of
**deliberate baseline experimental design** (one common square bay grid for every typology at a given
span, so the six "+Steel Frame" families' beam/column geometry inputs are legitimately identical) rather
than of a shared *implementation* bug. No implementation problem was confirmed. The one item flagged in
§7 is a plausible secondary contributor to *magnitude*, not to the overall shape-convergence pattern,
and was not confirmed. The apparent similarity in the originally-reviewed charts was amplified by (a) a
narrow, pre-divergence 6.6–9.5 m window and (b) viewing absolute rather than span-normalized carbon —
both of which this audit's Figure 10 corrects for, revealing genuine and substantial (0.9×–7.5×)
divergence across the full 4–16 m range.

**Strongest figures for the MSc dissertation (5–8, with the research claim each supports):**

1. **`10_main_thesis_figure_carbon_sensitivity.png`** (main thesis figure) — panel (b) is the single
   strongest piece of evidence that typologies *do* diverge once normalized and extended to 16 m;
   directly answers "is the tool actually homogenizing everything."
2. **`11_three_panel_contrasting_mechanisms.png`** — shows *why* three typologies diverge (floor-governed
   vs frame-growth vs stepwise-member-count-growth) in one figure with a shared frame-fraction axis;
   the clearest mechanism-level explanatory figure in the set.
3. **`04b_frame_fraction_vs_span_overlay.png`** (or the small-multiples version, `04_frame_fraction_component_shares.png`)
   — supports the "shared frame domination is real and smooth, not a discontinuity" claim in §8 directly.
4. **`03_span_elasticity_heatmap.png`** — supports the quantitative "stepwise/catalogue-controlled,
   super-proportional growth" claim in §9, and is the figure that best shows *where* (which spans) each
   typology is most span-sensitive.
5. **`07_transition_point_annotations.png`** — supports §5's claim that large jumps are legitimate,
   traceable discrete transitions rather than calculation artifacts; useful for a methods-appendix
   figure defending the pipeline's credibility.
6. **`08_low_carbon_frontier_annotated.png`** — supports the practical, design-facing claim ("which
   system should I use at span X") and shows the catalogue-feasibility-driven handoff between typologies
   described in §5.
7. **`06_column_diagnostics.png`** — supports §2.3's geometric-correctness claim (measured column
   density tracking the theoretical 1/L² reference line) — a good methods/validation-appendix figure.

---

## Deliverables produced by this task

- `span_audit_findings.md` — this report.
- `outputs/span_audit/span_component_diagnostics.csv` — per-span, per-representative-typology geometry
  and takeoff breakdown (9 typologies × all feasible spans, superset of the required 4/8/12/16 m
  checkpoints).
- `outputs/span_audit/span_transition_events.csv` — all 20 detected >15% mass jumps, classified by cause.
- `outputs/span_audit/span_typology_sensitivity.csv` — full 70-family × span sensitivity table (mass,
  carbon, component breakdown, frame_fraction, relative_mass, relative_carbon, local_carbon_elasticity).
- `outputs/span_audit/span_audit_figures/` — 11 figures (PNG + PDF, main and 3-panel figures also SVG).

No existing file in `outputs/` was modified or deleted. No production code, catalog, or control file was
changed.
