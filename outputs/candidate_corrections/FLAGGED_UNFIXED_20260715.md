# Flagged, not fixed — 2026-07-15

Documented per instruction; neither item is fixed in this or the preceding commit.

## 1. Sibling load-pass rescue path has the same unconverted depth read — FIXED, see correction 04

`_rc_slab_code_check_rows` (`edca_code/scripts/run_edca.py`, ~line 1219-1223) reads `slab_depth`/`overall_depth` the same way the pre-fix rebar override did:

```python
depth_col = "slab_depth" if "slab_depth" in d.columns else "overall_depth"
...
h_m = pd.to_numeric(pd.Series([row.get(depth_col)]), errors="coerce").iloc[0]
if pd.isna(h_m) or float(h_m) <= 0:
    continue
result = check_rc_beam(h_m=float(h_m), b_m=1.0, L_m=span_m, ...)
```

No conversion from the catalog's millimetre convention (275 for a 275mm slab) to metres. Same root defect as the one just fixed, in a sibling function in the same file.

**Why this is a stronger next production correction than empirical residual-chasing** (per the explicit framing of this task):
- **Generic**: applies to every beam-supported, non-PT RC floor row this rescue evaluates (`two_way_slab`, `solid_slab`), not scoped to any observation/case study.
- **Independently identified from code**: found by inspection while diagnosing the sibling rebar-override bug, not by searching for a residual to explain.
- **Dimensionally demonstrable**: `check_rc_beam(h_m=275.0, ...)` vs `check_rc_beam(h_m=0.275, ...)` is the same kind of before/after dimensional proof already produced for the rebar fix — trivial to reproduce for this function too.
- **Potentially responsible for broad feasibility changes**: unlike the rebar override (which only corrupts a *reported mass*), this function's return value feeds directly into `pass_total_load` (OR'd with the static catalog rating) — i.e. it can make an otherwise-failing floor row *pass* the load-feasibility gate. A ~275m effective depth trivially satisfies almost any moment/deflection check, so this rescue may currently be issuing false passes for genuinely inadequate depths across every case study and span that reaches it — a correctness question, not just a magnitude question, and with a blast radius closer to correction 01/02 (winner selection) than to correction 03 (a reported quantity). This is exactly why it was *not* bundled into 096074f: fixing it changes which floor systems compete and win, not just what one component's mass reads as, and needs its own isolated commit and full before/after manifest comparison.
- **Unrelated to reference-error fitting**: the diagnosis is purely dimensional/catalog-semantic, identical in kind to the two already-completed corrections this session.

Recommended as the next production correction, to be scoped, implemented, and evaluated in its own isolated commit following the same protocol as corrections 01-03.

## 2. Unrelated secondary-beam / CLT-panel tie noise — FIXED, see correction 05

Full 8-manifest regeneration for correction 03 showed non-deterministic winner swaps among near-identical CLT/timber floor sub-variants in `ucsb`, `mka`, and `kumar` (e.g. `sa_pine_clt_floor_088mm_ll4_continuous_span` <-> `sa_pine_clt_floor_088mm_ll4_cantilever`), present even though those manifests have no engineering relationship to the two-way-slab rebar fix. Total row and family *counts* were unchanged in every case — only which specific sub-variant within an already-tied carbon score won.

Investigated in a follow-up task and confirmed as the same root cause as W67's mass divergence: `build_assembly_rankings` (`edca_code/scripts/core/assembly_summary.py`) selected the best floor sub-variant via `grp.sort_values("carbon_per_m2").iloc[0]` with no secondary tie-break key and no explicit stable sort `kind` — an unresolved tie whenever multiple sub-variants of one physical product/depth (different load-rating rows only) share identical carbon. Fixed in correction 05 by adding an explicit, engineering-neutral secondary sort key (canonical variant ID, `kind="mergesort"`). Verified: 5 repeated live runs of the same commit were internally reproducible (this was never true per-process randomness), but the tie itself was genuinely unresolved (proven via input-row-order-dependence tests) and sensitive to incidental catalog/row-order differences between commits. Does not affect any calibration-set observation beyond W67 itself.
