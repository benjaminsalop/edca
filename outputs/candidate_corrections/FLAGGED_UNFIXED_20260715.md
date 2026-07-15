# Flagged, not fixed — 2026-07-15

Documented per instruction; neither item is fixed in this or the preceding commit.

## 1. Sibling load-pass rescue path has the same unconverted depth read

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

## 2. Unrelated secondary-beam / CLT-panel tie noise

Full 8-manifest regeneration for correction 03 showed non-deterministic winner swaps among near-identical CLT/timber floor sub-variants in `ucsb`, `mka`, and `kumar` (e.g. `sa_pine_clt_floor_088mm_ll4_continuous_span` <-> `sa_pine_clt_floor_088mm_ll4_cantilever`), present even though those manifests have no engineering relationship to the two-way-slab rebar fix. Total row and family *counts* are unchanged in every case — only which specific sub-variant within an already-tied carbon score wins. This indicates a **pre-existing tie-break instability** (not caused by any correction made this session) in how the optimizer orders near-equal-carbon rows, most likely floating-point-order-sensitive or dependent on an unstable sort key. Not investigated further — flagged for a future session; does not affect any calibration-set observation (confirmed: only W67, a `Steel with Hollow slabs` secondary-beam row, showed any calibration-set-side movement, and that movement was itself this same tie-break noise, not a substantive effect).
