# Phase 1 — Baseline freeze

**Baseline commit:** `87ba17d21e934e3e676e3d19ec3c6adc5d64e076`
**Candidate branch:** `candidate/production-model-improvement-20260715` (branched from the commit above; the existing release and `main` are untouched)

## Pipeline execution status at the baseline commit

- `PYTHONPATH=. python3 -m pytest tests -q` → **244 passed, 0 failed.**
- `python3 scripts/run_final_manifests.py --out-root outputs/candidate_baseline_20260715` (all 8 case-study manifests, `--no-sweep`, matching the frozen release's own invocation) → **all 8 processes exited 0**, but only **6 of 8** produced a `summary_assemblies_ranked_mass.csv`:
  - `warneford_6.6`, `warneford_7.5`, `ucsb`, `mka`, `kumar`, `zeitz`: succeeded, non-empty winners.
  - `warneford_9.0`, `hawkins`: **zero winning assemblies** ("No passing floor variants found; skipping assembly ranking").
- This 2-case outage is confirmed **pre-existing**, not introduced by this session: the already-committed frozen copy at `outputs/final_runs/warneford_9.0` and `outputs/final_runs/hawkins` has the same missing `summary_assemblies_ranked_mass.csv`. So "confirm the raw pipeline runs using the repaired runtime state" is true in the sense that the pipeline runs to completion (exit 0, no crash) on all 8 manifests from a clean checkout — the ControlFile `setattr`-on-slotted-dataclass crash documented in the prior release's `KNOWN_ISSUES.md` is gone — but 2 of 8 manifests produce no usable assembly output at all.

## Blocker discovered: missing intermediate mapping file

The standard row-level regeneration path (`scripts/build_final_observation_table.py`) requires `outputs/calibration_prep/calibrated_predictions.csv` (obs_id → case_study/component/material_class/ref_mass_t/**floor_variant/beam_variant/secondary_beam_variant/column_variant**/mass_column_used). **This file does not exist anywhere in the repository, any branch, or any of the other agent worktrees checked.** Without it there is no way to recover which specific assembly (floor+beam+secondary_beam+column identity) each of the 98 observations in `outputs/calibration_v1/final_observation_status_matrix.csv` is supposed to be matched against in a fresh manifest — the identity mapping, not just the reference mass, is missing.

Consequence: **exact row-level lineage regeneration from fresh manifests was not possible this session** for the full 98-row/34-row-calibration-set observation table. This is itself a first-class finding (see Phase 2 item 6) — the calibration workflow currently has a hard dependency on an ungenerated, uncommitted artifact.

What **was** independently confirmed and used instead, to ground Phase 2/3 diagnosis without touching validation-only reference numbers:
- `outputs/calibration_v1/final_observation_status_matrix.csv` — authoritative obs_id → case_study/component/material_class/**final_status** mapping (does not require regeneration; it is a ground-truth/reference-side artifact, not a model-output artifact).
- `calibration_specs/calibration_v1_parameter_spec.json` — authoritative calibration-set definition: `fitting_population_statuses = [calibration_included, included_after_boundary_transformation]` (34 rows total), `validation_statuses = [validation_only]` (58 rows, **never used to select any change below**), acceptance band `[-20%, +10%]`.
- Direct instrumentation of the production pipeline's own intermediate CSVs (`components/floor/summary_ranked_all.csv`, `summary_assemblies_ranked_mass.csv`) to establish ground truth about *why* specific manifests/components fail, independent of any reference mass.

## Calibration-set composition (34 rows, from the spec/status-matrix — reference-side data only)

| manifest_run | column | floor_slab | secondary_beam | other |
|---|---|---|---|---|
| warneford_6.6 | W03,W09,W14,W20,W23,W27 | W01,W16 | W19,W22,W26 | |
| warneford_7.5 | W31,W37,W42,W48,W51 | W33,W39,W44 | W47,W50 | |
| warneford_9.0 | W57,W62,W68,W71,W75 | W53,W59,W64 | W67,W70,W74 | |
| hawkins | | | | H02 (beam_timber_combined) |
| mka | | | | MK04 (pt_tendon) |

11 of these 34 rows (all of warneford_9.0's column/floor_slab/secondary_beam rows) were **completely unreachable** at baseline because of the warneford_9.0 outage above — not "in band" or "out of band", simply absent from any model output. That is the primary target of Correction 01 (see below).
