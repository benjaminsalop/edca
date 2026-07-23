# UCSB short-span PT handoff

- Source commit: `9a1fd39a3e33d66a22aa7dc33d5e99d214d74ae5`
- Parent commit: `73b64cff72a6bb3d55f851ed92efb3da06673c50`
- Branch: `codex/ucsb-short-span-pt`
- Patch: populated after commit as `ucsb_short_span_pt.patch`

## Scope and evidence

`UCSB_Source_Inputs` records separate whole-building quantities: floor concrete
9,150 cf, floor reinforcement 50.8 kip, beam concrete 1,630 cf, and beam
reinforcement 9.1 kip. `UCSB_Project_Assumptions` labels the program
Residential, but does not contain a live-load input. The requested source
validation load is 100 psf, which maps to the existing `Assembly_ASCE` preset
(20 psf SDL + 100 psf LL); the UCSB control now names that preset explicitly.

The workbook does not identify whether its 50.8 kip floor-reinforcement field
includes prestressing strand. Therefore comparisons must be reported both as
mild reinforcement only and as mild-plus-PT steel; no source basis supports
forcing either boundary.

## Beam-count hand check (not a calibration)

Using workbook plan dimensions 108.0 ft by 104.75 ft and the control's 13.42
ft grid: ceil(108/13.42)=9 bays and ceil(104.75/13.42)=8 bays. A one-way band
layout has 9 grid lines x 104.75 ft = 942.75 ft/level, two levels = 1,885.5 ft.
The new integral 14x18 in band reports only its net 10 in drop below an 8 in
slab: 14/12 x 10/12 = 0.97222 ft2. Its two-level concrete takeoff is therefore
1,833 cf, ratio 1.12 to the workbook 1,630 cf. This is close enough to show
that oversized sections/two-way topology, rather than a factor-of-two count,
caused the prior extreme quantity; exact reconciliation still requires the
source's actual beam-line layout.

For comparison, a two-way grid has (10 x 104.75 + 9 x 108) = 2,019.5
ft/level, 4,039 ft/two levels. The old 14x30 gross section (2.91667 ft2)
produces 11,780 cf, 7.23x the reference. The new one-way net-band calculation
has no duplicate perimeter, primary/secondary, level, or GFA multiplier.

## Code check

At 13.42 ft with 20 psf SDL and 100 psf LL, the existing RC beam check for the
14x18 in gross section reports: support moment 66.887 kNm, interior shear
97.187 kN, required longitudinal steel 489.662 mm2, L/d 10.234, limit 34.641,
and `success=True` / `deflection_pass=True`.

## Files and tests

- `setup/control_files/control_file_ucsb.yaml` — explicit 100 psf load preset.
- `edca_code/scripts/run_edca.py` — derived 7--9 in PT band topology and 14x18
  short-span net-band section, intended 8--18 ft range.
- `edca_code/scripts/core/assembly_summary.py` — intended-span/transfer-beam
  eligibility guard and topology-aware beam counting.
- `tests/test_ucsb_short_span_pt_guards.py` — occupancy no-fallback, net section,
  topology, and transfer-selection guards.

Targeted commands run:

```sh
PYTHONPATH=. pytest -q tests/test_ucsb_short_span_pt_guards.py \
  tests/test_pt_primary_beam_derived_span_eligibility.py \
  tests/test_ucsb_structural_grid_column_fix.py
```

No full pipeline or 19-control run was executed.
