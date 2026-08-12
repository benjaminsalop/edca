"""Generate per-floor-system Hafez EDCA control files.

Fixes PM-08 / DEEP_VALIDATION_DIAGNOSTIC.md Investigation 1: the 4 existing
Hafez controls (one per grid x storey-count) run all concrete floor
candidates and let carbon-ranked selection pick ONE winning floor system,
so all three reference floor systems (flat slab, slab-on-beams, waffle) at
a given grid/storey end up compared against the same single EDCA run. This
produced the Hafez column "oversizing" pattern documented in
HAFEZ_COLUMN_RECONSTRUCTION.csv (+6% for the floor system the shared run
happened to model, +58-61% for the other two, entirely a mapping artefact).

This script writes 3 new control files per existing grid/storey combination
(12 total), each restricted via SYSTEM_FILTERS.FLOOR_TYPES to exactly one of
the catalog's EC floor_type values so each run models one floor system only:

    flat slab      -> floor_type: flat_slab
    slab-on-beams  -> floor_type: two_way_slab (beamed two-way RC slab)
    waffle slab    -> floor_type: waffle_slab

The 4 existing combined control files are left untouched (not deleted, not
edited) so nothing that already depends on them breaks; a one-line note is
prepended marking them superseded for per-floor-system comparison.
"""

from __future__ import annotations

from pathlib import Path

CONTROL_DIR = Path("setup/control_files")

# (base_filename_stem, project_name_suffix, num_floors, spans_range, span_label,
#  one_way_slab_min_span, one_way_beam_min_span, program_floor_max)
BASE_COMBOS = [
    ("hafez_5st_5m", "5-storey 5.0 x 5.0 m grid", 5, 5, 5, 5, 4),
    ("hafez_10st_5m", "10-storey 5.0 x 5.0 m grid", 10, 5, 5, 5, 9),
    ("hafez_5st_7p5m", "5-storey 7.0 x 7.5 m grid", 5, 7.5, 7, 7.5, 4),
    ("hafez_10st_7p5m", "10-storey 7.0 x 7.5 m grid", 10, 7.5, 7, 7.5, 9),
]

FLOOR_SYSTEMS = [
    ("flatslab", "flat slab", "flat_slab"),
    ("slabonbeams", "slab-on-beams", "two_way_slab"),
    ("waffle", "waffle slab", "waffle_slab"),
]

TEMPLATE = """\
# =============================================================================
# EDCA VALIDATION CONTROL FILE
# Generated 2026-08-01. Per-floor-system Hafez control (fixes PM-08 / Investigation 1
# in DEEP_VALIDATION_DIAGNOSTIC.md: the combined controls ran all concrete floor
# candidates and let carbon-ranked selection pick one system, so all 3 reference
# floor systems at this grid/storey were compared against the same single run.
# This control restricts SYSTEM_FILTERS.FLOOR_TYPES to exactly one floor system.
# Do not treat a PROVISIONAL control as a unique reconstruction of the source.
# =============================================================================
USE_CSV: false
DATA_DIR: "inputs"

PROJECT_NAME: "Hafez RC {grid_desc}, {system_label} only"
LOCATION: "Europe; Hafez et al. parametric case study"
UNIT: metric
CODE_FAMILY: EC
REGION: EU
FLOOR_PLATE:
  mode: dims
  area_per_floor:
  length: 35
  width: 15
FLOOR_TO_FLOOR_HEIGHT: 3.25
NUM_FLOORS: {num_floors}
INCLUDE_LATERAL_SYSTEM: false
IDEAL_COLUMN_SPACING:
NOTES: "Hafez et al. 2024 RC parametric case: 35 x 15 m floor plate, {num_floors} storeys, 3.25 m storey height, C30/37 baseline, published grid {grid_desc_short}. Paper loads: 2.5 kN/m2 superimposed dead load, 2.0 kN/m2 live load, 2.0 kN/m perimeter line load; self-weight by structural model. Restricted to the {system_label} floor system only (SYSTEM_FILTERS.FLOOR_TYPES: [{floor_type}]) so this run is comparable to exactly one of the paper's three floor-system alternatives, not a carbon-ranked winner across all three. Foundation is outside this EDCA gravity-frame control.{span_note}"

SPANS:
  mode: list
  range:
    - {spans_range}
  sweep: false
  step: 1.0
  edge_cantilever_max:

ONE_WAY_IRREGULAR: false
ONE_WAY_SLAB_MIN_SPAN: {one_way_slab_min_span}
ONE_WAY_BEAM_MIN_SPAN: {one_way_beam_min_span}
ONE_WAY_ORIENTATION: LENGTHWISE

DEPTH_LIMIT_ENABLED: false
DEPTH_LIMIT:
FIRE_RESISTANCE_PERIOD: 60

COLUMNS_BY_FLOOR: true
MOMENT_FRAME_COLUMNS: false
STEEL_BEAM_SLS_CHECKS: true
STEEL_BEAM_MAX_SPAN_DEPTH_RATIO: 16
STEEL_SECONDARY_BEAM_MAX_SPAN_DEPTH_RATIO: 12
STEEL_PRIMARY_BEAM_MOMENT_CAPACITY_FACTOR: 1.0
STEEL_SECONDARY_BEAM_MOMENT_CAPACITY_FACTOR: 0.75
STEEL_BEAM_INCLUDE_SELF_WEIGHT: true
RC_BEAM_SPAN_DEPTH_CHECKS: true
RC_BEAM_MAX_SPAN_DEPTH_RATIO: 12
RC_SECONDARY_BEAM_MAX_SPAN_DEPTH_RATIO: 12
FIRE_RESISTANCE_MINIMA: true

FACTORED_LOADS: false
PROGRAM:
  - floors: [0, {program_floor_max}]
    occupancy: residential
PROGRAM_DEFAULT: residential

RESULTS_SCOPE: PER_ROW

SYSTEM_FILTERS:
  FLOOR_TYPES: ["{floor_type}"]
"""

SUPERSEDE_NOTE = (
    "# NOTE (2026-08-01): superseded for per-floor-system comparison. This control "
    "runs all concrete floor candidates and reports one carbon-ranked winner; the "
    "reference sheet has 3 floor systems (flat slab, slab-on-beams, waffle) per "
    "grid/storey. Use the *_flatslab / *_slabonbeams / *_waffle sibling controls "
    "instead when comparing against a specific floor-system row (PM-08 / "
    "DEEP_VALIDATION_DIAGNOSTIC.md Investigation 1). Not deleted or edited "
    "otherwise; kept for any use that genuinely wants the unrestricted sweep.\n"
)


def main() -> None:
    for stem, grid_desc, num_floors, spans_range, one_way_slab, one_way_beam, program_max in BASE_COMBOS:
        # grid_desc looks like "5-storey 5.0 x 5.0 m grid" -> short form "5.0 x 5.0 m"
        grid_desc_short = " ".join(grid_desc.split(" ")[1:-1])
        span_note = (
            " EDCA uses 7.5 m as the scalar governing span; the paper's orthogonal "
            "7.0 m direction is retained in ONE_WAY_SLAB_MIN_SPAN and notes."
            if spans_range == 7.5
            else ""
        )

        base_path = CONTROL_DIR / f"control_file_{stem}.yaml"
        if base_path.exists():
            text = base_path.read_text()
            if "superseded for per-floor-system comparison" not in text:
                base_path.write_text(SUPERSEDE_NOTE + text)

        for suffix, system_label, floor_type in FLOOR_SYSTEMS:
            out_path = CONTROL_DIR / f"control_file_{stem}_{suffix}.yaml"
            content = TEMPLATE.format(
                grid_desc=grid_desc,
                grid_desc_short=grid_desc_short,
                num_floors=num_floors,
                spans_range=spans_range,
                one_way_slab_min_span=one_way_slab,
                one_way_beam_min_span=one_way_beam,
                program_floor_max=program_max,
                system_label=system_label,
                floor_type=floor_type,
                span_note=span_note,
            )
            out_path.write_text(content)
            print("wrote", out_path)


if __name__ == "__main__":
    main()
