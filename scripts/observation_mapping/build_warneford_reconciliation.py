#!/usr/bin/env python3
"""Builds the Warneford per-component reconciliation table using the generic
edca_code.scripts.core.reconciliation framework, for all 3 spans and every
typology present in the source workbook.

Reference values below are transcribed directly from
inputs/reference_workbooks/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx,
sheets `6.6x6.6`, `6.6x7.5`, `6.6x9.0`. CONFIRMED BY DIRECT CELL INSPECTION:
column C's own header is "Weight (1 level)" -- every component row
transcribed below (Slab, Slab rebar, Beams, Beam rebar, Columns, Column
rebar, tendon, screed, metal deck, ...) is a SINGLE-FLOOR quantity, not a
whole-building total (the components sum exactly to the option's own
"Weight (1 level)" total, e.g. RC Flat Slab: 3073+117+154+23=3367=C2).
EDCA's own modeled fields are WHOLE-BUILDING totals across NUM_FLOORS=3
(all 3 Warneford control files set NUM_FLOORS=3). This script multiplies
every transcribed reference figure by 3 for an apples-to-apples
whole-building comparison -- comparing the raw per-level figure against the
whole-building modeled figure would silently produce a spurious ~3x
"overage" on every component and every typology, which is exactly what an
earlier, uncorrected version of this script did.

IMPORTANT: this workbook's own "RC Waffle Slab" option is sourced from a
separate named external file ("Assumed in Granville calculation file",
row 17 note) -- flagged as a distinct provenance from the other rows, which
are the workbook's own formulae.

Usage:
    python scripts/observation_mapping/build_warneford_reconciliation.py \
        <span> outputs/regression_check_warneford_<span>_20260722/summary_assemblies_ranked_mass.csv

<span> is one of: 6.6, 7.5, 9.0
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from edca_code.scripts.core.reconciliation import (
    ComponentSpec, CombinedSpec, build_component_reconciliation,
)

_T_TO_KG = 1000.0
_NUM_FLOORS = 3  # all 3 Warneford control files set NUM_FLOORS: 3

# reference_value figures below are the sheet's own PER-LEVEL ("Weight (1
# level)") column, in tonnes, transcribed directly -- see docstring; this
# module scales them to whole-building at the point of use (build_specs_for_typology).
# structural_class below is this codebase's own manifest label for that
# typology (from scripts/observation_mapping/design_option_rules.csv).
_TYPOLOGY_TABLE = {
    "6.6": {
        "RC Flat Slab": {"structural_class": "CIP Flat Slab Floor, RC Columns",
                          "slab_concrete": 3073.0, "slab_rebar": 117.0, "columns_concrete": 154.0, "column_rebar": 23.0},
        "2Way RC Slab": {"structural_class": "CIP 2-Way Slab Floor, RC Primary Beams, RC Columns",
                          "slab_concrete": 2458.0, "slab_rebar": 79.0, "beam_concrete": 826.0, "beam_rebar": 76.0,
                          "columns_concrete": 154.0, "column_rebar": 23.0},
        "RC Waffle Slab": {"structural_class": "CIP Waffle Slab Floor, RC Columns", "provenance_caveat": True,
                            "slab_concrete": 3414.0, "slab_rebar": 171.0, "columns_concrete": 154.0, "column_rebar": 23.0},
        "PT Flat slab": {"structural_class": "CIP PT Flat Slab Floor, RC Columns",
                          "slab_concrete": 2731.0, "slab_rebar": 40.0, "slab_tendon": 57.0,
                          "columns_concrete": 154.0, "column_rebar": 23.0},
        "Composite Steel frame": {"structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                   "metal_deck": 63.0, "slab_concrete": 2162.0, "slab_rebar": 42.0,
                                   "primary_beam_steel": 125.0, "secondary_beam_steel": 280.0, "columns_steel": 30.0},
        "Steel with Hollow slabs": {"structural_class": "Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                     "slab_concrete": 1764.0, "slab_rebar": 120.0,
                                     "primary_beam_steel": 163.0, "secondary_beam_steel": 336.0, "columns_steel": 30.0},
        "Steel with CLT Slabs": {"structural_class": "Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                  "slab_timber": 529.0, "primary_beam_steel": 151.0, "secondary_beam_steel": 460.0,
                                  "columns_steel": 35.0, "screed": 939.0},
        "Glulam with CLT Slabs": {"structural_class": "Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns",
                                   "slab_timber": 318.0, "primary_beam_timber": 89.0, "secondary_beam_timber": 198.0,
                                   "columns_timber": 72.0, "screed": 939.0},
    },
    "7.5": {
        "RC Flat Slab": {"structural_class": "CIP Flat Slab Floor, RC Columns",
                          "slab_concrete": 3755.4, "slab_rebar": 143.957, "columns_concrete": 133.09, "column_rebar": 19.41},
        "2Way RC Slab": {"structural_class": "CIP 2-Way Slab Floor, RC Primary Beams, RC Columns",
                          "slab_concrete": 2731.2, "slab_rebar": 89.9, "beam_concrete": 959.8, "beam_rebar": 87.98,
                          "columns_concrete": 133.09, "column_rebar": 19.41},
        "RC Waffle Slab": {"structural_class": "CIP Waffle Slab Floor, RC Columns", "provenance_caveat": True,
                            "slab_concrete": 3641.6, "slab_rebar": 176.39, "columns_concrete": 133.09, "column_rebar": 19.41},
        "PT Flat slab": {"structural_class": "CIP PT Flat Slab Floor, RC Columns",
                          "slab_concrete": 3072.6, "slab_rebar": 51.21, "slab_tendon": 68.28,
                          "columns_concrete": 133.09, "column_rebar": 19.41},
        "Composite Steel frame": {"structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                   "metal_deck": 62.59, "slab_concrete": 2162.2, "slab_rebar": 42.06,
                                   "primary_beam_steel": 108.48, "secondary_beam_steel": 354.95, "columns_steel": 26.0},
        "Steel with Hollow slabs": {"structural_class": "Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                     "slab_concrete": 1763.9, "slab_rebar": 119.78,
                                     "primary_beam_steel": 150.32, "secondary_beam_steel": 338.07, "columns_steel": 26.0},
        "Steel with CLT Slabs": {"structural_class": "Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                  "slab_timber": 529.17, "primary_beam_steel": 203.02, "secondary_beam_steel": 673.90,
                                  "columns_steel": 30.0, "screed": 938.85},
        # No "Glulam with CLT Slabs" row exists on the 6.6x7.5 sheet.
    },
    "9.0": {
        "RC Flat Slab": {"structural_class": "CIP Flat Slab Floor, RC Columns",
                          "slab_concrete": 4438.2, "slab_rebar": 153.49, "columns_concrete": 120.31, "column_rebar": 17.55},
        "2Way RC Slab": {"structural_class": "CIP 2-Way Slab Floor, RC Primary Beams, RC Columns",
                          "slab_concrete": 3072.6, "slab_rebar": 102.42, "beam_concrete": 980.68, "beam_rebar": 89.90,
                          "columns_concrete": 120.31, "column_rebar": 17.55},
        "RC Waffle Slab": {"structural_class": "CIP Waffle Slab Floor, RC Columns", "provenance_caveat": True,
                            "slab_concrete": 4381.3, "slab_rebar": 182.08, "columns_concrete": 139.53, "column_rebar": 20.35},
        "PT Flat slab": {"structural_class": "CIP PT Flat Slab Floor, RC Columns",
                          "slab_concrete": 3755.4, "slab_rebar": 62.59, "slab_tendon": 79.66,
                          "columns_concrete": 120.31, "column_rebar": 17.55},
        "Composite Steel frame": {"structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                   "metal_deck": 62.59, "slab_concrete": 2162.2, "slab_rebar": 42.06,
                                   "primary_beam_steel": 119.73, "secondary_beam_steel": 455.83, "columns_steel": 27.12},
        "Steel with Hollow slabs": {"structural_class": "Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                     "slab_concrete": 1763.9, "slab_rebar": 119.77,
                                     "primary_beam_steel": 151.17, "secondary_beam_steel": 393.13, "columns_steel": 27.12},
        "Steel with CLT Slabs": {"structural_class": "Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                                  "slab_timber": 529.17, "primary_beam_steel": 128.43, "secondary_beam_steel": 947.31,
                                  "columns_steel": 27.12, "screed": 938.85},
        "Glulam with CLT Slabs": {"structural_class": "Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns",
                                   "slab_timber": 317.5, "primary_beam_timber": 84.5, "secondary_beam_timber": 291.08,
                                   "columns_timber": 68.68, "screed": 938.85},
    },
}

_MODEL_FIELD_MAP = {
    "slab_concrete": "floor_concrete_mass_kg", "slab_rebar": "floor_rebar_mass_kg",
    "slab_tendon": "floor_pt_mass_kg", "slab_timber": "floor_timber_mass_kg",
    "metal_deck": "floor_steel_mass_kg",
    "beam_concrete": "primary_beam_concrete_mass_kg", "beam_rebar": "primary_beam_rebar_mass_kg",
    "primary_beam_steel": "primary_beam_steel_mass_kg", "primary_beam_timber": "primary_beam_timber_mass_kg",
    "secondary_beam_steel": "secondary_beam_steel_mass_kg", "secondary_beam_timber": "secondary_beam_timber_mass_kg",
    "columns_concrete": "column_concrete_mass_kg", "column_rebar": "column_rebar_mass_kg",
    "columns_steel": "column_steel_mass_kg", "columns_timber": "column_timber_mass_kg",
    "screed": "floor_screed_mass_kg",
}


def _get(row: pd.Series, col: str) -> float | None:
    v = row.get(col)
    return None if v is None or pd.isna(v) else float(v)


def build_specs_for_typology(ref: dict) -> list[ComponentSpec]:
    specs: list[ComponentSpec] = []
    caveat = " PROVENANCE CAVEAT: sourced from a separate named external " \
             "calculation file ('Granville'), not this workbook's own formulae -- flagged, not excluded." \
        if ref.get("provenance_caveat") else ""
    for key, model_col in _MODEL_FIELD_MAP.items():
        if key not in ref:
            continue
        ref_kg_whole_building = ref[key] * _T_TO_KG * _NUM_FLOORS
        specs.append(ComponentSpec(
            component=key, reference_value=ref_kg_whole_building, reference_unit="kg",
            reference_boundary=f"Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx '{key}' row, "
                               f"'Weight (1 level)' column x {_NUM_FLOORS} floors = whole-building "
                               f"({ref[key]:.3f}t/level x {_NUM_FLOORS}).{caveat}",
            model_value_fn=(lambda mc: (lambda r: _get(r, mc)))(model_col),
            model_boundary=f"Selected assembly's {model_col}, whole-building.",
        ))
    return specs


def main() -> None:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <span 6.6|7.5|9.0> <summary_assemblies_ranked_mass.csv>", file=sys.stderr)
        sys.exit(1)
    span, modeled_path = sys.argv[1], Path(sys.argv[2])
    if span not in _TYPOLOGY_TABLE:
        print(f"FAIL: unknown span '{span}', expected one of {list(_TYPOLOGY_TABLE)}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(modeled_path, low_memory=False)
    all_rows = []
    for typology, ref in _TYPOLOGY_TABLE[span].items():
        sc = ref["structural_class"]
        matches = df[df["structural_class"] == sc]
        if matches.empty:
            print(f"WARNING: no modeled row for structural_class '{sc}' (typology '{typology}') -- skipping", file=sys.stderr)
            continue
        modeled_row = matches.iloc[0]
        out = build_component_reconciliation(
            case_id=f"Warneford_{span}/{typology}", modeled_row=modeled_row,
            specs=build_specs_for_typology(ref),
        )
        all_rows.append(out)

    if not all_rows:
        print("FAIL: no typologies matched any modeled structural_class", file=sys.stderr)
        sys.exit(1)

    result = pd.concat(all_rows, ignore_index=True)
    out_path = modeled_path.parent / f"warneford_{span}_component_reconciliation.csv"
    result.to_csv(out_path, index=False)
    print(f"Wrote {len(result)} rows to {out_path}")


if __name__ == "__main__":
    main()
