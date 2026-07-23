#!/usr/bin/env python3
"""Builds the MKA per-component reconciliation table (Designs A-D) using the
generic edca_code.scripts.core.reconciliation framework.

Reference values transcribed directly from
inputs/reference_workbooks/Structural_BoM_Validation_Comparison_Format_Final.xlsx,
sheet MKA_CISC_Comparison (whole-building "Weight (total)" column, tonnes).

IMPORTANT BOUNDARY CAVEAT (source limitation, not a modeling error): this
sheet does NOT break out reinforcement as a separate line item anywhere --
every "Concrete ..." row's mass already includes its own rebar. This is a
genuinely different boundary from Warneford/UCSB (which report concrete and
rebar separately) and must not be papered over: every concrete-bearing
component below is compared as a COMBINED (concrete+rebar) quantity against
the model's concrete+rebar sum, not concrete alone. Foundation (Mat
Foundation, Spread Footings) and basement-level components (Concrete
Basement Walls) are common to all 4 designs and fall outside this
codebase's above-grade gravity-frame + lateral-system scope -- reported as
unknown_boundary/not-modeled, not silently included or excluded.

Usage:
    python scripts/observation_mapping/build_mka_reconciliation.py <design A|B|C|D> \
        outputs/regression_check_mka_<design>_20260722/summary_assemblies_ranked_mass.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from edca_code.scripts.core.reconciliation import ComponentSpec, build_component_reconciliation

_T_TO_KG = 1000.0

# Every value is whole-building, tonnes, concrete+rebar combined (see docstring).
_DESIGN_TABLE = {
    "A": {
        "structural_class": None,  # ambiguous per design_option_rules.csv -- ties to no unique catalog assembly
        "floor_combined": 1623.50,  # "Floors-NLT&Plywood"
        "primary_beam_combined": 303.02,  # "Glulam Beam"
        "columns_combined": 304.60,  # "Concrete Columns" (design-specific, differs from C/D)
        "shear_walls_combined": 2510.19, "basement_walls_combined": 697.27,
        "topping_combined": 3039.54, "slab_on_grade_combined": 664.90,
        "mat_foundation_combined": 16407.96, "spread_footings_combined": 24914.70,
    },
    "B": {
        "structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
        "floor_combined": 316.62,  # "Concrete (slab on metal deck)"
        "steel_frame_combined": 443.78,  # "Steel Beams and Columns" (beams+columns not separated)
        "fireproofing": 487.79,
        "shear_walls_combined": 2510.19, "basement_walls_combined": 697.27,
        "slab_on_grade_combined": 664.90,
        "mat_foundation_combined": 16407.96, "spread_footings_combined": 24914.70,
    },
    "C": {
        "structural_class": "CIP PT Flat Slab Floor, RC Columns",
        "floor_combined": 9422.57,  # "Post-Tensioned Concrete Slabs"
        "floor_topping_combined": 2241.66,  # "Mild Reinforced Concrete Slabs" (topping over PT slab)
        "columns_combined": 1167.02,  # "Concrete Columns"
        "shear_walls_combined": 2510.19, "basement_walls_combined": 697.27,
        "slab_on_grade_combined": 664.90,
        "mat_foundation_combined": 16407.96, "spread_footings_combined": 24914.70,
    },
    "D": {
        # CORRECTED 2026-07-23: source is a beamless flat plate (MKA_Davies_2017_Case_Study.pdf
        # p.7 design text + p.12 Figure 5 caption: "MILD REINFORCED FLAT PLATE SLAB", no beam
        # element). See scripts/observation_mapping/design_option_rules.csv for full rationale.
        "structural_class": "CIP Flat Slab Floor, RC Columns",
        "floor_combined": 14019.87,  # "Mild Reinforced Concrete Slabs"
        "columns_combined": 1167.02,
        "shear_walls_combined": 2510.19, "basement_walls_combined": 697.27,
        "slab_on_grade_combined": 664.90,
        "mat_foundation_combined": 16407.96,
        # No "Spread Footings" row reported for Design D per source extraction.
    },
}

_BOUNDARY_NOTES = {
    "shear_walls_combined": "Concrete Shear Walls -- lateral system, common to all 4 designs.",
    "basement_walls_combined": "Concrete Basement Walls -- below-grade, outside this codebase's above-grade scope.",
    "slab_on_grade_combined": "Slab on Grade -- ground-bearing, not a suspended floor this codebase models.",
    "mat_foundation_combined": "Mat Foundation -- substructure, outside above-grade gravity-frame scope.",
    "spread_footings_combined": "Spread Footings -- substructure, outside above-grade gravity-frame scope.",
    "topping_combined": "Topping Slab over the NLT floor system (Design A only).",
    "floor_topping_combined": "Mild-reinforced topping slab over the PT slab (Design C only) -- separate from the PT slab itself.",
    "fireproofing": "Steel Spray Fireproofing (Design B only) -- not a structural material this codebase models.",
}

_NOT_MODELED = {
    "shear_walls_combined", "basement_walls_combined", "slab_on_grade_combined",
    "mat_foundation_combined", "spread_footings_combined", "fireproofing",
    "topping_combined", "floor_topping_combined",
}

_MODEL_COMBINED_FIELDS = {
    "floor_combined": ("floor_concrete_mass_kg", "floor_rebar_mass_kg"),
    "primary_beam_combined": ("primary_beam_timber_mass_kg",),  # glulam -- no rebar to add
    "steel_frame_combined": ("primary_beam_steel_mass_kg", "secondary_beam_steel_mass_kg", "column_steel_mass_kg"),
    "columns_combined": ("column_concrete_mass_kg", "column_rebar_mass_kg"),
}


def _sum_fields(row: pd.Series, fields: tuple[str, ...]) -> float | None:
    vals = [row.get(f) for f in fields if f in row.index and pd.notna(row.get(f))]
    return sum(vals) if vals else None


def build_specs(design: dict) -> list[ComponentSpec]:
    specs: list[ComponentSpec] = []
    for key, ref_t in design.items():
        if key == "structural_class" or not isinstance(ref_t, (int, float)):
            continue
        ref_kg = ref_t * _T_TO_KG
        not_modeled = key in _NOT_MODELED
        boundary = _BOUNDARY_NOTES.get(
            key, "MKA_CISC_Comparison whole-building figure; concrete+rebar combined "
                 "(source does not separate reinforcement -- see module docstring)."
        )
        model_fields = _MODEL_COMBINED_FIELDS.get(key)
        specs.append(ComponentSpec(
            component=key, reference_value=None if not_modeled else ref_kg, reference_unit="kg",
            reference_boundary=boundary,
            model_value_fn=(lambda mf: (lambda r: _sum_fields(r, mf) if mf else None))(model_fields),
            model_boundary=("Not modeled: outside this codebase's above-grade gravity-frame + lateral scope."
                            if not_modeled else
                            f"Selected assembly's {' + '.join(model_fields)} (concrete+rebar combined, "
                            f"matching the source's own non-disaggregated boundary)." if model_fields else
                            "No direct model field for this source line item."),
            boundary_known=not not_modeled and model_fields is not None,
        ))
    return specs


def main() -> None:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <design A|B|C|D> <summary_assemblies_ranked_mass.csv>", file=sys.stderr)
        sys.exit(1)
    design_key, modeled_path = sys.argv[1].upper(), Path(sys.argv[2])
    if design_key not in _DESIGN_TABLE:
        print(f"FAIL: unknown design '{design_key}'", file=sys.stderr)
        sys.exit(1)
    design = _DESIGN_TABLE[design_key]
    sc = design.get("structural_class")

    df = pd.read_csv(modeled_path, low_memory=False)
    if sc is None:
        print(f"NOTE: Design {design_key} has no unique catalog structural_class per "
              f"design_option_rules.csv (ambiguous NLT analog) -- reference-only rows, "
              f"no modeled comparison possible this pass.", file=sys.stderr)
        modeled_row = pd.Series(dtype=float)
    else:
        matches = df[df["structural_class"] == sc]
        if matches.empty:
            print(f"FAIL: no modeled row for structural_class '{sc}'", file=sys.stderr)
            sys.exit(1)
        modeled_row = matches.iloc[0]

    out = build_component_reconciliation(case_id=f"MKA_Design_{design_key}", modeled_row=modeled_row, specs=build_specs(design))
    out_path = modeled_path.parent / f"mka_design_{design_key.lower()}_component_reconciliation.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path}")


if __name__ == "__main__":
    main()
