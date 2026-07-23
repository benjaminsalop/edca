#!/usr/bin/env python3
"""Builds the Hawkins per-component reconciliation table using the generic
edca_code.scripts.core.reconciliation framework.

Reference values transcribed directly from
inputs/reference_workbooks/Structural_BoM_Validation_Comparison_Format_Final.xlsx,
sheet Hawkins_DLCA_Comparison (whole-building totals, tonnes). Source:
Hawkins et al. 2021, Structures, DOI 10.1016/j.istruc.2020.12.013, Table 1;
six-storey, 9m spans, 5 kN/m2 imposed load, GIA 8000 m2.

BOUNDARY CAVEAT: the source splits concrete by GRADE (C20/25 vs C32/40), not
by structural COMPONENT (floor vs beam vs column) -- EDCA has no
concrete-grade distinction and only reports one combined concrete mass per
component. This is a genuine, disclosed boundary mismatch: this script
compares the WHOLE-BUILDING TOTAL only (all concrete grades + reinforcement
+ steel/timber summed), never a fabricated per-component split the source
does not support.

Usage:
    python scripts/observation_mapping/build_hawkins_reconciliation.py <option concrete|steel|timber> \
        outputs/regression_check_hawkins_<option>_20260722/summary_assemblies_ranked_mass.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from edca_code.scripts.core.reconciliation import CombinedSpec, build_component_reconciliation

_T_TO_KG = 1000.0

_OPTION_TABLE = {
    "concrete": {
        "structural_class": "CIP Drop-Panel Slab Floor, RC Columns",
        "total_t": 15049.4,
        "components": ["C20/25 concrete", "C32/40 concrete", "Reinforcement"],
    },
    "steel": {
        "structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
        "total_t": 8840.7,
        "components": ["C20/25 concrete", "C32/40 concrete", "Reinforcement", "Profile decking", "Hot-rolled section"],
    },
    "timber": {
        "structural_class": "Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns",
        "total_t": 5085.5,
        "components": ["C20/25 concrete", "C32/40 concrete", "Reinforcement", "Hot-rolled section", "CLT", "Glulam"],
    },
}

_MODEL_TOTAL_FIELDS = [
    "floor_concrete_mass_kg", "floor_rebar_mass_kg", "floor_steel_mass_kg", "floor_timber_mass_kg",
    "primary_beam_concrete_mass_kg", "primary_beam_rebar_mass_kg", "primary_beam_steel_mass_kg", "primary_beam_timber_mass_kg",
    "secondary_beam_concrete_mass_kg", "secondary_beam_rebar_mass_kg", "secondary_beam_steel_mass_kg", "secondary_beam_timber_mass_kg",
    "column_concrete_mass_kg", "column_rebar_mass_kg", "column_steel_mass_kg", "column_timber_mass_kg",
]


def main() -> None:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <option concrete|steel|timber> <summary_assemblies_ranked_mass.csv>", file=sys.stderr)
        sys.exit(1)
    option, modeled_path = sys.argv[1].lower(), Path(sys.argv[2])
    if option not in _OPTION_TABLE:
        print(f"FAIL: unknown option '{option}'", file=sys.stderr)
        sys.exit(1)
    spec = _OPTION_TABLE[option]

    df = pd.read_csv(modeled_path, low_memory=False)
    matches = df[df["structural_class"] == spec["structural_class"]]
    if matches.empty:
        print(f"FAIL: no modeled row for structural_class '{spec['structural_class']}'", file=sys.stderr)
        sys.exit(1)
    modeled_row = matches.iloc[0]

    def _whole_building_total(r: pd.Series) -> float:
        return sum(float(r.get(f)) for f in _MODEL_TOTAL_FIELDS if f in r.index and pd.notna(r.get(f)))

    from edca_code.scripts.core.reconciliation import ComponentSpec
    # No per-component ComponentSpec rows here -- the source provides no
    # floor/beam/column split at all (concrete is split by GRADE, not by
    # component), so any disaggregation would be fabricated. Report the
    # whole-building total honestly as the only comparable quantity, plus
    # each source line item as a reference-only (unknown model boundary) row
    # for transparency about what the source DOES track.
    specs = [
        ComponentSpec(
            component=f"reference_line__{c.replace(' ', '_').replace('/', '_')}",
            reference_value=None, reference_unit="t",
            reference_boundary=f"Hawkins Table 1 reports '{c}' as a material-grade line item, not tied to "
                               f"a specific structural component (floor/beam/column) -- cannot be mapped to "
                               f"any single EDCA output field.",
            model_value_fn=lambda r: None, model_boundary="Not representable at this granularity.",
            boundary_known=False,
        )
        for c in spec["components"]
    ]
    combined = [CombinedSpec(
        component="whole_building_total", source_components=[],
        reference_value=spec["total_t"] * _T_TO_KG, reference_unit="kg",
        reference_boundary="Hawkins Table 1 TOTAL row (all concrete grades + reinforcement + "
                           "steel/timber summed), whole-building, 6 storeys, GIA 8000 m2.",
    )]
    # CombinedSpec sums named ComponentSpec components; since none exist here,
    # compute the whole-building total directly and inject it as a modeled value.
    out = build_component_reconciliation(case_id=f"Hawkins_{option}", modeled_row=modeled_row, specs=specs)
    total_row = {
        "case_id": f"Hawkins_{option}", "component": "whole_building_total",
        "model_boundary": f"Selected assembly's sum of all floor/beam/column concrete+rebar+steel+timber mass fields.",
        "reference_boundary": combined[0].reference_boundary,
        "boundaries_match": True,
        "modeled_quantity": _whole_building_total(modeled_row),
        "reference_quantity": combined[0].reference_value,
        "unit": "kg",
        "signed_error_pct": (_whole_building_total(modeled_row) - combined[0].reference_value) / combined[0].reference_value * 100.0,
        "acceptance_status": "in_band" if abs((_whole_building_total(modeled_row) - combined[0].reference_value) / combined[0].reference_value * 100.0) <= 20.0 else "out_of_band",
        "boundary_mismatch_reason": "",
    }
    out = pd.concat([out, pd.DataFrame([total_row])], ignore_index=True)
    out_path = modeled_path.parent / f"hawkins_{option}_component_reconciliation.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path}")


if __name__ == "__main__":
    main()
