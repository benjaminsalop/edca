#!/usr/bin/env python3
"""Builds Kumar and Zeitz reconciliation tables using the generic
edca_code.scripts.core.reconciliation framework.

Both sources are flat whole-building/whole-bay totals with NO floor/beam/
column decomposition -- per this pass's explicit instruction, this script
does not manufacture a disaggregated comparison the source cannot support.
Kumar's source additionally mixes non-structural material lines (insulation,
gypsum, glazing, paint, ...) into the same BoM as structural ones; this
script sums only the STRUCTURAL-relevant reference rows (concrete, rebar,
CLT/glulam, structural steel) as the comparison total, explicitly excluding
non-structural finish/envelope rows, and documents that exclusion.

Reference values transcribed from
Structural_BoM_Validation_Comparison_Format_Final.xlsx sheets
Kumar_BoM_Comparison and Zeitz_Parking_Comparison.

Usage:
    python scripts/observation_mapping/build_kumar_zeitz_reconciliation.py kumar <mt|rc|steel> <summary.csv>
    python scripts/observation_mapping/build_kumar_zeitz_reconciliation.py zeitz <precast|cellular_steel|pt|mass_timber> <summary.csv>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

_T_TO_KG = 1000.0

# Kumar: structural-relevant rows only (t), excluding non-structural
# finish/envelope/insulation/paint/etc. line items also present in the sheet.
_KUMAR_TABLE = {
    "mt": {
        "structural_class": None,  # ambiguous per design_option_rules.csv
        "structural_rows_t": {
            "Concrete Benchmark USA 2500psi": 1373.76, "Concrete Benchmark 3000psi": 1160.62,
            "Cross Laminated Timber": 1972.39, "GluLam Sections": 454.43,
            "Hollow Structural Steel": 8.18, "Rebar/Rod/Light Sections": 41.83,
        },
    },
    "rc": {
        "structural_class": None,
        "structural_rows_t": {
            "8in CMU Block": 1442.73, "Concrete 4000psi": 744.91, "Concrete 5000psi": 3850.72,
            "Grout-Coarse": 477.83, "Mortar": 260.91, "Rebar/Rod/Light Sections": 487.31,
        },
    },
    "steel": {
        "structural_class": None,
        "structural_rows_t": {
            "Concrete 4000psi": 5891.58, "Concrete 5000psi": 320.61, "Galvanized Decking": 159.32,
            "Galvanized Studs": 25.47, "Rebar/Rod/Light Sections": 72.70,
            "Welded Wire Mesh": 20.71, "Wide Flange Sections": 701.13,
        },
    },
}

_ZEITZ_TABLE = {
    "precast": {"structural_class": None, "bay_weight_t": 319.0, "gross_area_m2": 12300.0, "bay_area_m2": 36.6 * 17.1,
                "scope": "3 storeys, 12,300 m2, span 17.1m, bay 36.6x17.1m, beam depth 813mm"},
    "cellular_steel": {"structural_class": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
                        "bay_weight_t": 172.0, "gross_area_m2": 13300.0, "bay_area_m2": 34.2 * 17.9,
                        "scope": "4 storeys, 13,300 m2, span 17.9m, bay 34.2x17.9m, beam depth 678mm"},
    "pt": {"structural_class": "CIP PT Flat Slab Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
           "bay_weight_t": 370.0, "gross_area_m2": 29100.0, "bay_area_m2": 35.8 * 18.5,
           "scope": "4 storeys, 29,100 m2, span 18.5m, bay 35.8x18.5m, beam depth 914mm"},
    "mass_timber": {"structural_class": None, "bay_weight_t": 231.0, "gross_area_m2": 19900.0, "bay_area_m2": 36.6 * 18.3,
                    "scope": "4 storeys, 19,900 m2, span 18.3m, bay 36.6x18.3m, beam depth 914mm"},
}

_MODEL_TOTAL_FIELDS = [
    "floor_concrete_mass_kg", "floor_rebar_mass_kg", "floor_steel_mass_kg", "floor_timber_mass_kg", "floor_pt_mass_kg",
    "primary_beam_concrete_mass_kg", "primary_beam_rebar_mass_kg", "primary_beam_steel_mass_kg", "primary_beam_timber_mass_kg",
    "secondary_beam_concrete_mass_kg", "secondary_beam_rebar_mass_kg", "secondary_beam_steel_mass_kg", "secondary_beam_timber_mass_kg",
    "column_concrete_mass_kg", "column_rebar_mass_kg", "column_steel_mass_kg", "column_timber_mass_kg",
]


def _whole_building_total(r: pd.Series) -> float:
    return sum(float(r.get(f)) for f in _MODEL_TOTAL_FIELDS if f in r.index and pd.notna(r.get(f)))


def _write_total_row(case_id: str, reference_boundary: str, reference_kg: float | None,
                      modeled_kg: float | None, out_path: Path, extra_notes: str = "") -> None:
    if reference_kg is not None and modeled_kg is not None and reference_kg != 0:
        signed = (modeled_kg - reference_kg) / reference_kg * 100.0
        status = "in_band" if abs(signed) <= 20.0 else "out_of_band"
    else:
        signed, status = None, "no_reference_value" if reference_kg is None else "no_modeled_value"
    row = {
        "case_id": case_id, "component": "whole_building_or_bay_total",
        "model_boundary": "Selected assembly's sum of all floor/beam/column concrete+rebar+steel+timber+PT mass fields.",
        "reference_boundary": reference_boundary,
        "boundaries_match": reference_kg is not None,
        "modeled_quantity": modeled_kg, "reference_quantity": reference_kg, "unit": "kg",
        "signed_error_pct": signed, "acceptance_status": status,
        "boundary_mismatch_reason": extra_notes,
    }
    pd.DataFrame([row]).to_csv(out_path, index=False)
    print(f"Wrote 1 row to {out_path}")


def main() -> None:
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} kumar|zeitz <variant> <summary.csv>", file=sys.stderr)
        sys.exit(1)
    source, variant, modeled_path = sys.argv[1].lower(), sys.argv[2].lower(), Path(sys.argv[3])
    df = pd.read_csv(modeled_path, low_memory=False)

    if source == "kumar":
        if variant not in _KUMAR_TABLE:
            print(f"FAIL: unknown Kumar variant '{variant}'", file=sys.stderr)
            sys.exit(1)
        spec = _KUMAR_TABLE[variant]
        ref_kg = sum(spec["structural_rows_t"].values()) * _T_TO_KG
        boundary = ("Kumar_BoM_Comparison structural-relevant rows only, EXCLUDING non-structural "
                    "finish/envelope/insulation rows also present in the source sheet: "
                    + ", ".join(spec["structural_rows_t"]))
        modeled_kg = None
        if spec["structural_class"]:
            matches = df[df["structural_class"] == spec["structural_class"]]
            if not matches.empty:
                modeled_kg = _whole_building_total(matches.iloc[0])
        out_path = modeled_path.parent / f"kumar_{variant}_component_reconciliation.csv"
        _write_total_row(f"Kumar_{variant}", boundary, ref_kg, modeled_kg, out_path,
                          extra_notes="" if spec["structural_class"] else
                          "No unique catalog structural_class per design_option_rules.csv (ambiguous "
                          "floor-type qualifier) -- reference-only, no modeled comparison possible this pass.")
    elif source == "zeitz":
        if variant not in _ZEITZ_TABLE:
            print(f"FAIL: unknown Zeitz variant '{variant}'", file=sys.stderr)
            sys.exit(1)
        spec = _ZEITZ_TABLE[variant]
        ref_kg = spec["bay_weight_t"] * _T_TO_KG
        boundary = f"Zeitz_Parking_Comparison 'Typical structural bay total weight' (single figure, " \
                   f"no component split) -- a PER-BAY quantity, not whole-garage. Scope: {spec['scope']}. " \
                   f"Modeled whole-garage total normalized to one typical bay: " \
                   f"whole_garage_kg / {spec['gross_area_m2']:.1f} m2 gross area x {spec['bay_area_m2']:.2f} m2 bay area."
        modeled_kg = None
        if spec["structural_class"]:
            matches = df[df["structural_class"] == spec["structural_class"]]
            if not matches.empty:
                whole_garage_kg = _whole_building_total(matches.iloc[0])
                modeled_kg = whole_garage_kg / spec["gross_area_m2"] * spec["bay_area_m2"]
        out_path = modeled_path.parent / f"zeitz_{variant}_component_reconciliation.csv"
        _write_total_row(f"Zeitz_{variant}", boundary, ref_kg, modeled_kg, out_path,
                          extra_notes="" if spec["structural_class"] else
                          "Catalog gap per design_option_rules.csv (no beam/floor family with adequate "
                          "capacity at this span) -- reference-only, no modeled comparison possible.")
    else:
        print("FAIL: source must be 'kumar' or 'zeitz'", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
