#!/usr/bin/env python3
"""Builds the UCSB per-component reconciliation table using the generic
edca_code.scripts.core.reconciliation framework (replaces the old one-off
outputs/resync_20260721/validation_ucsb_decomposition.csv format).

Reference values and boundaries below are taken directly from
inputs/reference_workbooks/UCSB_Comparison_populated.xlsx, sheet
UCSB_Source_Inputs (rows 2-15, the ONLY primary-source material breakdown
in the workbook -- UCSB_Project_Assumptions has no numeric load or material
field, and UCSB_tool is a pasted copy of EDCA's own modeled output, not
independent source data).

Key finding this reconciliation makes explicit: every "Reinf" row in
UCSB_Source_Inputs (Foundation, Floor, Wall, Column, Beam) uses Material
Category "reinf_imperial" with Material ID "r_60" or "r_80" -- ordinary
mild reinforcing steel grades. There is NO "pt"/tendon material category
anywhere in the source's Superstructure line items. This is direct,
primary-source evidence that PT tendon steel is OUTSIDE the reference's
Floor Rebar boundary (50.8 kip) -- not merely undocumented, but
categorically absent from the source's own material taxonomy for this
building. Modeled PT tendon mass is therefore reported as a separate,
informational-only row with boundary_known=False (no reference figure to
compare against), never added into the floor-rebar comparison.

Usage:
    python scripts/observation_mapping/build_ucsb_reconciliation.py \
        outputs/ucsb_short_span_diagnostic_20260722/summary_assemblies_ranked_mass.csv

Modeled input must be a summary_assemblies_ranked_mass.csv-style file (one
row per structural_class) from a UCSB run. This script is diagnostic
tooling, not part of the pipeline itself.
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

_DENSITY_KG_M3 = 2400.0
_FT3_PER_M3 = 35.3146667
_KIP_PER_KG = 0.00220462262
_STRUCTURAL_CLASS = "CIP PT Flat Slab Floor, RC Primary Beams, RC Columns"


def _kg_to_ft3(kg: float | None) -> float | None:
    return None if kg is None else kg / _DENSITY_KG_M3 * _FT3_PER_M3


def _kg_to_kip(kg: float | None) -> float | None:
    return None if kg is None else kg * _KIP_PER_KG


def _get(row: pd.Series, col: str) -> float | None:
    v = row.get(col)
    return None if pd.isna(v) else float(v)


def build_ucsb_specs() -> list[ComponentSpec]:
    return [
        ComponentSpec(
            component="floor_concrete", reference_value=9150.0, reference_unit="ft3",
            reference_boundary="UCSB_Source_Inputs row 4: 'Superstructure - Floor', Volume, "
                               "concrete_imperial/c_5000-00-FA/SL, whole-building (2 floors).",
            model_value_fn=lambda r: _kg_to_ft3(_get(r, "floor_concrete_mass_kg")),
            model_boundary="Selected assembly's floor_concrete_mass_kg, whole-building GFA-scaled.",
        ),
        ComponentSpec(
            component="floor_mild_reinforcement", reference_value=50.8, reference_unit="kip",
            reference_boundary="UCSB_Source_Inputs row 5: 'Superstructure - Floor', Weight, "
                               "reinf_imperial/r_60 (Grade 60 mild rebar). No PT/tendon material "
                               "category exists anywhere in the source's Superstructure rows.",
            model_value_fn=lambda r: _kg_to_kip(_get(r, "floor_rebar_mass_kg")),
            model_boundary="Selected assembly's floor_rebar_mass_kg (mild reinforcement only, "
                           "excludes floor_pt_mass_kg).",
        ),
        ComponentSpec(
            component="floor_pt_tendon_steel", reference_value=None, reference_unit="kip",
            reference_boundary="Not reported: no PT/tendon material category exists in "
                               "UCSB_Source_Inputs. Reference building is labeled 'PT Flat slab' "
                               "(Sheet1 A2) but its material takeoff never itemizes tendon steel "
                               "separately from mild reinforcement -- either genuinely untracked by "
                               "this simplified whole-building takeoff, or folded into a category "
                               "this reconciliation cannot resolve from the source alone.",
            model_value_fn=lambda r: _kg_to_kip(_get(r, "floor_pt_mass_kg")),
            model_boundary="Selected assembly's floor_pt_mass_kg (informational only).",
            boundary_known=False,
            boundary_mismatch_reason="Source has no PT/tendon material category to compare against; "
                                      "reported for transparency, not scored.",
        ),
        ComponentSpec(
            component="primary_beam_concrete", reference_value=1630.0, reference_unit="ft3",
            reference_boundary="UCSB_Source_Inputs row 10: 'Superstructure - Beam', Volume, "
                               "concrete_imperial/c_5000-00-FA/SL, whole-building.",
            model_value_fn=lambda r: _kg_to_ft3(_get(r, "primary_beam_concrete_mass_kg")),
            model_boundary="Selected assembly's primary_beam_concrete_mass_kg, whole-building.",
        ),
        ComponentSpec(
            component="primary_beam_reinforcement", reference_value=9.1, reference_unit="kip",
            reference_boundary="UCSB_Source_Inputs row 11: 'Superstructure - Beam', Weight, "
                               "reinf_imperial/r_60, whole-building.",
            model_value_fn=lambda r: _kg_to_kip(_get(r, "primary_beam_rebar_mass_kg")),
            model_boundary="Selected assembly's primary_beam_rebar_mass_kg, whole-building.",
        ),
        ComponentSpec(
            component="secondary_beam_concrete", reference_value=None, reference_unit="ft3",
            reference_boundary="Not reported: source has no separate secondary-beam line item "
                               "(one-way band framing has no secondary beams by definition).",
            model_value_fn=lambda r: _kg_to_ft3(_get(r, "secondary_beam_concrete_mass_kg")),
            model_boundary="Selected assembly's secondary_beam_concrete_mass_kg (expected 0/absent "
                           "for a one-way primary-band topology).",
            boundary_known=False,
        ),
        ComponentSpec(
            component="secondary_beam_reinforcement", reference_value=None, reference_unit="kip",
            reference_boundary="Not reported: same as secondary_beam_concrete.",
            model_value_fn=lambda r: _kg_to_kip(_get(r, "secondary_beam_rebar_mass_kg")),
            model_boundary="Selected assembly's secondary_beam_rebar_mass_kg.",
            boundary_known=False,
        ),
        ComponentSpec(
            component="column_concrete", reference_value=1410.0, reference_unit="ft3",
            reference_boundary="UCSB_Source_Inputs row 8: 'Superstructure - Column', Volume, "
                               "concrete_imperial/c_6000-00-FA/SL, whole-building.",
            model_value_fn=lambda r: _kg_to_ft3(_get(r, "column_concrete_mass_kg")),
            model_boundary="Selected assembly's column_concrete_mass_kg, whole-building "
                           "(STRUCTURAL_GRID column_span_m=10.1m override applied -> 16 columns).",
        ),
        ComponentSpec(
            component="column_reinforcement", reference_value=23.5, reference_unit="kip",
            reference_boundary="UCSB_Source_Inputs row 9: 'Superstructure - Column', Weight, "
                               "reinf_imperial/r_80, whole-building.",
            model_value_fn=lambda r: _kg_to_kip(_get(r, "column_rebar_mass_kg")),
            model_boundary="Selected assembly's column_rebar_mass_kg, whole-building.",
        ),
        ComponentSpec(
            component="wall_concrete", reference_value=6160.0, reference_unit="ft3",
            reference_boundary="UCSB_Source_Inputs row 6: 'Superstructure - Wall', Volume, "
                               "concrete_imperial/c_6000-00-FA/SL, whole-building.",
            model_value_fn=lambda r: _kg_to_ft3(_get(r, "lateral_concrete_mass_kg")),
            model_boundary="Selected assembly's lateral_concrete_mass_kg, whole-building.",
        ),
        ComponentSpec(
            component="wall_reinforcement", reference_value=91.3, reference_unit="kip",
            reference_boundary="UCSB_Source_Inputs row 7: 'Superstructure - Wall', Weight, "
                               "reinf_imperial/r_80, whole-building.",
            model_value_fn=lambda r: _kg_to_kip(_get(r, "lateral_rebar_mass_kg")),
            model_boundary="Selected assembly's lateral_rebar_mass_kg, whole-building.",
        ),
        ComponentSpec(
            component="structural_steel", reference_value=19.2 + 8.33 + 137.2 + 40.0, reference_unit="kip",
            reference_boundary="UCSB_Source_Inputs rows 12-15: Roof Column/Brace/Beam steel + "
                               "Bridge Beam steel -- a SEPARATE roof/bridge structural zone, not "
                               "the main 2-floor gravity frame this assembly models.",
            model_value_fn=lambda r: None,
            model_boundary="EDCA has no output field for a separate roof/bridge steel zone distinct "
                           "from the main gravity frame -- not representable, not a missing capability "
                           "for the modeled zone.",
            boundary_known=False,
            boundary_mismatch_reason="Reference scope (roof + inter-building bridge) falls entirely "
                                      "outside the 2-floor gravity-frame boundary this assembly represents.",
        ),
        ComponentSpec(
            component="timber", reference_value=None, reference_unit="kip",
            reference_boundary="Not applicable: source records no timber material category.",
            model_value_fn=lambda r: None, model_boundary="Not applicable (RC/PT structural system).",
            boundary_known=False,
        ),
        ComponentSpec(
            component="precast", reference_value=None, reference_unit="kip",
            reference_boundary="Not applicable: source records no precast material category.",
            model_value_fn=lambda r: None, model_boundary="Not applicable (cast-in-place structural system).",
            boundary_known=False,
        ),
    ]


def build_ucsb_combined_specs() -> list[CombinedSpec]:
    return [
        CombinedSpec(
            component="combined_slab_and_beam_concrete",
            source_components=["floor_concrete", "primary_beam_concrete"],
            reference_value=9150.0 + 1630.0, reference_unit="ft3",
            reference_boundary="Sum of UCSB_Source_Inputs rows 4 + 10 (Floor + Beam concrete). "
                               "Shown ADDITIONALLY to the disaggregated rows above -- never a "
                               "substitute for reporting floor and beam concrete separately.",
        ),
    ]


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <summary_assemblies_ranked_mass.csv>", file=sys.stderr)
        sys.exit(1)
    modeled_path = Path(sys.argv[1])
    df = pd.read_csv(modeled_path, low_memory=False)
    matches = df[df["structural_class"] == _STRUCTURAL_CLASS]
    if matches.empty:
        print(f"FAIL: no '{_STRUCTURAL_CLASS}' row in {modeled_path}", file=sys.stderr)
        sys.exit(1)
    modeled_row = matches.iloc[0]

    out = build_component_reconciliation(
        case_id="UCSB", modeled_row=modeled_row,
        specs=build_ucsb_specs(), combined_specs=build_ucsb_combined_specs(),
    )
    out_path = modeled_path.parent / "ucsb_component_reconciliation.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
