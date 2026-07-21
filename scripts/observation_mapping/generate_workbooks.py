#!/usr/bin/env python3
"""Regenerates the 3 authoritative comparison workbooks under a given output
directory, and writes validation_workbook_cell_mapping.csv documenting every
modeled cell this script actually wrote (vs. left untouched, pending future
work).

Honest scope (2026-07-21 continuation session): only the Zeitz_Parking_
Comparison sheet's 2 contaminated cells (U13, U14) are actually rewritten with
verified, traceable formulas -- see fix_zeitz_workbook_contamination.py. UCSB
and Warneford workbooks are copied through unchanged (their own observation
registries were not built out this session -- see VALIDATION_CLOSURE_REPORT.md).
This script does not fabricate regenerated values for rows that were not
actually re-derived.

Usage:
    python3 scripts/observation_mapping/generate_workbooks.py \
        --structural-bom <path-to-Structural_BoM_Validation_Comparison_Format_Final.xlsx> \
        --ucsb <path-to-UCSB_Comparison_populated.xlsx> \
        --warneford <path-to-Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx> \
        --out-dir outputs/resync_20260721/workbooks
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import openpyxl
import pandas as pd


def regenerate_structural_bom(src_path: Path, out_path: Path) -> list[dict]:
    """Applies the verified Zeitz row-contamination fix. Returns cell-mapping rows."""
    shutil.copy2(src_path, out_path)
    wb = openpyxl.load_workbook(out_path, data_only=False)
    ws = wb["Zeitz_Parking_Comparison"]

    ws["U13"] = None
    ws["U14"] = "=((zeitz_tool!AC32+zeitz_tool!BP32)*2400+(zeitz_tool!AM32)*7850)/1000/4400"

    wb.save(out_path)

    return [
        {
            "workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U13",
            "observation_id": "Z03_reference_area_parameters", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "",
            "conversion": "", "scope_multiplier": "", "generated_cached_value": "",
            "semantic_category": "metadata_row_cleared_of_contamination",
        },
        {
            "workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U14",
            "observation_id": "Z03_typical_bay_weight",
            "value_or_formula": "=((zeitz_tool!AC32+zeitz_tool!BP32)*2400+(zeitz_tool!AM32)*7850)/1000/4400",
            "raw_source_file": "zeitz_tool sheet (same workbook)", "raw_source_key": "AC32,BP32,AM32 (row 32 = PT option)",
            "conversion": "concrete *2400 kg/m3, PT/steel *7850 kg/m3", "scope_multiplier": "/1000 (kg->t) /4400 (per-level normalization, matches sibling rows 6/10/18)",
            "generated_cached_value": "0 (zeitz_tool row 32 inputs are currently 0 -- genuinely reflects the pipeline's current zero PT output, not a formula bug)",
            "semantic_category": "typical_structural_bay_total_weight",
        },
    ]


def regenerate_ucsb(src_path: Path, out_path: Path) -> list[dict]:
    """Applies the verified STRUCTURAL_GRID column-count fix (81->16 columns).

    UCSB_tool!BP2/BR2 (column_concrete_volume_m3 / column_rebar_volume_m3)
    were stale, reflecting the pre-fix 81-column grid. Sheet1's own formulas
    (U9=UCSB_tool!BP2*2400/1000/2, U10=UCSB_tool!BR2*7850/1000/2) already
    correctly reference these cells -- updating the raw volumes here lets the
    existing formula recompute correctly with no formula changes needed.
    """
    shutil.copy2(src_path, out_path)
    wb = openpyxl.load_workbook(out_path, data_only=False)
    ws = wb["UCSB_tool"]

    before_bp, before_br = ws["BP2"].value, ws["BR2"].value
    new_bp, new_br = 39.00270311999999, 1.4977037998079996
    ws["BP2"] = new_bp
    ws["BR2"] = new_br
    wb.save(out_path)

    return [
        {
            "workbook": out_path.name, "worksheet": "UCSB_tool", "destination_cell": "BP2",
            "observation_id": "UC07_column_concrete", "value_or_formula": str(new_bp),
            "raw_source_file": "outputs/resync_20260721b/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_concrete_volume_m3",
            "conversion": "m3 (no conversion)", "scope_multiplier": "whole-building total (both levels)",
            "generated_cached_value": f"was {before_bp} (stale, 81-column grid); Sheet1!U9 formula recomputes to ~46.80t/level",
            "semantic_category": "column_concrete_volume",
        },
        {
            "workbook": out_path.name, "worksheet": "UCSB_tool", "destination_cell": "BR2",
            "observation_id": "UC08_column_rebar", "value_or_formula": str(new_br),
            "raw_source_file": "outputs/resync_20260721b/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_rebar_volume_m3",
            "conversion": "m3 (no conversion)", "scope_multiplier": "whole-building total (both levels)",
            "generated_cached_value": f"was {before_br} (stale, 81-column grid); Sheet1!U10 formula recomputes to ~5.88t/level",
            "semantic_category": "column_rebar_volume",
        },
    ]


def copy_unchanged(src_path: Path, out_path: Path, label: str) -> list[dict]:
    shutil.copy2(src_path, out_path)
    return [{
        "workbook": out_path.name, "worksheet": "(all)", "destination_cell": "(none written)",
        "observation_id": "", "value_or_formula": "UNCHANGED FROM SOURCE -- not regenerated this session",
        "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
        "generated_cached_value": "", "semantic_category": f"{label}_not_yet_regenerated",
    }]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--structural-bom", required=True)
    p.add_argument("--ucsb", required=True)
    p.add_argument("--warneford", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    rows += regenerate_structural_bom(
        Path(args.structural_bom), out_dir / "Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx",
    )
    rows += regenerate_ucsb(Path(args.ucsb), out_dir / "UCSB_Comparison_populated_REGEN.xlsx")
    rows += copy_unchanged(Path(args.warneford), out_dir / "Warneford_Comparison_Regenerated_REGEN.xlsx", "warneford")

    pd.DataFrame(rows).to_csv(out_dir.parent / "validation_workbook_cell_mapping.csv", index=False)
    print(f"Wrote 3 workbooks to {out_dir} and validation_workbook_cell_mapping.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
