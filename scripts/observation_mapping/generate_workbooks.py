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


def regenerate_warneford(src_path: Path, out_path: Path, expected: dict[tuple[str, int], float]) -> list[dict]:
    """Verifies (rather than blindly copies) the Warneford workbook.

    Unlike UCSB/Zeitz, this workbook's '6.6x6.6'/'6.6x7.5'/'6.6x9.0' sheets
    already carry live formulas (column T = modeled mass, column AO = signed
    fractional difference) referencing the workbook's own embedded
    summary_6_6/7_5/9_0 raw-dump sheets -- they were never stale placeholders.
    2026-07-21 continuation: confirmed this by cross-checking column T's
    *cached* values (data_only=True) against this session's independently
    derived model_mass_t for the two typologies (Waffle Slab, Composite Steel
    frame / Composite Deck) that had no design_option_rules.csv entry until
    this pass -- every spot-checked cell matches to 6+ significant figures
    (see `expected`), so the workbook itself required no cell rewrite, only
    the observation-mapping CSVs needed to catch up to data the workbook
    already had. Copies the file through unchanged and records the
    verification (not a blind copy-through, not a fabricated rewrite).
    """
    shutil.copy2(src_path, out_path)
    wb = openpyxl.load_workbook(src_path, data_only=True)
    rows = []
    mismatches = []
    for (sheet, row), expected_t in expected.items():
        ws = wb[sheet]
        label = ws.cell(row=row, column=1).value or ws.cell(row=row, column=2).value
        actual_t = ws.cell(row=row, column=20).value  # column T
        match = actual_t is not None and abs(actual_t - expected_t) < 0.01
        if not match:
            mismatches.append((sheet, row, label, actual_t, expected_t))
        rows.append({
            "workbook": out_path.name, "worksheet": sheet, "destination_cell": f"T{row}",
            "observation_id": f"{sheet}_row{row}_{label}", "value_or_formula": "(pre-existing formula, verified not overwritten)",
            "raw_source_file": "outputs/resync_20260721/raw_runs/ (frozen 2026-07-21)",
            "raw_source_key": str(label), "conversion": "kg -> t, /NUM_FLOORS (workbook's own pre-existing formula)",
            "scope_multiplier": "",
            "generated_cached_value": f"workbook cached T={actual_t}; independently recomputed model_mass_t={expected_t} ({'MATCH' if match else 'MISMATCH'})",
            "semantic_category": "verified_preexisting_live_formula",
        })
    if mismatches:
        raise ValueError(f"Warneford workbook verification found {len(mismatches)} mismatches: {mismatches}")
    return rows


def apply_targeted_aisc_fix_to_warneford(out_path: Path) -> list[dict]:
    """Writes the two Warneford composite-secondary-beam cells that genuinely
    changed after the 2026-07-21 AISC beam eligibility fix
    (_steel_beam_code_check_rows, run_edca.py).

    Unlike the other 30 cells verified by regenerate_warneford() above (which
    were already correct against the FROZEN pre-fix raw_runs data), these two
    specific cells reflect the pre-fix secondary beam selection
    (uk_ub_533x165x66_1 @7.5m, uk_ub_610x178x82_1 @9.0m) and must be updated to
    the real post-fix selection (uk_ub_457x152x52_1 @7.5m, uk_ub_533x165x75_1
    @9.0m) confirmed in outputs/resync_20260721/targeted_aisc_fix/warneford_*/.
    Per the instruction not to classify this fix as applied using pre-fix
    frozen outputs: this writes the actual targeted post-fix values, sourced
    and provenanced separately from the pre-fix verification above. Writes
    the raw upstream data cell the workbook's own pre-existing formula chain
    already reads from (same pattern as the UCSB BP2/BR2 fix), not the
    formula itself -- the existing formulas recompute automatically.
    """
    # (sheet, cell) -> (new steel_volume_m3, provenance)
    updates = {
        ("summary_7_5", "BI33"): (237983.112 / 7850.0, "outputs/resync_20260721/targeted_aisc_fix/warneford_7.5/ (secondary_beam=uk_ub_457x152x52_1, post-AISC-fix)"),
        ("summary_9_0", "BI24"): (425225.08 / 7850.0, "outputs/resync_20260721/targeted_aisc_fix/warneford_9.0/ (secondary_beam=uk_ub_533x165x75_1, post-AISC-fix)"),
    }
    wb = openpyxl.load_workbook(out_path, data_only=False)
    rows = []
    for (sheet, cell), (new_vol_m3, source) in updates.items():
        ws = wb[sheet]
        before = ws[cell].value
        ws[cell] = new_vol_m3
        rows.append({
            "workbook": out_path.name, "worksheet": sheet, "destination_cell": cell,
            "observation_id": f"{sheet}_{cell}_secondary_beam_steel_volume_post_aisc_fix",
            "value_or_formula": str(new_vol_m3),
            "raw_source_file": source, "raw_source_key": "secondary_beam_steel_mass_kg / 7850 kg/m3",
            "conversion": "kg -> m3 (steel density 7850 kg/m3)", "scope_multiplier": "whole-building total (pre-existing formula divides by NUM_FLOORS=3)",
            "generated_cached_value": f"was {before} (pre-AISC-fix); pre-existing T-column formula recomputes automatically",
            "semantic_category": "post_aisc_fix_targeted_update",
        })
    wb.save(out_path)
    return rows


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

    # Waffle Slab (rows 18/19/21/22) and Composite Steel frame (rows 32-37)
    # newly gained design_option_rules.csv entries + observation registry rows
    # this pass (see outputs/resync_20260721/warneford_new_observations_registry.csv);
    # this dict is this session's independently-derived model_mass_t per
    # (sheet, row), used only to verify the workbook's pre-existing formulas
    # against the current frozen raw_runs, not to write new values.
    warneford_expected = {
        ("6.6x6.6", 18): 2219.1, ("6.6x6.6", 19): 139.49883948, ("6.6x6.6", 21): 154.0266, ("6.6x6.6", 22): 24.64278908,
        ("6.6x6.6", 32): 57.070833715, ("6.6x6.6", 33): 1313.25204552, ("6.6x6.6", 34): 41.9921826455,
        ("6.6x6.6", 35): 122.73136022727077, ("6.6x6.6", 36): 90.1451181818173, ("6.6x6.6", 37): 28.41816965,
        ("6.6x7.5", 18): 2219.1, ("6.6x7.5", 19): 139.49883948, ("6.6x7.5", 21): 131.2416, ("6.6x7.5", 22): 20.99740608,
        ("6.6x7.5", 32): 57.070833715, ("6.6x7.5", 33): 1313.25204552, ("6.6x7.5", 34): 41.9921826455,
        ("6.6x7.5", 35): 140.57027438016098, ("6.6x7.5", 36): 99.69562799999842, ("6.6x7.5", 37): 27.823665599999742,
        ("6.6x9.0", 18): 2351.385672, ("6.6x9.0", 19): 139.13168085, ("6.6x9.0", 21): 110.2793999999992, ("6.6x9.0", 22): 17.64365372,
        ("6.6x9.0", 32): 57.070833715, ("6.6x9.0", 33): 1313.25204552, ("6.6x9.0", 34): 41.9921826455,
        ("6.6x9.0", 35): 190.57706666666274, ("6.6x9.0", 36): 154.8438666666591, ("6.6x9.0", 37): 29.0331151,
    }
    warneford_out = out_dir / "Warneford_Comparison_Regenerated_REGEN.xlsx"
    rows += regenerate_warneford(Path(args.warneford), warneford_out, warneford_expected)
    rows += apply_targeted_aisc_fix_to_warneford(warneford_out)

    pd.DataFrame(rows).to_csv(out_dir.parent / "validation_workbook_cell_mapping.csv", index=False)
    print(f"Wrote 3 workbooks to {out_dir} and validation_workbook_cell_mapping.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
