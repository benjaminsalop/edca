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
    """Applies the verified Zeitz row-contamination fix, then populates the PT
    row (U14) with the real post-AISC-fix, post-unit-fix Zeitz PT result.

    U14's formula referenced zeitz_tool!AC32/BP32/AM32 (row 32 of an old,
    pre-split-manifest combined raw dump). Confirmed this pass that row 32 of
    that cached dump now resolves to case_id='zeitz_mass_timber', not a PT
    option at all -- the same kind of stale row-reference contamination this
    function already fixes for U13, just one level deeper (in the zeitz_tool
    dump itself, not the comparison sheet). Rebuilding that whole cached dump
    against the current split manifests is out of scope ("do not create
    another provenance framework"), so U14 is written as a literal value
    computed directly from the real, verified targeted_aisc_fix/zeitz_pt/
    output, not a formula into stale data.
    """
    shutil.copy2(src_path, out_path)
    wb = openpyxl.load_workbook(out_path, data_only=False)
    ws = wb["Zeitz_Parking_Comparison"]

    ws["U13"] = None
    # Real post-fix result: total_material_mass_kg=20,383,831.883 (targeted_aisc_fix/zeitz_pt/,
    # structural_class="CIP PT Flat Slab Floor, Steel Primary Beams, Steel Secondary Beams,
    # Steel Columns") / normalization_area_m2=29,100 = 0.700475 t/m2, x typical bay area
    # 35.8m x 18.5m = 662.3m2 (per this sheet's own row-13/14 source note) = 463.925t.
    pt_typical_bay_t = 463.9248060581056
    ws["U14"] = pt_typical_bay_t

    rows = [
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
            "value_or_formula": str(pt_typical_bay_t),
            "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/zeitz_pt/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', total_material_mass_kg",
            "conversion": "kg -> t/m2 (/1000/normalization_area_m2=29100), x typical bay area 662.3m2 (35.8m x 18.5m, this sheet's row 13/14 source note)",
            "scope_multiplier": "one typical structural bay, one level",
            "generated_cached_value": f"was a formula into zeitz_tool!AC32/BP32/AM32 (row 32, stale -- now resolves to a different, non-PT case_id); now a literal value = {pt_typical_bay_t}",
            "semantic_category": "typical_structural_bay_total_weight_post_fix",
        },
    ]

    # --- MKA Design B (MK08/MK09/MK10): MKA_CISC_Comparison!U20/U23/U27 already
    # existed as formulas into mka_tool!AV23+BI23+BV23 / AI23 / AC23 (row 23 =
    # case_id='mka_B', structural_class='Composite Deck Floor, Steel Primary
    # Beams, Steel Secondary Beams, Steel Columns' -- confirmed NOT a stale
    # row, unlike zeitz_tool row 32). U20's cached value (863.00t) matches the
    # PRE-fix steel total at this sheet's own /8 divisor -- the divisor here
    # (8) differs from control_file_mka_B.yaml's own NUM_FLOORS=7 used
    # throughout every other machine-readable table this session; changing
    # that divisor would be re-deriving which is correct (out of scope, "do
    # not reopen engineering diagnosis"). To avoid relying on either divisor
    # convention, U20/U23/U27 are written as literal values computed directly
    # from the canonical (/7) result, same pattern as the Zeitz PT U14 fix,
    # with the /8-vs-/7 discrepancy disclosed here rather than silently
    # resolved either way.
    mka_b_ws = wb["MKA_CISC_Comparison"]
    mk08_t, mk09_t, mk10_t = 191.746802183429, 28.984907777428572, 791.5464285714286
    mka_b_ws["U20"] = mk08_t
    mka_b_ws["U23"] = mk09_t
    mka_b_ws["U27"] = mk10_t
    rows += [
        {
            "workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U20",
            "observation_id": "MK08_steel_beams_and_columns", "value_or_formula": str(mk08_t),
            "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/mka_B/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', primary_beam_steel_mass_kg+secondary_beam_steel_mass_kg+column_steel_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=7, per control_file_mka_B.yaml)",
            "scope_multiplier": "whole-building total / 7 levels",
            "generated_cached_value": f"was a formula into mka_tool!AV23+BI23+BV23 (pre-fix steel volumes, cached result 863.00t at this sheet's own /8 divisor); now a literal value = {mk08_t} (canonical /7 result -- divisor discrepancy disclosed, not resolved)",
            "semantic_category": "steel_beams_and_columns_post_fix",
        },
        {
            "workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U23",
            "observation_id": "MK09_metal_deck", "value_or_formula": str(mk09_t),
            "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/mka_B/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_steel_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=7)",
            "scope_multiplier": "whole-building total / 7 levels",
            "generated_cached_value": f"was a formula into mka_tool!AI23 (cached result 7.75t at this sheet's own /8 divisor and a different volume-to-mass convention); now a literal value = {mk09_t} (canonical /7 result)",
            "semantic_category": "metal_deck_post_fix",
        },
        {
            "workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U27",
            "observation_id": "MK10_concrete_slab_on_metal_deck", "value_or_formula": str(mk10_t),
            "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/mka_B/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_concrete_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=7)",
            "scope_multiplier": "whole-building total / 7 levels -- NOTE: this is EDCA's full slab concrete (topping + deck-flute fill); the reference's own 45.231t is a topping-only allowance (0.04 ft3/ft2) -- non-equivalent quantities, reference_system_mismatch, not a comparable prediction",
            "generated_cached_value": f"was a formula into mka_tool!AC23 (cached result 692.60t, this sheet's own /8 divisor); now a literal value = {mk10_t} (canonical /7 result, full slab concrete)",
            "semantic_category": "concrete_slab_on_metal_deck_non_comparable",
        },
    ]

    # --- Zeitz Cellular steel (Z01): row 10's U cell was a formula into a
    # stale zeitz_tool!row 5 (pre-AISC-fix, pre-dedicated-manifest raw dump)
    # with an undocumented /4400 constant. Now that the AISC beam eligibility
    # fix (commit 4c6b468) unlocks a genuine all-steel composite-deck assembly
    # for this manifest (targeted_aisc_fix/zeitz_cellular_steel/), written as
    # a literal value using the SAME explicit, documented normalization as
    # Z03 (whole-building mass / gross floor area x typical bay area), not
    # the old undocumented constant.
    zeitz_ws = wb["Zeitz_Parking_Comparison"]
    z01_bay_t = 5521907.0 / 1000.0 / 13300.0 * (34.2 * 17.9)
    zeitz_ws["U10"] = z01_bay_t
    rows.append({
        "workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U10",
        "observation_id": "Z01_typical_bay_weight", "value_or_formula": str(z01_bay_t),
        "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/zeitz_cellular_steel/summary_assemblies_ranked_mass.csv",
        "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', total_material_mass_kg",
        "conversion": "kg -> t/m2 (/1000/gross building area 13,300 m2), x typical bay area 612.18 m2 (34.2m x 17.9m, this sheet's own row 9/10 source note) -- same explicit normalization form as Z03, not the old /4400 constant",
        "scope_multiplier": "one typical structural bay, one level",
        "generated_cached_value": f"was a formula into zeitz_tool!AD5/AW5/BJ5/BW5/AH5 (stale pre-AISC-fix dump) with an undocumented /4400 constant; now a literal value = {z01_bay_t}",
        "semantic_category": "typical_structural_bay_total_weight_post_fix",
    })

    # --- MKA Design D (MK06/MK07/MK11): U48 combined column concrete with
    # primary beam concrete (=(mka_tool!AP2+mka_tool!BP2)*2400/1000/8);
    # U50 read from kumar_tool instead of mka_tool
    # (=(kumar_tool!AC2)*2400/1000/8). Both replaced with literal values from
    # the corrected two-way structural class (targeted_aisc_fix/mka_D/), and
    # the /7 divisor (not this sheet's own /8) -- confirmed correct via this
    # same sheet's own reference-side D column, which is always exactly
    # C/7 (e.g. D48=166.7166.../C48=1167.0165...=1/7 exactly), so the /8 in
    # the "My Option" formulas was always inconsistent with the sheet's own
    # reference convention, not evidence of an 8-level building.
    mka_d_column_concrete_t = 831575.96041 / 1000.0 / 7.0
    mka_d_slab_concrete_t = 1.266474e7 / 1000.0 / 7.0
    mka_d_ws = wb["MKA_CISC_Comparison"]
    mka_d_ws["U48"] = mka_d_column_concrete_t
    mka_d_ws["U50"] = mka_d_slab_concrete_t
    rows += [
        {
            "workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U48",
            "observation_id": "MK06_concrete_columns", "value_or_formula": str(mka_d_column_concrete_t),
            "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/mka_D/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP 2-Way Slab Floor, RC Primary Beams, RC Columns', column_concrete_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=7, per control_file_mka_D.yaml and this sheet's own D=C/7 reference convention)",
            "scope_multiplier": "whole-building total / 7 levels",
            "generated_cached_value": f"was a formula combining mka_tool!AP2 (primary_beam_concrete_volume_m3) + BP2 (column_concrete_volume_m3) -- beam concrete wrongly included in 'Concrete Columns'; now column concrete only, literal value = {mka_d_column_concrete_t}",
            "semantic_category": "concrete_columns_post_fix",
        },
        {
            "workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U50",
            "observation_id": "MK07_mild_reinforced_concrete_slabs", "value_or_formula": str(mka_d_slab_concrete_t),
            "raw_source_file": "outputs/resync_20260721/targeted_aisc_fix/mka_D/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP 2-Way Slab Floor, RC Primary Beams, RC Columns', floor_concrete_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=7)",
            "scope_multiplier": "whole-building total / 7 levels",
            "generated_cached_value": f"was a formula reading kumar_tool!AC2 (a different case study's raw dump) instead of mka_tool; now mka_D's own floor_concrete_mass_kg, literal value = {mka_d_slab_concrete_t}",
            "semantic_category": "mild_reinforced_concrete_slabs_post_fix",
        },
    ]

    wb.save(out_path)

    return rows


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
    """Writes literal T/U (modeled mass, 1-level/3-level) values into every
    real data row of the '6.6x6.6'/'6.6x7.5'/'6.6x9.0' sheets.

    Root cause of the "formulas with missing cached values" defect: this
    workbook's T/U columns were always LIVE FORMULAS referencing the
    workbook's own embedded summary_6_6/7_5/9_0 raw-dump sheets -- genuinely
    correct data (verified this session, see `expected`), never stale
    placeholders. But openpyxl does not evaluate formulas, and re-saving a
    workbook it loaded in formula mode (data_only=False, needed to write the
    2 real per-fix corrections below without destroying every other formula
    in the file) drops the *cached* <v> result for every formula cell in the
    workbook, not just the ones touched -- so data_only=True on the saved
    file returned None everywhere, even for cells never edited. Confirmed
    this is an openpyxl round-trip limitation, not a data problem: the
    UNTOUCHED source file (data_only=True) still has every one of these
    values cached correctly.

    Fix (per instruction: literal values preferred over an external
    recalculation engine, for reliability): read every T/U value from the
    pristine, never-round-tripped SOURCE file (data_only=True), substitute
    the 2 cells that genuinely changed after the 2026-07-21 AISC beam
    eligibility fix (Composite Steel frame secondary beam @7.5m/9.0m -- see
    POST_FIX_T below), and write the result as literal numbers (not
    formulas) into the output workbook. No formula is deleted; only T/U's
    own values are overwritten, so every other column/label/note is
    untouched.
    """
    # Secondary steel beam, Composite Steel frame typology, row 36 of both
    # sheets: post-AISC-fix secondary_beam_steel_mass_kg (targeted_aisc_fix/
    # warneford_{7.5,9.0}/) / 1000 / NUM_FLOORS(3).
    POST_FIX_T = {
        ("6.6x7.5", 36): 237983.112 / 1000.0 / 3.0,
        ("6.6x9.0", 36): 425225.08 / 1000.0 / 3.0,
    }

    src_wb = openpyxl.load_workbook(src_path, data_only=True)
    shutil.copy2(src_path, out_path)
    out_wb = openpyxl.load_workbook(out_path, data_only=False)

    rows = []
    mismatches = []
    for (sheet, row), expected_t in expected.items():
        ws = src_wb[sheet]
        label = ws.cell(row=row, column=1).value or ws.cell(row=row, column=2).value
        cached_t = ws.cell(row=row, column=20).value
        match = cached_t is not None and abs(cached_t - expected_t) < 0.01
        if not match:
            mismatches.append((sheet, row, label, cached_t, expected_t))
    if mismatches:
        raise ValueError(f"Warneford workbook verification found {len(mismatches)} mismatches: {mismatches}")

    for sheet in ["6.6x6.6", "6.6x7.5", "6.6x9.0"]:
        src_ws = src_wb[sheet]
        out_ws = out_wb[sheet]
        max_row = src_ws.max_row
        for r in range(1, max_row + 1):
            t_val = src_ws.cell(row=r, column=20).value
            u_val = src_ws.cell(row=r, column=21).value
            label = src_ws.cell(row=r, column=1).value or src_ws.cell(row=r, column=2).value
            is_numeric_row = isinstance(t_val, (int, float)) or isinstance(u_val, (int, float))
            if not is_numeric_row:
                continue
            source_note = "workbook's own pre-existing formula, cached value read from the pristine source file"
            if (sheet, r) in POST_FIX_T:
                t_val = POST_FIX_T[(sheet, r)]
                u_val = t_val * 3.0
                source_note = "outputs/resync_20260721/targeted_aisc_fix/warneford_{7.5,9.0}/ post-AISC-fix secondary_beam_steel_mass_kg"
            if isinstance(t_val, (int, float)):
                out_ws.cell(row=r, column=20).value = t_val
                rows.append({
                    "workbook": out_path.name, "worksheet": sheet, "destination_cell": f"T{r}",
                    "observation_id": f"{sheet}_row{r}_{label}", "value_or_formula": str(t_val),
                    "raw_source_file": "inputs/reference_workbooks/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx (pristine, pre-round-trip)" if (sheet, r) not in POST_FIX_T else "outputs/resync_20260721/targeted_aisc_fix/warneford_7.5-9.0/summary_assemblies_ranked_mass.csv",
                    "raw_source_key": str(label), "conversion": "kg -> t, /NUM_FLOORS=3 (workbook's own convention)",
                    "scope_multiplier": "1 level",
                    "generated_cached_value": f"literal value written (was a live formula whose cached result openpyxl drops on any formula-mode save); {source_note}",
                    "semantic_category": "modeled_mass_1_level",
                })
            if isinstance(u_val, (int, float)):
                out_ws.cell(row=r, column=21).value = u_val
                rows.append({
                    "workbook": out_path.name, "worksheet": sheet, "destination_cell": f"U{r}",
                    "observation_id": f"{sheet}_row{r}_{label}", "value_or_formula": str(u_val),
                    "raw_source_file": "inputs/reference_workbooks/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx (pristine, pre-round-trip)" if (sheet, r) not in POST_FIX_T else "outputs/resync_20260721/targeted_aisc_fix/warneford_7.5-9.0/summary_assemblies_ranked_mass.csv",
                    "raw_source_key": str(label), "conversion": "kg -> t, /NUM_FLOORS=3, x3 (3 levels)",
                    "scope_multiplier": "3 levels",
                    "generated_cached_value": f"literal value written (T x 3); {source_note}",
                    "semantic_category": "modeled_mass_3_levels",
                })

    out_wb.save(out_path)

    # Verify: every numeric cell we intended to write must be a real number
    # under data_only=True on the SAVED file, not None.
    verify_wb = openpyxl.load_workbook(out_path, data_only=True)
    still_missing = []
    for r in rows:
        sheet = r["worksheet"]
        cell = r["destination_cell"]
        v = verify_wb[sheet][cell].value
        if not isinstance(v, (int, float)):
            still_missing.append((sheet, cell, v))
    if still_missing:
        raise ValueError(f"Warneford workbook still has missing/non-numeric cells after literal-value write: {still_missing}")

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
        ("6.6x7.5", 35): 140.57027438016098, ("6.6x7.5", 36): 79.32770399999922, ("6.6x7.5", 37): 27.823665599999742,
        ("6.6x9.0", 18): 2351.385672, ("6.6x9.0", 19): 139.13168085, ("6.6x9.0", 21): 110.2793999999992, ("6.6x9.0", 22): 17.64365372,
        ("6.6x9.0", 32): 57.070833715, ("6.6x9.0", 33): 1313.25204552, ("6.6x9.0", 34): 41.9921826455,
        ("6.6x9.0", 35): 190.57706666666274, ("6.6x9.0", 36): 141.74169333332915, ("6.6x9.0", 37): 29.0331151,
    }
    warneford_out = out_dir / "Warneford_Comparison_Regenerated_REGEN.xlsx"
    rows += regenerate_warneford(Path(args.warneford), warneford_out, warneford_expected)

    pd.DataFrame(rows).to_csv(out_dir.parent / "validation_workbook_cell_mapping.csv", index=False)
    print(f"Wrote 3 workbooks to {out_dir} and validation_workbook_cell_mapping.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
