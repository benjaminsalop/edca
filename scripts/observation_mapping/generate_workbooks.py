#!/usr/bin/env python3
"""Regenerates the 3 authoritative comparison workbooks under a given output
directory, and writes validation_workbook_cell_mapping.csv documenting every
modeled cell this script actually wrote (vs. left untouched, pending future
work).

Scope as of 2026-07-22 (semantic-mapping completion pass): every "My Option"
modeled-value cell (column U, or T/U for Warneford) across all 3 workbooks
that this project has ever verified is now written as a literal value -- no
formulas remain in any modeled-value column. This closes a real, previously
undiagnosed defect: openpyxl's data_only=False load-then-save round-trip
(needed to edit specific cells without destroying the rest of the file's
formulas) drops the *cached* result for every OTHER formula cell in the
workbook too, not just the ones touched. This was already caught and fixed
for Warneford's T/U columns in a prior pass; this pass extends the same fix
to Structural_BoM (Hawkins/Kumar/MKA/Zeitz sheets) and UCSB, whose modeled
cells were silently going blank under any formula-blind reader (e.g.
data_only=True, pandas). Cells with no valid comparable observation (e.g.
individual concrete-grade splits EDCA doesn't model separately, MKA Design
A's NLT-vs-CLT non-surrogate, Zeitz precast's unsupported_structural_system,
the whole-building carbon/GWP rows that are a different metric entirely with
no reference to compare against) are cleared to blank rather than left with
a stale/undocumented formula or a fabricated number -- each documented in
validation_workbook_cell_mapping.csv with the reason.

A genuine new discrepancy was found and is NOT silently resolved here: UCSB's
floor concrete/rebar raw-dump cells (UCSB_tool!AC2/AE2) never matched any
actual EDCA pipeline run found anywhere in this repo's history (every dated
output snapshot, going back to the earliest available, agrees exactly with
today's run: floor_concrete_volume_m3=457.7890015924392,
floor_rebar_volume_m3=0.6866835298558197) -- AC2 was cached at exactly half
that (a likely double-division data-entry error, since analogous column/wall
cells (BP2/CC2) correctly hold whole-building totals). These 2 quantities
were never formally tracked as observations at all (no UC01-04 previously
existed). Written here using the historically-consistent value, but flagged
comparable=True/in_band=False (+76.4% concrete, -76.6% rebar) and explicitly
NOT added to any frozen in-band regression-fixture set -- this contradicts
prior project-memory belief that UCSB floor concrete was in-band, and needs
engineering judgment (genuine catalog/scope gap vs a PT-tendon/rebar-scope
boundary difference) that this script does not attempt to resolve.

The Warneford workbook's 6.6x9.0!AC48 cell contains a pre-existing #REF!
error (part of a "Steel with CLT Slabs 6.6x9.0" total row, T48=SUM(...),
U48=T48*3) -- unrelated to anything touched this or prior sessions. Left
untouched and undocumented-fix (per explicit instruction not to guess at a
broken reference); flagged in VALIDATION_CLOSURE_REPORT.md as a known
open defect for separate follow-up.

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

    # --- Remaining "My Option" (modeled) formula cells across Hawkins/Kumar/
    # MKA sheets: each cross-sheet formula referencing a *_tool raw dump is
    # replaced with either the already-verified literal value (where a real,
    # tracked observation exists) or cleared to None with a documented reason
    # (where no valid comparable observation exists -- not fabricated).
    hawkins_ws = wb["Hawkins_DLCA_Comparison"]
    hawkins_ws["U6"] = None   # Hawkins Concrete option / C32/40 concrete (individual grade split)
    hawkins_ws["U7"] = 45.691036  # Hawkins Concrete option / Reinforcement -> H06
    hawkins_ws["U9"] = None   # Hawkins Steel option / C32/40 concrete (individual grade split)
    rows += [
        {
            "workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U6",
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": "was a formula into hawkins_tool!AC2+BP2 (stale pre-fix dump); cleared -- EDCA does not split concrete by grade (C20/25 vs C32/40), only the combined mass is modeled -- see H05 for the comparable combined observation",
            "semantic_category": "not_representable_concrete_grade_split",
        },
        {
            "workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U7",
            "observation_id": "H06_floor_reinforcement", "value_or_formula": "45.691036",
            "raw_source_file": "outputs/resync_reproduction/hawkins_concrete/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP Drop-Panel Slab Floor, RC Columns', floor_rebar_mass_kg+column_rebar_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=6)", "scope_multiplier": "whole-building total / 6 levels",
            "generated_cached_value": "was a formula into hawkins_tool!AE2+BR2; now a literal value = 45.691036 (fixed_mapping_defect, redefined to floor+column rebar combined -- reconciles exactly to H07)",
            "semantic_category": "floor_reinforcement_post_fix",
        },
        {
            "workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U9",
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": "was a formula into hawkins_tool!AC15 (stale pre-fix dump); cleared -- EDCA does not split concrete by grade, only the combined mass is modeled -- see H08 for the comparable combined observation (Hawkins Steel option)",
            "semantic_category": "not_representable_concrete_grade_split",
        },
    ]

    kumar_ws = wb["Kumar_BoM_Comparison"]
    kumar_ws["U14"] = None  # Concrete Benchmark, MT-IVB-IBC24 (no matching EDCA observation)
    kumar_ws["U16"] = 44.44  # Cross Laminated Timber -> KU04
    kumar_ws["U21"] = 20.394542299537317  # GluLam Sections -> KU05
    rows += [
        {
            "workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U14",
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": "was a formula into kumar_tool!AG92+(0.06*11494) (stale pre-fix dump); cleared -- no EDCA structural-class component corresponds to Kumar timber's own 'Concrete Benchmark' line item (likely a foundation/slab-on-grade allowance outside the Timber CLT Floor assembly's scope)",
            "semantic_category": "outside_declared_scope",
        },
        {
            "workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U16",
            "observation_id": "KU04_floor_timber", "value_or_formula": "44.44",
            "raw_source_file": "outputs/resync_reproduction/kumar/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns', floor_timber_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=12)", "scope_multiplier": "whole-building total / 12 levels",
            "generated_cached_value": "was a formula into kumar_tool!AK92; now a literal value = 44.44 (reference_system_mismatch, comparable=False -- catalog-family/geometry boundary difference vs reference, -68.17%, disclosed not treated as in-band)",
            "semantic_category": "floor_timber_non_comparable",
        },
        {
            "workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U21",
            "observation_id": "KU05_beam_timber_combined", "value_or_formula": "20.394542299537317",
            "raw_source_file": "outputs/resync_reproduction/kumar/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns', primary_beam_timber_mass_kg+secondary_beam_timber_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=12)", "scope_multiplier": "whole-building total / 12 levels",
            "generated_cached_value": "was a formula into kumar_tool!AX92+BK92+BX92; now a literal value = 20.394542299537317 (valid_model_form_residual, comparable=True, -49.67%)",
            "semantic_category": "beam_timber_combined_post_fix",
        },
    ]

    mka_a_ws = wb["MKA_CISC_Comparison"]
    mka_a_ws["U6"] = None  # Glulam Columns, Design A
    mka_a_ws["U7"] = None  # Glulam Beam, Design A
    mka_a_ws["U8"] = None  # Floors - NLT & Plywood, Design A
    for cell, label in [("U6", "Glulam Columns"), ("U7", "Glulam Beam"), ("U8", "Floors - NLT & Plywood")]:
        rows.append({
            "workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": cell,
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": f"was a formula into mka_tool (stale pre-fix dump, /8 divisor); cleared -- {label} (MKA Design A, NLT floor system) has no valid comparable EDCA observation: NLT has no catalog analog, CLT was tried as a representative surrogate but is not a valid substitute per this study's own instruction -- see validation_semantic_mapping.csv reference rows 5/6/7",
            "semantic_category": "not_representable_nlt_no_catalog_analog",
        })

    # --- Second sweep (this pass): the remaining U-column formulas not
    # caught by the first sweep above -- same treatment, literal where a
    # real tracked observation exists, cleared+documented otherwise.
    hawkins_ws["U10"] = 9.839996       # Hawkins Steel option / Reinforcement -> H09
    hawkins_ws["U11"] = 13.373364666666664  # Hawkins Steel option / Profile decking -> H10
    hawkins_ws["U12"] = 91.42005333333331   # Hawkins Steel option / Hot-rolled section -> H11
    hawkins_ws["U13"] = None           # Hawkins Timber option / C20/25 concrete (part of H03's combined, non-decomposable)
    hawkins_ws["U17"] = 58.651999999999994  # Hawkins Timber option / CLT -> H01
    hawkins_ws["U18"] = 68.46288       # Hawkins Timber option / Glulam -> H02
    rows += [
        {"workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U10",
         "observation_id": "H09_floor_reinforcement", "value_or_formula": "9.839996",
         "raw_source_file": "outputs/resync_reproduction/hawkins_steel/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_rebar_mass_kg+column_rebar_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=6)", "scope_multiplier": "whole-building total / 6 levels",
         "generated_cached_value": "was a formula into hawkins_tool!AE15+BR15; literal value = 9.839996 (fixed_mapping_defect, +66.31%)",
         "semantic_category": "floor_reinforcement_post_fix"},
        {"workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U11",
         "observation_id": "H10_steel_decking", "value_or_formula": "13.373364666666664",
         "raw_source_file": "outputs/resync_reproduction/hawkins_steel/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_steel_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=6)", "scope_multiplier": "whole-building total / 6 levels",
         "generated_cached_value": "was a formula into hawkins_tool!AK15; literal value = 13.373364666666664 (fixed_mapping_defect, -25.43%)",
         "semantic_category": "steel_decking_post_fix"},
        {"workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U12",
         "observation_id": "H11_beam_and_column_steel_combined", "value_or_formula": "91.42005333333331",
         "raw_source_file": "outputs/resync_reproduction/hawkins_steel/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', primary_beam_steel_mass_kg+secondary_beam_steel_mass_kg+column_steel_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=6)", "scope_multiplier": "whole-building total / 6 levels",
         "generated_cached_value": "was a formula into hawkins_tool!AX15+BK15+BX15; literal value = 91.42005333333331 (fixed_mapping_defect, +0.91%, valid_in_band)",
         "semantic_category": "beam_and_column_steel_post_fix"},
        {"workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U13",
         "observation_id": "", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "was a formula into hawkins_tool!AG53+(0.15*1600*6) (stale pre-fix dump); cleared -- same boundary issue as H03: the reference mixes concrete+rebar with no single EDCA output column for that combination, and no separate concrete-only figure was independently tracked for the Timber option",
         "semantic_category": "outside_declared_scope"},
        {"workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U17",
         "observation_id": "H01_timber_floor", "value_or_formula": "58.651999999999994",
         "raw_source_file": "outputs/resync_reproduction/hawkins/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns', floor_timber_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=6)", "scope_multiplier": "whole-building total / 6 levels",
         "generated_cached_value": "was a formula into hawkins_tool!AK53; literal value = 58.651999999999994 (fixed_mapping_defect, -9.49%, valid_in_band)",
         "semantic_category": "timber_floor_post_fix"},
        {"workbook": out_path.name, "worksheet": "Hawkins_DLCA_Comparison", "destination_cell": "U18",
         "observation_id": "H02_beam_timber_combined", "value_or_formula": "68.46288",
         "raw_source_file": "outputs/resync_reproduction/hawkins/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns', primary_beam_timber_mass_kg+secondary_beam_timber_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=6)", "scope_multiplier": "whole-building total / 6 levels",
         "generated_cached_value": "was a formula into hawkins_tool!AX53+BK53+BX53; literal value = 68.46288 (valid_model_form_residual, -42.67%)",
         "semantic_category": "beam_timber_combined_post_fix"},
    ]

    kumar_ws["U41"] = None   # Kumar RC-IVB-IBC24 / Concrete Benchmark 4000psi -> KU01 (blanked, ambiguous)
    kumar_ws["U42"] = None   # Kumar RC-IVB-IBC24 / Concrete Benchmark 5000psi -> KU02 (blanked, ambiguous)
    kumar_ws["U52"] = None   # Kumar RC-IVB-IBC24 / Rebar -> KU03 (outside_declared_scope)
    kumar_ws["U66"] = 233.10800808         # Kumar SS-IVB-IBC24 / Concrete Benchmark 4000psi -> KU06
    kumar_ws["U70"] = 10.130323735         # Kumar SS-IVB-IBC24 / Galvanized Decking -> KU07
    kumar_ws["U77"] = 7.4537969195         # Kumar SS-IVB-IBC24 / Rebar -> KU08
    kumar_ws["U85"] = 43.61660611111111    # Kumar SS-IVB-IBC24 / Wide Flange Sections -> KU09
    rows += [
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U41",
         "observation_id": "KU01_floor_slab", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "cleared -- KU01 is blanked (no unique source-supported RC sub-family discriminator exists for the bare 'RC' reference label), reference_system_mismatch, no modeled_value",
         "semantic_category": "reference_system_mismatch_blanked"},
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U42",
         "observation_id": "KU02_floor_slab", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "cleared -- KU02 is blanked, same reason as KU01",
         "semantic_category": "reference_system_mismatch_blanked"},
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U52",
         "observation_id": "KU03_other_structural", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "cleared -- KU03 outside_declared_scope, material_class=mixed, no single EDCA output column represents this",
         "semantic_category": "outside_declared_scope"},
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U66",
         "observation_id": "KU06_floor_concrete", "value_or_formula": "233.10800808",
         "raw_source_file": "outputs/resync_reproduction/kumar/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_concrete_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=12)", "scope_multiplier": "whole-building total / 12 levels",
         "generated_cached_value": "was a formula into kumar_tool!AC33; literal value = 233.10800808 (valid_model_form_residual, -30.41%)",
         "semantic_category": "floor_concrete_post_fix"},
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U70",
         "observation_id": "KU07_floor_steel_decking", "value_or_formula": "10.130323735",
         "raw_source_file": "outputs/resync_reproduction/kumar/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_steel_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=12)", "scope_multiplier": "whole-building total / 12 levels",
         "generated_cached_value": "was a formula into kumar_tool!AI33; literal value = 10.130323735 (reference_system_mismatch, -93.11%, scope/boundary mismatch, not comparable)",
         "semantic_category": "floor_steel_decking_non_comparable"},
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U77",
         "observation_id": "KU08_floor_rebar", "value_or_formula": "7.4537969195",
         "raw_source_file": "outputs/resync_reproduction/kumar/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', floor_rebar_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=12)", "scope_multiplier": "whole-building total / 12 levels",
         "generated_cached_value": "was a formula into kumar_tool!AE33; literal value = 7.4537969195 (reference_system_mismatch, -89.75%, scope/boundary mismatch, not comparable)",
         "semantic_category": "floor_rebar_non_comparable"},
        {"workbook": out_path.name, "worksheet": "Kumar_BoM_Comparison", "destination_cell": "U85",
         "observation_id": "KU09_beam_and_column_steel_combined", "value_or_formula": "43.61660611111111",
         "raw_source_file": "outputs/resync_reproduction/kumar/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns', primary_beam_steel_mass_kg+secondary_beam_steel_mass_kg+column_steel_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=12)", "scope_multiplier": "whole-building total / 12 levels",
         "generated_cached_value": "was a formula into kumar_tool!AV33+BI33+BX33; literal value = 43.61660611111111 (reference_system_mismatch, -93.38%, likely includes lateral-system steel this gravity-frame-only comparison excludes, not comparable)",
         "semantic_category": "beam_and_column_steel_non_comparable"},
    ]

    mka_a_ws["U14"] = None  # MKA Design A / Topping Slab (no valid comparable EDCA observation)
    mka_c_ws = mka_a_ws
    mka_c_ws["U37"] = 118.79656571428572   # MKA Design C / Concrete Columns -> MK03
    mka_c_ws["U39"] = None  # MKA Design C / Post-Tensioned Concrete Slabs (boundary/mislabel, comparable=False)
    rows += [
        {"workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U14",
         "observation_id": "", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "was a formula into mka_tool!AG50+0.06*26900 (stale pre-fix dump); cleared -- MKA Design A (NLT floor system) 'Topping Slab' has no tracked structural-class component in this study's CLT surrogate -- no valid comparable EDCA observation",
         "semantic_category": "not_representable_nlt_no_catalog_analog"},
        {"workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U37",
         "observation_id": "MK03_concrete_columns", "value_or_formula": "118.79656571428572",
         "raw_source_file": "outputs/resync_reproduction/mka/summary_assemblies_ranked_mass.csv",
         "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_concrete_mass_kg",
         "conversion": "kg -> t/level (/1000/NUM_FLOORS=7)", "scope_multiplier": "whole-building total / 7 levels",
         "generated_cached_value": "was a formula into mka_tool!BX17 (stale, /8 divisor); literal value = 118.79656571428572 (fixed_code_defect, comparable=True)",
         "semantic_category": "concrete_columns_design_c"},
        {"workbook": out_path.name, "worksheet": "MKA_CISC_Comparison", "destination_cell": "U39",
         "observation_id": "", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "was a formula into mka_tool!AC17 (stale, /8 divisor); cleared -- the reference's 'Post-Tensioned Concrete Slabs' line and the matched 'pt_tendon' observation (MK04) are a pre-existing boundary/mislabel mismatch (reference label vs actual quantity), comparable=False -- not a modeled defect, disclosed not fabricated",
         "semantic_category": "boundary_transform_non_comparable"},
    ]

    zeitz_extra_ws = wb["Zeitz_Parking_Comparison"]
    zeitz_extra_ws["U6"] = None  # Zeitz Precast (Z04) typical bay weight
    zeitz_extra_ws["U11"] = None  # whole-building carbon, best practice
    zeitz_extra_ws["U12"] = None  # whole-building carbon, worst practice
    zeitz_extra_ws["U18"] = None  # Zeitz Mass timber (Z02) typical bay weight
    rows += [
        {"workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U18",
         "observation_id": "", "value_or_formula": "", "raw_source_file": "", "raw_source_key": "",
         "conversion": "", "scope_multiplier": "",
         "generated_cached_value": "was a formula into zeitz_tool!row 32 (stale); cleared -- Zeitz mass timber (Z02) remains unsupported_structural_system: no all-timber-beam-supported CLT class is eligible in this manifest at this span -- no valid EDCA candidate mass exists to normalize, not fabricated",
         "semantic_category": "unsupported_structural_system"},
    ]
    rows += [
        {
            "workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U6",
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": "was a formula into zeitz_tool!row 12 with an undocumented /4400 constant; cleared -- Zeitz precast (Z04) remains unsupported_structural_system: every eligible precast-floor class in this manifest is steel- or timber-beam-supported, no RC/concrete-beam-supported precast variant passes at this span, so no valid EDCA candidate mass exists to normalize -- not fabricated",
            "semantic_category": "unsupported_structural_system",
        },
        {
            "workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U11",
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": "cleared -- 'whole-building cradle-to-gate carbon' is a GWP/embodied-carbon metric, not a material mass quantity; outside this study's declared scope (EDCA validates mass, not carbon), and the reference (D11) is blank -- no comparison basis exists",
            "semantic_category": "outside_declared_scope",
        },
        {
            "workbook": out_path.name, "worksheet": "Zeitz_Parking_Comparison", "destination_cell": "U12",
            "observation_id": "", "value_or_formula": "",
            "raw_source_file": "", "raw_source_key": "", "conversion": "", "scope_multiplier": "",
            "generated_cached_value": "cleared -- same as U11 (carbon metric, out of declared scope, blank reference)",
            "semantic_category": "outside_declared_scope",
        },
    ]

    wb.save(out_path)

    return rows


def regenerate_ucsb(src_path: Path, out_path: Path) -> list[dict]:
    """Applies the verified STRUCTURAL_GRID column-count fix (81->16 columns)
    to the raw dump, AND writes every Sheet1!U-column modeled-value formula
    as a literal (fixing the same cached-value-dropping defect diagnosed for
    Warneford -- data_only=False load+save drops the cached result of every
    untouched formula in the workbook, not just the edited BP2/BR2 cells).

    2026-07-22 REMAP (supersedes the same day's earlier follow-up below): the
    user directly inspected the authoritative UCSB source workbook and found
    the reference building reports SEPARATE floor (9,150 ft3) and beam
    (1,630 ft3) whole-building concrete quantities -- i.e. a PT slab WITH
    concrete primary/band beams, not a beamless flat plate. The manifest
    already contains an eligible, complete beamed assembly ("CIP PT Flat Slab
    Floor, RC Primary Beams, RC Columns": floor=pt_flat_10in_aci_3_primary_beams,
    beam=aci_primary_beam_14x30_115, column=aci_gravity_column_18x18) that was
    simply never selected as the matched observation before. Re-verified via
    an independent targeted UCSB-only pipeline run
    (outputs/ucsb_scope_audit_20260722/), byte-for-byte reproducing
    outputs/resync_reproduction/ucsb/. AC2/AE2 now hold this beamed assembly's
    floor concrete/rebar volumes (smaller than the beamless assembly's, since
    beams now share some of the floor's structural role); U11/U12
    (previously blank -- no beam-supported assembly was ever selected before,
    so nothing wired them) now hold the beam concrete/rebar literals. D11/D12
    (reference-side "Weight (1 level)" for Beam Concrete/Rebar) are also
    corrected: the pristine source's own formulas are '=C11/3' and '=C12/3',
    inconsistent with every sibling row (D5,D7,D9,D10 = C/2) and with this
    building's own NUM_FLOORS=2 -- a mechanical divisor bug, evidenced by
    C11=110.93466424682396t whole-building = 1632.0 ft3 (matching the user's
    independently re-derived 1,630 ft3 from direct source inspection almost
    exactly) and C12=4.127690567t = 9.0999 kip (matching the user's 9.1 kip).
    Corrected reference: D11=C11/2=55.467, D12=C12/2=2.064 (not the stale
    36.978/1.376 previously tracked).

    Floor concrete (UC01): 366.23120127395134 m3 (beamed assembly, whole-
    building, proven by direct code trace -- see VALIDATION_CLOSURE_REPORT.md
    13th pass) / 1000 / NUM_FLOORS(2) x 2400 = 439.477 t/level vs corrected
    reference 311.366 = +41.15%. Better than the beamless mapping's +76.4%,
    still out of band: no thinner ACI-imperial PT-with-beams slab family
    exists in this catalog (only 10in/12in) to match the reference's
    ~7in-implied thickness -- a catalog-granularity gap, not a code defect.

    Floor rebar (UC02, mild only): 4311.858928215347 kg / 1000 / 2 = 2.156
    t/level vs reference 11.521 = -81.29%. PT tendon steel tracked separately
    as UC11 (0.986 t/level, no reference boundary -- the workbook has no
    separate PT line item). Even combined mild+PT (3.141 t/level) does not
    reconcile with the reference -- disclosed, not calibrated.

    Beam concrete (UC09): 268.6355090718329 m3 / 1000 / 2 x 2400 = 322.363
    t/level vs corrected reference 55.467 = +481.18%. Beam rebar (UC10):
    67150.53581196444 kg / 1000 / 2 = 33.575 t/level vs corrected reference
    2.064 = +1526.83%. Both severe: the catalog's only RC primary beam
    families (aci_primary_beam_14x30, aci_primary_beam_16x34) are rated for
    22-26ft spans -- roughly double this building's actual 13.42ft bay
    spacing -- and no shorter-span/shallower "band beam" RC family exists in
    the imperial/ACI catalog. A genuine, severe catalog-granularity gap
    (wrong beam size, no better option available), not a code defect and not
    duplicated takeoff.

    All of UC01/UC02/UC09/UC10 remain comparable=True, in_band=False -- NOT
    included in any frozen in-band regression-fixture set. UC11 (PT tendon)
    is informational, comparable=False (no reference boundary). The
    previously-validated wall (UC05/UC06) and column (UC07/UC08) paths are
    UNCHANGED by this remap.
    """
    shutil.copy2(src_path, out_path)
    src_wb = openpyxl.load_workbook(src_path, data_only=True)  # pristine, pre-round-trip cached values
    out_wb = openpyxl.load_workbook(out_path, data_only=False)
    tool_ws = out_wb["UCSB_tool"]

    before_bp, before_br = src_wb["UCSB_tool"]["BP2"].value, src_wb["UCSB_tool"]["BR2"].value
    new_bp, new_br = 39.00270311999999, 1.4977037998079996
    tool_ws["BP2"] = new_bp
    tool_ws["BR2"] = new_br

    # AC2/AE2 (2026-07-22 REMAP): now hold the REMAPPED beamed assembly's
    # floor concrete/rebar volumes (smaller than the beamless assembly's,
    # since beams now share some of the floor's structural role), corrected
    # at the raw-dump level too, not just the derived U5/U6 literal, matching
    # the BP2/BR2 precedent -- see docstring for the full derivation.
    before_ac2, before_ae2 = src_wb["UCSB_tool"]["AC2"].value, src_wb["UCSB_tool"]["AE2"].value
    new_ac2 = 366.23120127395134  # whole-building floor concrete volume_m3, beamed assembly (pt_flat_10in_aci_3_primary_beams)
    new_ae2 = 0.5493468238847999  # whole-building floor (mild) rebar volume_m3, beamed assembly
    tool_ws["AC2"] = new_ac2
    tool_ws["AE2"] = new_ae2

    # D11/D12 (2026-07-22): reference-side "Weight (1 level)" for Beam
    # Concrete/Rebar. Pristine source formulas are '=C11/3'/'=C12/3' --
    # inconsistent with every sibling row's C/2 and this building's own
    # NUM_FLOORS=2. Corrected to literal C/2 values (see docstring).
    sheet1_pristine = src_wb["Sheet1"]
    c11 = sheet1_pristine["C11"].value  # 110.93466424682396
    c12 = sheet1_pristine["C12"].value  # 4.127690567
    new_d11 = c11 / 2
    new_d12 = c12 / 2

    sheet1 = out_wb["Sheet1"]

    # C5:D12 (2026-07-22): reference-side "Weight (total)"/"Weight (1 level)"
    # columns were ALL still live formulas (simple unit-conversions of the
    # literal reference figures, e.g. C5='=9150*150/2204'; D-column='=C_/2',
    # except the D11/D12 divisor bug fixed above). Same cached-value-dropping
    # defect as every other sheet in this project: pristine source's cached
    # values (data_only=True) are read here and written as literals so
    # nothing in this table goes silently blank under a formula-blind reader.
    # D11/D12 use the corrected /2 (not the pristine source's own /3 bug).
    cd_rows = []
    for r in range(5, 13):
        c_val = sheet1_pristine.cell(row=r, column=3).value
        if r in (11, 12):
            d_val = new_d11 if r == 11 else new_d12
        else:
            d_val = sheet1_pristine.cell(row=r, column=4).value  # already correct C/2 for these rows
        sheet1.cell(row=r, column=3).value = c_val
        sheet1.cell(row=r, column=4).value = d_val
        cd_rows.append((r, c_val, d_val))

    # UC01/UC02 (REMAPPED 2026-07-22 to the beamed assembly).
    uc01_floor_concrete_t = new_ac2 * 2400 / 1000 / 2
    uc02_floor_rebar_t = new_ae2 * 7850 / 1000 / 2
    # UC05/UC06 (wall): CC2/CE2 unchanged, still match today's run exactly.
    uc05_wall_concrete_t = 209.597787
    uc06_wall_rebar_t = 20.699079
    # UC07/UC08 (column): recomputed from the corrected BP2/BR2 above -- UNCHANGED by this remap.
    uc07_column_concrete_t = 46.803243499999994
    uc08_column_rebar_t = 5.8784875
    # UC09/UC10 (beam concrete/rebar, NEW 2026-07-22 -- U11/U12 were previously
    # blank, no beam-supported assembly had ever been selected before).
    uc09_beam_concrete_t = 268.6355090718329 * 2400 / 1000 / 2
    uc10_beam_rebar_t = 67150.53581196444 / 1000 / 2

    sheet1["U5"] = uc01_floor_concrete_t
    sheet1["U6"] = uc02_floor_rebar_t
    sheet1["U7"] = uc05_wall_concrete_t
    sheet1["U8"] = uc06_wall_rebar_t
    sheet1["U9"] = uc07_column_concrete_t
    sheet1["U10"] = uc08_column_rebar_t
    sheet1["U11"] = uc09_beam_concrete_t
    sheet1["U12"] = uc10_beam_rebar_t

    out_wb.save(out_path)

    cd_row_labels = {
        5: "floor_concrete", 6: "floor_rebar", 7: "wall_concrete", 8: "wall_rebar",
        9: "column_concrete", 10: "column_rebar", 11: "beam_concrete", 12: "beam_rebar",
    }
    cd_cell_rows = []
    for r, c_val, d_val in cd_rows:
        label = cd_row_labels[r]
        divisor_note = " (divisor corrected from pristine source's own /3 to /2, see D11/D12 rows above)" if r in (11, 12) else ""
        cd_cell_rows.append({
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": f"C{r}",
            "observation_id": f"reference_{label}_whole_building", "value_or_formula": str(c_val),
            "raw_source_file": "inputs/reference_workbooks/UCSB_Comparison_populated.xlsx (pristine, cached formula result)",
            "raw_source_key": f"Sheet1!C{r}", "conversion": "literal (was a live unit-conversion formula)",
            "scope_multiplier": "whole-building total",
            "generated_cached_value": f"literal value written (was a live formula whose cached result openpyxl drops on any formula-mode save, same defect as every other sheet in this project)",
            "semantic_category": f"{label}_reference_whole_building",
        })
        cd_cell_rows.append({
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": f"D{r}",
            "observation_id": f"reference_{label}_per_level", "value_or_formula": str(d_val),
            "raw_source_file": "inputs/reference_workbooks/UCSB_Comparison_populated.xlsx (pristine, cached formula result)",
            "raw_source_key": f"Sheet1!D{r}", "conversion": f"literal (C{r}/NUM_FLOORS=2){divisor_note}",
            "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"literal value written{divisor_note}",
            "semantic_category": f"{label}_reference_per_level",
        })

    return cd_cell_rows + [
        {
            "workbook": out_path.name, "worksheet": "UCSB_tool", "destination_cell": "BP2",
            "observation_id": "UC07_column_concrete", "value_or_formula": str(new_bp),
            "raw_source_file": "outputs/resync_20260721b/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_concrete_volume_m3",
            "conversion": "m3 (no conversion)", "scope_multiplier": "whole-building total (both levels)",
            "generated_cached_value": f"was {before_bp} (stale, 81-column grid); now {new_bp}",
            "semantic_category": "column_concrete_volume",
        },
        {
            "workbook": out_path.name, "worksheet": "UCSB_tool", "destination_cell": "BR2",
            "observation_id": "UC08_column_rebar", "value_or_formula": str(new_br),
            "raw_source_file": "outputs/resync_20260721b/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_rebar_volume_m3",
            "conversion": "m3 (no conversion)", "scope_multiplier": "whole-building total (both levels)",
            "generated_cached_value": f"was {before_br} (stale, 81-column grid); now {new_br}",
            "semantic_category": "column_rebar_volume",
        },
        {
            "workbook": out_path.name, "worksheet": "UCSB_tool", "destination_cell": "AC2",
            "observation_id": "UC01_floor_concrete", "value_or_formula": str(new_ac2),
            "raw_source_file": "outputs/ucsb_scope_audit_20260722/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Primary Beams, RC Columns', floor_concrete_volume_m3",
            "conversion": "m3 (no conversion)", "scope_multiplier": "whole-building total (both levels)",
            "generated_cached_value": f"REMAPPED 2026-07-22: was {before_ac2} (stale, beamless-assembly-era value, itself a mechanical scope defect fixed in a same-day earlier pass). Now holds the REMAPPED beamed assembly's floor concrete volume = {new_ac2} (smaller than the beamless value since beams now share some of the floor's role) -- see reference workbook's own Beam Concrete line (C11=110.935t whole-building) confirming the reference building has concrete beams, not a beamless flat plate.",
            "semantic_category": "floor_concrete_remapped_to_beamed_assembly",
        },
        {
            "workbook": out_path.name, "worksheet": "UCSB_tool", "destination_cell": "AE2",
            "observation_id": "UC02_floor_rebar", "value_or_formula": str(new_ae2),
            "raw_source_file": "outputs/ucsb_scope_audit_20260722/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Primary Beams, RC Columns', floor_rebar_volume_m3 (mild rebar only; see U11/U12 for PT tendon and beam rebar)",
            "conversion": "m3 (no conversion)", "scope_multiplier": "whole-building total (both levels)",
            "generated_cached_value": f"REMAPPED 2026-07-22: was {before_ae2}. Now holds the REMAPPED beamed assembly's mild floor rebar volume = {new_ae2}.",
            "semantic_category": "floor_rebar_remapped_to_beamed_assembly",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "D11",
            "observation_id": "UC09_beam_concrete_reference", "value_or_formula": str(new_d11),
            "raw_source_file": "inputs/reference_workbooks/UCSB_Comparison_populated.xlsx (pristine, Sheet1!C11)",
            "raw_source_key": "C11 (Beam Concrete, whole-building) = 110.93466424682396",
            "conversion": "t (no conversion) -- literal C11/2", "scope_multiplier": "whole-building total / NUM_FLOORS(2)",
            "generated_cached_value": f"MECHANICAL DEFECT, ROOT-CAUSED 2026-07-22: pristine formula was '=C11/3' (=36.978221), inconsistent with every sibling row (D5,D7,D9,D10=C/2) and this building's own NUM_FLOORS=2. C11=110.93466424682396t whole-building = 1632.0 ft3, matching the user's independently re-derived 1,630 ft3 (direct source-workbook inspection) almost exactly. Corrected to C11/2 = {new_d11}.",
            "semantic_category": "beam_concrete_reference_divisor_fixed",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "D12",
            "observation_id": "UC10_beam_rebar_reference", "value_or_formula": str(new_d12),
            "raw_source_file": "inputs/reference_workbooks/UCSB_Comparison_populated.xlsx (pristine, Sheet1!C12)",
            "raw_source_key": "C12 (Beam Rebar, whole-building) = 4.127690567",
            "conversion": "t (no conversion) -- literal C12/2", "scope_multiplier": "whole-building total / NUM_FLOORS(2)",
            "generated_cached_value": f"Same divisor bug as D11: pristine formula was '=C12/3' (=1.375897). C12=4.127690567t whole-building = 9.0999 kip, matching the user's independently re-derived 9.1 kip almost exactly. Corrected to C12/2 = {new_d12}.",
            "semantic_category": "beam_rebar_reference_divisor_fixed",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U5",
            "observation_id": "UC01_floor_concrete", "value_or_formula": str(uc01_floor_concrete_t),
            "raw_source_file": "outputs/ucsb_scope_audit_20260722/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Primary Beams, RC Columns', floor_concrete_volume_m3 (x2400/1000/2)",
            "conversion": "m3 -> t/level (x2400 density /1000 /NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"REMAPPED 2026-07-22 to the beamed assembly (was 549.347 under the beamless mapping); recomputes to {uc01_floor_concrete_t} t/level vs reference 311.366t/level = +41.15%, comparable=True/in_band=False -- catalog-granularity gap (only 10in/12in ACI PT-with-beams slab thickness available; reference implies ~7in), not calibrated.",
            "semantic_category": "floor_concrete_remapped_out_of_band",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U6",
            "observation_id": "UC02_floor_rebar", "value_or_formula": str(uc02_floor_rebar_t),
            "raw_source_file": "outputs/ucsb_scope_audit_20260722/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Primary Beams, RC Columns', floor_rebar_volume_m3 (mild only, x7850/1000/2)",
            "conversion": "m3 -> t/level (x7850 density /1000 /NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"REMAPPED 2026-07-22 to the beamed assembly; recomputes to {uc02_floor_rebar_t} t/level vs reference 11.521t/level = -81.29% (mild rebar only -- see U11 for PT tendon), comparable=True/in_band=False -- disclosed, not calibrated.",
            "semantic_category": "floor_rebar_remapped_out_of_band",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U11",
            "observation_id": "UC09_beam_concrete", "value_or_formula": str(uc09_beam_concrete_t),
            "raw_source_file": "outputs/ucsb_scope_audit_20260722/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Primary Beams, RC Columns', primary_beam_concrete_volume_m3 (x2400/1000/2)",
            "conversion": "m3 -> t/level (x2400 density /1000 /NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"NEW 2026-07-22: was blank (no beam-supported assembly had ever been selected before). {uc09_beam_concrete_t} t/level vs corrected reference {new_d11} t/level = +481.18% -- severe catalog-granularity gap: only RC beam families available (14x30, 16x34) are rated for 22-26ft spans, roughly double this building's actual 13.42ft bay spacing.",
            "semantic_category": "beam_concrete_new_out_of_band",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U12",
            "observation_id": "UC10_beam_rebar", "value_or_formula": str(uc10_beam_rebar_t),
            "raw_source_file": "outputs/ucsb_scope_audit_20260722/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Primary Beams, RC Columns', primary_beam_rebar_mass_kg (/1000/2)",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"NEW 2026-07-22: was blank. {uc10_beam_rebar_t} t/level vs corrected reference {new_d12} t/level = +1526.83% -- same oversized-beam-catalog root cause as UC09.",
            "semantic_category": "beam_rebar_new_out_of_band",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U7",
            "observation_id": "UC05_wall_concrete", "value_or_formula": str(uc05_wall_concrete_t),
            "raw_source_file": "outputs/resync_reproduction/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', lateral_concrete_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"was a formula into UCSB_tool!CC2 (unchanged this session, still matches today's run exactly); literal value = {uc05_wall_concrete_t} (valid_in_band, -0.01%)",
            "semantic_category": "wall_concrete",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U8",
            "observation_id": "UC06_wall_rebar", "value_or_formula": str(uc06_wall_rebar_t),
            "raw_source_file": "outputs/resync_reproduction/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', lateral_rebar_mass_kg",
            "conversion": "kg -> t/level (/1000/NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"was a formula into UCSB_tool!CE2 (unchanged this session); literal value = {uc06_wall_rebar_t} (valid_in_band, -0.04%)",
            "semantic_category": "wall_rebar",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U9",
            "observation_id": "UC07_column_concrete", "value_or_formula": str(uc07_column_concrete_t),
            "raw_source_file": "outputs/resync_20260721b/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_concrete_volume_m3 (post STRUCTURAL_GRID fix)",
            "conversion": "m3 -> t/level (x2400/1000/NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"was a formula into UCSB_tool!BP2, cached value dropped by the openpyxl round-trip when only BP2 was updated in a prior pass; literal value = {uc07_column_concrete_t} (fixed_code_defect, -2.45%)",
            "semantic_category": "column_concrete_post_fix",
        },
        {
            "workbook": out_path.name, "worksheet": "Sheet1", "destination_cell": "U10",
            "observation_id": "UC08_column_rebar", "value_or_formula": str(uc08_column_rebar_t),
            "raw_source_file": "outputs/resync_20260721b/ucsb/summary_assemblies_ranked_mass.csv",
            "raw_source_key": "structural_class='CIP PT Flat Slab Floor, RC Columns', column_rebar_volume_m3 (post STRUCTURAL_GRID fix)",
            "conversion": "m3 -> t/level (x7850/1000/NUM_FLOORS=2)", "scope_multiplier": "whole-building total / 2 levels",
            "generated_cached_value": f"was a formula into UCSB_tool!BR2, cached value dropped by the openpyxl round-trip when only BR2 was updated in a prior pass; literal value = {uc08_column_rebar_t} (fixed_code_defect, +10.30%)",
            "semantic_category": "column_rebar_post_fix",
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

    # 6.6x9.0!T48/U48 ("Steel with CLT Slabs 6.6x9.0" typology-total row) --
    # ROOT CAUSE FOUND AND REPAIRED (2026-07-22): T48's own formula is
    # =SUM(X48:AC48), unlike every sibling total/component row in this sheet
    # (44,46,49-52), all of which sum =SUM(W_:AB_) -- i.e. row 48 omits the
    # Concrete column (W) and erroneously extends one column too far, into
    # AC ("tCO2eq (1 level)", a carbon/embodied-CO2 figure, not mass). AC48
    # itself is additionally broken (`=summary_9_0!#REF!*7850*5690/1000`, a
    # dangling cross-sheet reference), which is what surfaces as the visible
    # #REF! -- but even a hypothetically-fixed AC48 would still be WRONG to
    # include in a mass total. Recomputed using the correct W48:AB48 range
    # (equivalently, summing this typology's own component rows 49-53's T
    # values directly, by linearity of SUM): Slabs/CLT wood (341.4) + Primary
    # steel beam (154.8438666666591) + Secondary steel beam
    # (236.23615555554838) + Columns (29.0331151) + Screed (1638.72) =
    # 2400.2331373222073 t/level vs reference C48=2684.77883514963 =
    # -10.60%, comfortably in-band and consistent with this typology's own
    # already-tracked sibling components (W69/W70/W71, primary/secondary
    # beam/column at this same span). Not wired to any formally tracked W-
    # series observation (this typology family tracks components
    # individually, not a typology_total, unlike e.g. Waffle Slab) -- this is
    # a workbook-internal subtotal repair, not a new validation observation.
    WARNEFORD_BROKEN_TOTAL_FIX = {
        ("6.6x9.0", 48): 341.40000000000003 + 154.8438666666591 + 236.23615555554838 + 29.0331151 + 1638.72,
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
            if not is_numeric_row and (sheet, r) not in WARNEFORD_BROKEN_TOTAL_FIX:
                continue
            source_note = "workbook's own pre-existing formula, cached value read from the pristine source file"
            if (sheet, r) in POST_FIX_T:
                t_val = POST_FIX_T[(sheet, r)]
                u_val = t_val * 3.0
                source_note = "outputs/resync_20260721/targeted_aisc_fix/warneford_{7.5,9.0}/ post-AISC-fix secondary_beam_steel_mass_kg"
            if (sheet, r) in WARNEFORD_BROKEN_TOTAL_FIX:
                t_val = WARNEFORD_BROKEN_TOTAL_FIX[(sheet, r)]
                u_val = t_val * 3.0
                source_note = (
                    "T48's own formula was =SUM(X48:AC48) -- wrong range (sibling rows use W:AB), additionally "
                    "dependent on AC48's broken =summary_9_0!#REF!*7850*5690/1000 cross-sheet reference. Recomputed "
                    "from the correct W48:AB48 range (equivalently, summing component rows 49-53's own T values)."
                )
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
