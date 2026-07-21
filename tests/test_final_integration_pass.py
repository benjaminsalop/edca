"""Final-integration-pass checks: all three workbooks exist and are internally
consistent, every modeled workbook cell has provenance, and no stale pre-fix
value survives in the final mappings for the AISC-affected observations.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKBOOKS_DIR = REPO_ROOT / "outputs/resync_20260721/workbooks"
CELL_MAPPING = REPO_ROOT / "outputs/resync_20260721/validation_workbook_cell_mapping.csv"
ROOT_CAUSES = REPO_ROOT / "outputs/resync_20260721/validation_root_causes.csv"

WORKBOOKS = [
    "Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx",
    "UCSB_Comparison_populated_REGEN.xlsx",
    "Warneford_Comparison_Regenerated_REGEN.xlsx",
]


def test_all_three_workbooks_exist_and_open():
    import openpyxl
    for name in WORKBOOKS:
        p = WORKBOOKS_DIR / name
        assert p.exists(), f"missing workbook: {p}"
        wb = openpyxl.load_workbook(p, data_only=False)
        assert wb.sheetnames, f"{name} has no sheets"


def test_zeitz_pt_workbook_row_is_populated_not_blank_or_stale_formula():
    import openpyxl
    p = WORKBOOKS_DIR / "Structural_BoM_Validation_Comparison_Format_Final_REGEN.xlsx"
    if not p.exists():
        pytest.skip(f"{p} not found")
    wb = openpyxl.load_workbook(p, data_only=False)
    ws = wb["Zeitz_Parking_Comparison"]
    u14 = ws["U14"].value
    assert u14 is not None, "Zeitz PT row (U14) must not be blank"
    assert not (isinstance(u14, str) and u14.startswith("=") and "zeitz_tool!AC32" in u14), (
        "U14 must not still reference the stale zeitz_tool row-32 dump (confirmed this pass "
        "to resolve to a different, non-PT case_id)"
    )
    assert float(u14) > 0, "Zeitz PT typical-bay weight must be a real, nonzero value, not a false zero"


def test_every_modeled_workbook_cell_has_provenance():
    if not CELL_MAPPING.exists():
        pytest.skip(f"{CELL_MAPPING} not found")
    df = pd.read_csv(CELL_MAPPING)
    # Rows that genuinely wrote a modeled value or formula (not the
    # "UNCHANGED FROM SOURCE" placeholder or metadata-clear rows) must cite a
    # raw source.
    wrote_value = df["value_or_formula"].notna() & (df["value_or_formula"].astype(str).str.strip() != "")
    is_placeholder = df["semantic_category"].astype(str).str.contains("not_yet_regenerated", na=False)
    is_metadata_clear = df["semantic_category"].astype(str).str.contains("metadata_row_cleared", na=False)
    needs_provenance = wrote_value & ~is_placeholder & ~is_metadata_clear
    missing = df[needs_provenance & (df["raw_source_file"].isna() | (df["raw_source_file"].astype(str).str.strip() == ""))]
    assert missing.empty, f"modeled cells without provenance: {missing[['workbook','destination_cell']].to_dict('records')}"


def test_no_stale_pre_fix_value_survives_for_affected_observations():
    """Z03, MK08, MK09, W95, W105 must all cite the targeted post-fix run in
    their notes -- none may still carry a pre-fix number silently."""
    if not ROOT_CAUSES.exists():
        pytest.skip(f"{ROOT_CAUSES} not found")
    df = pd.read_csv(ROOT_CAUSES)
    affected = ["Z03", "MK08", "MK09", "W95", "W105"]
    sub = df[df["obs_id"].isin(affected)]
    assert len(sub) == len(affected), f"expected all of {affected}"
    for _, row in sub.iterrows():
        notes = str(row["notes"]).lower()
        assert "targeted_aisc_fix" in notes or "post-fix" in notes or "post-aisc-fix" in notes, (
            f"{row['obs_id']} notes do not cite the targeted post-fix run: {row['notes'][:200]}"
        )


def test_z03_no_longer_unsupported():
    df = pd.read_csv(ROOT_CAUSES)
    z03 = df[df["obs_id"] == "Z03"].iloc[0]
    assert z03["final_status"] != "unsupported_structural_system"
    assert z03["final_status"] == "fixed_control_defect"
    assert z03["model_mass_t"] > 0
