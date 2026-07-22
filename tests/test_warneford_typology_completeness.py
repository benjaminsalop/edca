"""Phase 8 targeted tests for the Waffle Slab / Composite Deck typologies added
this session (see outputs/resync_20260721/warneford_new_observations_registry.csv,
scripts/observation_mapping/design_option_rules.csv Warneford entries).

These two typologies have genuine reference data in the Warneford comparison
workbook's '6.6x6.6'/'6.6x7.5'/'6.6x9.0' sheets (component-level "Weight (1
level)" masses) and genuine modeled candidates in every frozen Warneford
manifest (structural_class="CIP Waffle Slab Floor, RC Columns" /
"Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel
Columns"), but had no design_option_rules.csv entry or observation registry
row until this pass -- a real mapping gap, not a genuine absence of data.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WARNEFORD_DECOMP = REPO_ROOT / "outputs/resync_20260721/validation_warneford_decomposition.csv"
ROOT_CAUSES = REPO_ROOT / "outputs/resync_20260721/validation_root_causes.csv"
CELL_MAPPING = REPO_ROOT / "outputs/resync_20260721/validation_workbook_cell_mapping.csv"
RAW_RUNS = REPO_ROOT / "outputs/resync_20260721/raw_runs"
SUPPLEMENTAL = REPO_ROOT / "outputs/resync_20260721/warneford_new_observations_registry.csv"
HAWKINS_SUPPLEMENTAL = REPO_ROOT / "outputs/resync_20260721/hawkins_new_observations_registry.csv"
UCSB_SUPPLEMENTAL = REPO_ROOT / "outputs/resync_20260721/ucsb_new_observations_registry.csv"


def test_all_eight_warneford_typologies_have_a_final_status():
    if not WARNEFORD_DECOMP.exists():
        pytest.skip(f"{WARNEFORD_DECOMP} not found")
    df = pd.read_csv(WARNEFORD_DECOMP)
    assert len(df) == 8, f"expected 8 Warneford typologies, found {len(df)}: {df['typology'].tolist()}"
    assert (df["n_observations"] > 0).all(), f"typologies with zero observations: {df.loc[df['n_observations'] == 0, 'typology'].tolist()}"


def test_waffle_and_composite_deck_rows_present_in_root_causes():
    if not ROOT_CAUSES.exists():
        pytest.skip(f"{ROOT_CAUSES} not found")
    df = pd.read_csv(ROOT_CAUSES)
    waffle = df[df["design_option"].str.startswith("Waffle Slab", na=False)]
    composite = df[df["design_option"].str.startswith("Composite Steel frame", na=False)]
    assert len(waffle) == 12, f"expected 12 Waffle Slab rows (4 components x 3 spans), found {len(waffle)}"
    assert len(composite) == 18, f"expected 18 Composite Deck rows (6 components x 3 spans), found {len(composite)}"
    # No blank model_mass_t for either typology (both are real, comparable data).
    assert waffle["model_mass_t"].notna().all()
    assert composite["model_mass_t"].notna().all()


def test_warneford_workbook_verification_has_no_mismatches():
    """2026-07-21 release-integration pass: regenerate_warneford() now writes
    literal T/U values for every real data row (fixing the openpyxl formula-
    round-trip data_only=None defect), not just the 30 spot-checked Waffle/
    Composite Deck cells from the prior pass -- so this checks the full,
    much larger set instead of the old 30-row constant."""
    if not CELL_MAPPING.exists():
        pytest.skip(f"{CELL_MAPPING} not found")
    df = pd.read_csv(CELL_MAPPING)
    warneford_rows = df[df["semantic_category"].isin(["modeled_mass_1_level", "modeled_mass_3_levels"])]
    assert len(warneford_rows) > 250, f"expected the full literal-value set (~290 cells), found {len(warneford_rows)}"
    non_numeric = warneford_rows[pd.to_numeric(warneford_rows["value_or_formula"], errors="coerce").isna()]
    assert non_numeric.empty, f"workbook cells written with a non-numeric value: {non_numeric['destination_cell'].tolist()}"


def test_mapping_is_invariant_to_raw_row_order(tmp_path):
    """A required-by-instruction check: shuffling the raw candidate rows must
    not change which row build_observation_mapping.py selects (the filter is
    keyed on structural_class content, not row position)."""
    if not RAW_RUNS.exists():
        pytest.skip(f"{RAW_RUNS} not found")
    stub_root = tmp_path / "raw_runs_shuffled"
    shutil.copytree(RAW_RUNS, stub_root)
    path = stub_root / "warneford_6.6" / "summary_assemblies_ranked_mass.csv"
    df = pd.read_csv(path, low_memory=False)
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    shuffled.to_csv(path, index=False)

    out_path = tmp_path / "out_shuffled.csv"
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/observation_mapping/build_observation_mapping.py"),
         "--root", str(stub_root), "--out", str(out_path),
         "--supplemental", str(HAWKINS_SUPPLEMENTAL), "--supplemental", str(UCSB_SUPPLEMENTAL),
         "--supplemental", str(SUPPLEMENTAL)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    shuffled_out = pd.read_csv(out_path)

    baseline_path = tmp_path / "out_baseline.csv"
    result2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/observation_mapping/build_observation_mapping.py"),
         "--root", str(RAW_RUNS), "--out", str(baseline_path),
         "--supplemental", str(HAWKINS_SUPPLEMENTAL), "--supplemental", str(UCSB_SUPPLEMENTAL),
         "--supplemental", str(SUPPLEMENTAL)],
        capture_output=True, text=True,
    )
    assert result2.returncode == 0, result2.stderr
    baseline_out = pd.read_csv(baseline_path)

    w_shuffled = shuffled_out[shuffled_out["obs_id"].str.startswith("W7") | shuffled_out["obs_id"].str.match(r"W(8|9|10)")]
    w_baseline = baseline_out[baseline_out["obs_id"].str.startswith("W7") | baseline_out["obs_id"].str.match(r"W(8|9|10)")]
    pd.testing.assert_series_equal(
        w_shuffled.set_index("obs_id")["model_mass_t"].sort_index(),
        w_baseline.set_index("obs_id")["model_mass_t"].sort_index(),
    )
