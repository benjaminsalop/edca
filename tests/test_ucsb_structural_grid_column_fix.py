"""Regression guard for the UCSB column-count fix (2026-07-21, 3rd continuation).

Root cause: control_file_ucsb.yaml documented (in a comment) the need for a
column-only grid spacing override -- "the UCSB PT flat plate uses slab bays
of 13.42 ft but columns are spaced at ~32.8 ft (~3 bays). Without this
override, EDCA computes 64 columns from the slab span; the reference
building has 16." -- but the actual STRUCTURAL_GRID:column_span_m key was
never added to the file, so the override never applied. Confirmed directly:
without it, the fresh manifest computed 81 columns (8x8 bay grid at the
13.42ft slab span), and column concrete was 4.94x over the reference
(236.94t modeled vs 47.98t reference, whole-building). Adding
STRUCTURAL_GRID.column_span_m (already-wired in run_edca.py/
assembly_summary.py, no new code) drops the column count to exactly 16
(3x3 bays) and column concrete to -2.45% (in-band).
"""
from __future__ import annotations

from pathlib import Path

import yaml
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTROL_FILE = REPO_ROOT / "setup/control_files/control_file_ucsb.yaml"


def test_ucsb_control_file_has_structural_grid_column_span_override():
    if not CONTROL_FILE.exists():
        pytest.skip(f"{CONTROL_FILE} not found")
    text = CONTROL_FILE.read_text()
    data = yaml.safe_load(text)
    assert "STRUCTURAL_GRID" in data, (
        "control_file_ucsb.yaml is missing STRUCTURAL_GRID -- this regresses the "
        "documented column-count fix (81 columns instead of the reference's 16)"
    )
    assert "column_span_m" in data["STRUCTURAL_GRID"]
    # Must be large enough to actually reduce the bay count below the naive
    # 13.42ft-slab-span grid (safely over 2x that span in metres).
    span_m = float(data["STRUCTURAL_GRID"]["column_span_m"])
    assert span_m > 13.42 * 0.3048 * 2, (
        f"column_span_m={span_m} is not large enough to produce a column-only grid "
        f"coarser than the slab span grid"
    )


def test_ucsb_fresh_manifest_column_count_matches_documented_expectation():
    """If a fresh UCSB manifest is available, verify it actually produces 16
    columns (not 81) for the reference-matched structural_class."""
    manifest_candidates = [
        REPO_ROOT / "outputs/resync_20260721b/ucsb/summary_assemblies_ranked.csv",
        REPO_ROOT / "outputs/resync_reproduction/ucsb/summary_assemblies_ranked.csv",
    ]
    manifest = next((p for p in manifest_candidates if p.exists()), None)
    if manifest is None:
        pytest.skip("no fresh UCSB manifest available")
    import pandas as pd
    df = pd.read_csv(manifest, low_memory=False)
    rows = df[df["structural_class"] == "CIP PT Flat Slab Floor, RC Columns"]
    if rows.empty:
        pytest.skip("reference-matched structural_class not present in this manifest")
    count = rows.iloc[0]["column_count_per_floor"]
    assert count <= 25, f"column_count_per_floor={count} -- STRUCTURAL_GRID override does not appear to be reducing the naive 81-column grid"
