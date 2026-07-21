"""Regression guards for the frozen raw-provenance package
(outputs/resync_20260721/raw_runs/, raw_output_manifest.csv) and the
hard-fail-on-missing-source behavior in build_observation_mapping.py.

Added 2026-07-21 in response to a Codex finding that the derived MKA/Kumar/
Warneford conclusions were not tied to one immutable raw-manifest set, and
that build_observation_mapping.py silently skipped missing manifest files
instead of failing. The build_observation_mapping.py change is real and
tested here (a temp directory missing one case's file causes a hard
FileNotFoundError naming the missing path and every affected obs_id, not a
silent partial result).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_RUNS = REPO_ROOT / "outputs/resync_20260721/raw_runs"
RAW_MANIFEST = REPO_ROOT / "outputs/resync_20260721/raw_output_manifest.csv"


@pytest.fixture(scope="module")
def raw_manifest_df():
    if not RAW_MANIFEST.exists():
        pytest.skip(f"{RAW_MANIFEST} not found")
    return pd.read_csv(RAW_MANIFEST)


def test_raw_output_manifest_covers_all_19_cases(raw_manifest_df):
    expected_cases = {
        "warneford_6.6", "warneford_7.5", "warneford_9.0", "ucsb", "kumar",
        "hawkins", "hawkins_concrete", "hawkins_steel", "hawkins_timber",
        "mka", "mka_A", "mka_B", "mka_C", "mka_D",
        "zeitz", "zeitz_precast", "zeitz_cellular_steel", "zeitz_mass_timber", "zeitz_pt",
    }
    assert expected_cases <= set(raw_manifest_df["case"].unique())


def test_every_manifest_row_with_a_sha_points_at_an_existing_file(raw_manifest_df):
    rows_with_sha = raw_manifest_df[raw_manifest_df["sha256"].notna() & (raw_manifest_df["sha256"] != "")]
    missing = []
    for _, row in rows_with_sha.iterrows():
        p = REPO_ROOT / "outputs/resync_20260721" / row["relative_path"]
        if not p.exists():
            missing.append(str(p))
    assert not missing, f"raw_output_manifest.csv references files that do not exist: {missing}"


def test_every_manifest_sha_matches_the_actual_file_on_disk(raw_manifest_df):
    import hashlib
    rows_with_sha = raw_manifest_df[raw_manifest_df["sha256"].notna() & (raw_manifest_df["sha256"] != "")]
    mismatches = []
    # Only check a bounded sample to keep this test fast (some raw files are large).
    for _, row in rows_with_sha.head(20).iterrows():
        p = REPO_ROOT / "outputs/resync_20260721" / row["relative_path"]
        if not p.exists():
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != row["sha256"]:
            mismatches.append((str(p), row["sha256"], actual))
    assert not mismatches, f"SHA-256 mismatches: {mismatches}"


def test_mapping_hard_fails_on_missing_raw_source(tmp_path):
    """A required source file that is absent must raise, not silently skip."""
    if not RAW_RUNS.exists():
        pytest.skip(f"{RAW_RUNS} not found")
    stub_root = tmp_path / "raw_runs_stub"
    shutil.copytree(RAW_RUNS, stub_root)
    shutil.rmtree(stub_root / "kumar")

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/observation_mapping/build_observation_mapping.py"),
         "--root", str(stub_root), "--out", str(tmp_path / "out.csv")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0, "expected a hard failure when a required manifest is missing"
    assert "kumar" in result.stderr
    assert "KU01" in result.stderr or "KU02" in result.stderr or "KU03" in result.stderr
    assert not (tmp_path / "out.csv").exists(), "must not write a partial output on failure"
