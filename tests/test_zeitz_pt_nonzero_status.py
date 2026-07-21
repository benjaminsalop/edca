"""Documents the current, honest status of Zeitz PT output -- not yet nonzero.

This is an xfail, not a skip or a silently-passing assertion: it records that
the acceptance criterion "Zeitz PT produces a nonzero floor-system result"
is NOT met, for a specific, evidenced reason, so a future session (or CI)
gets an explicit, visible signal the moment this is fixed (the xfail will
start failing, i.e. XPASS, which pytest flags) rather than the test being
silently absent or lying about success.

Two real defects blocking this were fixed on 2026-07-21:
  1. control_file_zeitz_pt.yaml geometry (was a double-halved 9.22m/18.44m
     span assignment with stale timber-template comments).
  2. The derived PT-primary-beam floor family's span eligibility (was
     checked against the full bay span instead of a beam-shortened
     half-span) -- see test_pt_primary_beam_derived_span_eligibility.py.

Both fixes are real and independently tested. The reason PT is STILL zero
after both -- CORRECTED 2026-07-21 (3rd pass): the beam rejection at Zeitz's
~17.9m span is NOT a genuine catalog capacity gap as originally concluded.
Direct trace of components/beam/candidates_beam.csv shows 115 steel beam
rows with pass_moment=True (genuinely adequate moment capacity) but
pass_span=False -- the SAME AISC max_span catalog data-population defect
confirmed for MKA Design B (see test_aisc_max_span_catalog_defect.py):
max_span is populated as only ~5-8x each section's own depth, far below
realistic span capacity, so every section shallower than ~2.2-3.6m is
falsely rejected on a static span basis regardless of true capacity. This is
a fixed_control_defect (catalog data), not an inherent structural-system
limitation -- reclassified from unsupported_structural_system accordingly in
validation_root_causes.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ZEITZ_PT_SUMMARY = REPO_ROOT / "outputs/resync_20260721/zeitz_pt/summary_assemblies_ranked_mass.csv"


@pytest.mark.xfail(
    reason=(
        "AISC max_span catalog data-population defect (same root cause as MKA Design B, see "
        "test_aisc_max_span_catalog_defect.py) falsely rejects 115 steel beams with genuinely "
        "adequate moment capacity at Zeitz PT's ~17.9m span on a static span basis. Floor-level PT "
        "eligibility is fixed and verified; the assembly still cannot complete. Will XPASS once the "
        "AISC max_span column is regenerated from a real per-section criterion."
    ),
    strict=True,
)
def test_zeitz_pt_produces_nonzero_floor_mass():
    if not ZEITZ_PT_SUMMARY.exists():
        pytest.skip(f"{ZEITZ_PT_SUMMARY} not found -- resync not available")
    df = pd.read_csv(ZEITZ_PT_SUMMARY, low_memory=False)
    pt_mass = df.get("floor_pt_mass_kg", pd.Series([0.0]))
    assert pt_mass.fillna(0).gt(0).any(), "expected at least one winning assembly with nonzero floor_pt_mass_kg"
