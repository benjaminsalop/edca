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
after both: outputs/resync_20260721/zeitz_pt/components/beam/candidates_beam.csv
shows every non-timber primary beam candidate fails at the corrected ~17.9m
governing beam span (span_too_short/moment_too_low) -- a genuine catalog
capacity gap (no RC/steel/precast beam section in the catalog has adequate
moment capacity for a ~18m parking-garage span), not a remaining logic bug.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ZEITZ_PT_SUMMARY = REPO_ROOT / "outputs/resync_20260721/zeitz_pt/summary_assemblies_ranked_mass.csv"


@pytest.mark.xfail(
    reason=(
        "Genuine catalog beam-capacity gap at Zeitz PT's corrected ~17.9m governing beam span "
        "(see components/beam/candidates_beam.csv: every non-timber beam fails moment_too_low/"
        "span_too_short). Floor-level PT eligibility is fixed and verified; the assembly still "
        "cannot complete because no adequate primary beam exists in the catalog for this span. "
        "Will XPASS (visibly, not silently) once new deep/strong beam catalog entries close "
        "this gap in a future session."
    ),
    strict=True,
)
def test_zeitz_pt_produces_nonzero_floor_mass():
    if not ZEITZ_PT_SUMMARY.exists():
        pytest.skip(f"{ZEITZ_PT_SUMMARY} not found -- resync not available")
    df = pd.read_csv(ZEITZ_PT_SUMMARY, low_memory=False)
    pt_mass = df.get("floor_pt_mass_kg", pd.Series([0.0]))
    assert pt_mass.fillna(0).gt(0).any(), "expected at least one winning assembly with nonzero floor_pt_mass_kg"
