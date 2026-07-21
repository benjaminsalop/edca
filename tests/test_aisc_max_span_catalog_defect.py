"""Documents the confirmed MKA Design B root cause: the AISC beam catalog's
max_span field is a data-population defect (~5-8x beam depth for every
section, far below realistic steel-beam span capacity), not a units or
layout-duplication bug (both hypotheses tested and disproved this session).

This is an xfail, not a fix -- correcting max_span requires a real
deflection/code-based derivation per section (out of scope to fabricate
here, see validation_mka_design_b_decomposition.csv). The test documents the
defect precisely so it doesn't need re-discovering, and will visibly XPASS
once the catalog is regenerated with a real max_span criterion.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BEAM_CATALOG = REPO_ROOT / "inputs/canonical/beam_systems.csv"


@pytest.mark.xfail(
    reason=(
        "Confirmed 2026-07-21: AISC beam catalog max_span is ~5-8x beam depth for every section "
        "(e.g. aisc_w530x66: depth=0.526m, max_span=2.66m; aisc_w200x100: depth=0.229m, "
        "max_span=1.82m) -- a data-population defect, not a realistic span capacity (real steel "
        "beams commonly reach 15-30x depth under genuine moment/deflection design). This forces "
        "MKA Design B (and any other manifest using AISC steel beams at spans beyond ~2-3m) to "
        "reject every light/shallow section on a static span basis and select the heaviest "
        "available section whose depth-derived max_span barely clears the demand span. Will XPASS "
        "once the catalog's AISC max_span column is regenerated from a real per-section criterion."
    ),
    strict=True,
)
def test_aisc_max_span_is_not_just_a_multiple_of_depth():
    if not BEAM_CATALOG.exists():
        pytest.skip(f"{BEAM_CATALOG} not found")
    df = pd.read_csv(BEAM_CATALOG, low_memory=False)
    aisc = df[df["manufacturer"] == "AISC"].drop_duplicates("beam_system_id").copy()
    if aisc.empty:
        pytest.skip("no AISC rows found")
    aisc["depth_m"] = aisc["beam_depth"] * 0.3048
    aisc["max_span_m"] = aisc["max_span"] * 0.3048
    ratio = aisc["max_span_m"] / aisc["depth_m"]
    # A genuine, per-section-derived max_span should show much more spread
    # (governed by moment/deflection capacity, which varies with section
    # shape, not just depth) than a simple depth multiple. Assert the ratio
    # is NOT tightly clustered in the ~5-8x band that indicates the defect.
    assert not (ratio.quantile(0.9) < 10), (
        f"AISC max_span/depth ratio 90th percentile = {ratio.quantile(0.9):.2f} -- "
        "still looks like a simple depth multiple, not a real span capacity"
    )
