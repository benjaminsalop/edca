"""AISC eligibility fails closed instead of borrowing the EC3 checker.

The catalog's known `max_span` defect remains a data issue. It cannot be
worked around by applying EC3 equations to AISC members; a genuine AISC
strength, stability and serviceability implementation is required.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BEAM_CATALOG = REPO_ROOT / "inputs/canonical/beam_systems.csv"

import sys
sys.path.insert(0, str(REPO_ROOT))
from edca_code.scripts.run_edca import _component_pass_flags  # noqa: E402


def _load_rows(*beam_system_ids: str) -> pd.DataFrame:
    if not BEAM_CATALOG.exists():
        pytest.skip(f"{BEAM_CATALOG} not found")
    df = pd.read_csv(BEAM_CATALOG, low_memory=False)
    rows = df[df["beam_system_id"].isin(beam_system_ids)].copy()
    if len(rows) != len(beam_system_ids):
        pytest.skip(f"expected catalog rows {beam_system_ids!r} not all found in {BEAM_CATALOG}")
    return rows.reset_index(drop=True)


def _stub_control_file():
    # Deliberately generic -- no case-study name, no manifest-specific values.
    # resolved_code_family="" so the EC/ACI code-family filter (which is not
    # under test here) does not gate on these rows' unit metadata.
    return SimpleNamespace(resolved_code_family="ASCE", num_floors=1, fire_resistance_period=60)


# A realistic 9.0m-span, 6.0m-tributary-width floor-beam scenario: unfactored
# SDL=2.5kPa, LL=3.0kPa (factored ULS total = 1.35*2.5+1.5*3.0 = 7.875 kPa).
# Chosen so the demand moment (~478kNm) sits comfortably under a genuinely
# adequate light AISC section's real moment capacity, and comfortably over an
# genuinely inadequate section's capacity -- not tuned to reproduce any
# specific case study's numbers.
_SPAN_M = 9.0
_TRIB_M = 6.0
_REQUIRED_LOADS = {"max_factored_total": 7.875, "max_sdl": 2.5, "max_ll": 3.0}


def _run_pass_flags(beam_system_ids: tuple[str, ...]) -> pd.DataFrame:
    rows = _load_rows(*beam_system_ids)
    return _component_pass_flags(
        rows, component="beam", cf=_stub_control_file(),
        span_values=[_SPAN_M], required_loads=_REQUIRED_LOADS,
        trib_width_m=_TRIB_M,
        # This test isolates the known max_span defect.  Full lateral restraint
        # is therefore an explicit verified test assumption, not a production
        # default inferred from the section catalog.
        steel_beams_fully_restrained=True,
    )


def test_plain_steel_candidate_fails_scope_without_verified_restraint():
    rows = _load_rows("aisc_w530x66")
    out = _component_pass_flags(
        rows, component="beam", cf=_stub_control_file(),
        span_values=[_SPAN_M], required_loads=_REQUIRED_LOADS,
        trib_width_m=_TRIB_M,
    )
    row = out.iloc[0]
    assert not bool(row["pass_steel_beam_design_scope"])
    assert not bool(row["pass_overall"])
    assert "full_lateral_restraint_not_verified" in row["steel_beam_scope_reason"]


def test_aisc_section_uses_aisc_lrfd_when_restraint_is_verified():
    """A restrained AISC W-shape is checked with the ASCE/AISC path."""
    d = _run_pass_flags(("aisc_w530x66",))
    row = d.iloc[0]
    assert row["max_span"] * 0.3048 < _SPAN_M, "test setup check: catalog max_span should be far below the demand span"
    assert bool(row["steel_beam_checked"])
    assert bool(row["pass_moment"]), "expected genuine moment capacity to be adequate"
    assert bool(row["pass_shear"]), "expected genuine shear capacity to be adequate"
    assert bool(row["pass_steel_beam_design_scope"])
    assert "aisc360" in row["steel_beam_scope_reason"]


def test_inadequate_light_section_still_fails_the_real_checks():
    """aisc_w310x52: a genuinely lighter/weaker section whose real moment
    capacity (289.5kNm) is below the same demand (~478kNm). The eligibility
    fix must not rescue a row that actually fails a real check -- it only
    rescues rows a real calculation confirms adequate."""
    d = _run_pass_flags(("aisc_w310x52",))
    row = d.iloc[0]
    assert not bool(row["pass_moment"]), "test setup check: this section's real moment capacity should be inadequate"
    assert not bool(row["pass_overall"]), "an inadequate section must still fail overall eligibility"


def test_aisc_check_keeps_inadequate_sections_ineligible():
    d = _run_pass_flags(("aisc_w310x52", "aisc_w1100x548"))
    light = d[d["beam_system_id"] == "aisc_w310x52"].iloc[0]
    heavy = d[d["beam_system_id"] == "aisc_w1100x548"].iloc[0]
    assert not bool(light["pass_overall"])
    assert bool(heavy["pass_steel_beam_design_scope"])


def test_eligibility_fix_is_generic_not_case_specific():
    """The production fix must be a generic engineering check (real EC3
    moment/shear/deflection), not something scoped or tuned to any one case
    study's control file or reference numbers."""
    source = (REPO_ROOT / "edca_code/scripts/run_edca.py").read_text()
    # Only check the substrings the new function/constants actually
    # contributed -- the surrounding file legitimately mentions case studies
    # elsewhere (e.g. other docstrings), so isolate the added region.
    start = source.index("_AISC_STEEL_FY_MPA = 345.0")
    end = source.index("def _component_pass_flags(")
    added_region = source[start:end]
    forbidden = ["mka", "zeitz", "warneford", "hawkins", "ucsb", "kumar"]
    lowered = added_region.lower()
    hits = [term for term in forbidden if term in lowered]
    assert not hits, f"the AISC eligibility fix must be generic; found case-specific reference(s): {hits}"
