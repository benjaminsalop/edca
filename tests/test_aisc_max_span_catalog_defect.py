"""AISC steel-beam candidate eligibility -- the confirmed max_span defect and its fix.

Background (2026-07-21, prior session): the AISC beam catalog's `max_span`
field is a data-population defect -- consistently only ~5-8x each section's
own depth for every AISC row, far below realistic steel-beam span capacity
(real sections commonly reach 15-30x depth under genuine moment/deflection
design). `pass_steel_beam_sls` (governed by
`steel_beam_max_span_depth_ratio`, aka `STEEL_BEAM_MAX_SPAN_DEPTH_RATIO` in
control files) is the same kind of fixed-ratio proxy, not a per-section
calculation. Both were confirmed (this repo's git history) to falsely reject
genuinely adequate light/shallow sections, forcing selection of the heaviest
available section.

Fix (this session): `_component_pass_flags` no longer treats either proxy as
decisive for steel beams with complete catalog section data. A new function,
`_steel_beam_code_check_rows`, runs a real EC3 moment/shear/deflection check
(reusing the existing, already-validated `code_checks/steel_beam.py`) at each
row's own real depth and the actual governing service-level load, and RESCUES
`pass_span`/`pass_steel_beam_sls` only for rows a real calculation confirms
adequate. The catalog's own `max_span` data is intentionally left unchanged
(regenerating it with a replacement arbitrary ratio was explicitly out of
scope) -- the fix is at the eligibility layer, not the catalog.

The first test below replaces this file's previous xfail (which asserted the
raw catalog max_span/depth ratio was not tightly clustered -- an assertion
about DATA that intentionally remains true, since the catalog itself is
untouched) with an assertion about ELIGIBILITY BEHAVIOR: a light section
whose catalog max_span is far too low is still granted eligibility once a
real check confirms it is adequate. This is the actual defect described
above, now fixed; the raw-catalog-ratio assertion was never itself the
production behavior and is superseded here rather than left as a stale xfail.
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
    return SimpleNamespace(resolved_code_family="", num_floors=1, fire_resistance_period=60)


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
    )


def test_light_adequate_aisc_section_passes_despite_low_catalog_max_span():
    """aisc_w530x66: catalog max_span=2.66m (far below the 9.0m demand span --
    exactly the confirmed defect pattern), but real moment (538.2kNm >
    ~478kNm demand), shear, and EC3 deflection are all genuinely adequate.
    Must be eligible (pass_span, pass_steel_beam_sls, pass_overall all True)."""
    d = _run_pass_flags(("aisc_w530x66",))
    row = d.iloc[0]
    assert row["max_span"] * 0.3048 < _SPAN_M, "test setup check: catalog max_span should be far below the demand span"
    assert bool(row["steel_beam_checked"]), "expected the real EC3 check to have run for this row"
    assert bool(row["pass_moment"]), "expected genuine moment capacity to be adequate"
    assert bool(row["pass_shear"]), "expected genuine shear capacity to be adequate"
    assert bool(row["pass_steel_beam_deflection"]), "expected the real deflection check to pass"
    assert bool(row["pass_span"]), "a genuinely adequate section must not be rejected on stale catalog max_span alone"
    assert bool(row["pass_steel_beam_sls"]), "the real deflection result must govern, not the fixed depth-ratio proxy"
    assert bool(row["pass_overall"]), "the section should be fully eligible"


def test_inadequate_light_section_still_fails_the_real_checks():
    """aisc_w310x52: a genuinely lighter/weaker section whose real moment
    capacity (289.5kNm) is below the same demand (~478kNm). The eligibility
    fix must not rescue a row that actually fails a real check -- it only
    rescues rows a real calculation confirms adequate."""
    d = _run_pass_flags(("aisc_w310x52",))
    row = d.iloc[0]
    assert not bool(row["pass_moment"]), "test setup check: this section's real moment capacity should be inadequate"
    assert not bool(row["pass_overall"]), "an inadequate section must still fail overall eligibility"


def test_heaviest_section_is_not_the_only_survivor():
    """Before the fix, only the heaviest catalog section (whose depth-derived
    max_span happened to clear the demand span) survived the static gate.
    With the fix, a genuinely adequate light section (aisc_w530x66, ~20kg/m)
    and the previously-only-survivor heavy section (aisc_w1100x548,
    ~548kg/m) are BOTH eligible -- the optimizer can choose based on the
    actual mass/carbon objective, not a pre-filtered field of one."""
    d = _run_pass_flags(("aisc_w530x66", "aisc_w1100x548"))
    light = d[d["beam_system_id"] == "aisc_w530x66"].iloc[0]
    heavy = d[d["beam_system_id"] == "aisc_w1100x548"].iloc[0]
    assert bool(light["pass_overall"]), "the light, genuinely adequate section must survive alongside the heavy one"
    assert bool(heavy["pass_overall"]), "the heavy section should also still be eligible (never rejected by this fix)"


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
