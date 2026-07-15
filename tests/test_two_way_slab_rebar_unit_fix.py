"""Regression guards for the two-way RC slab rebar code-check override
(_evaluate_component_carbon, run_edca.py) millimetre/metre unit bug.

Root cause: the override read the catalog's `slab_depth`/`overall_depth`
field (recorded in millimetres for metric rows, e.g. slab_depth=275 for a
275mm slab, matching concrete_volume=0.275 m3/m2) and passed it directly as
`h_m` (metres) to check_rc_beam without converting -- treating a 275mm slab
as a 275-metre slab. The resulting ~275m effective depth inflated the EC2
As_min floor (which scales linearly with effective depth) by ~1000x,
producing a physically impossible rebar quantity that then survived
unchallenged because check_rc_beam still reported "success" (a deep enough
section always has more than enough capacity, so no check ever failed).

Discovered via obs_id W06/W34/W54 (Warneford "2Way RC Slab", all 3 spans)
during the observation-mapping evaluation: floor_rebar_mass_kg came out at
~11.9x the sibling floor_concrete_mass_kg for the identical winning variant
(ec_cip_twoway_275_62) at every span -- physically impossible (reinforcement
is embedded within, and therefore always less than, the concrete volume of
the same member) and suspicious in its own right for being span-invariant
(expected to vary with moment demand, which is a function of span).
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.core.carbon import load_materials_table
from edca_code.scripts.run_edca import _evaluate_component_carbon

MATERIALS_PATH = "inputs/canonical/materials.csv"

# Real production values for the catalog family that exposed the defect
# (ec_cip_twoway_275, floor_variant_id ec_cip_twoway_275_62).
_REAL_SLAB_DEPTH_MM = 275.0
_REAL_CONCRETE_VOLUME_M3_PER_M2 = 0.275
_REAL_CATALOG_REBAR_VOLUME_M3_PER_M2 = 0.002273

_REQUIRED_LOADS = {
    "max_sdl": 1.0, "max_ll": 5.0, "max_total": 6.0,
    "max_factored_sdl": 1.35, "max_factored_ll": 7.5, "max_factored_total": 8.85,
}


@pytest.fixture(scope="module")
def materials_df() -> pd.DataFrame:
    return load_materials_table(MATERIALS_PATH).set_index("material_id")


def _two_way_slab_row(slab_depth) -> dict:
    return {
        "component": "floor",
        "system_variant": "ec_cip_twoway_275_62",
        "system_family": "ec_cip_twoway_275",
        "floor_type": "two_way_slab",
        "material_family": "concrete",
        "beam_requirements": "primary",
        "slab_depth": slab_depth,
        "overall_depth": slab_depth,
        "concrete_volume": _REAL_CONCRETE_VOLUME_M3_PER_M2,
        "rebar_volume": _REAL_CATALOG_REBAR_VOLUME_M3_PER_M2,
        "pt_volume": 0.0,
        "screed_volume": 0.0,
        "steel_volume": 0.0,
        "timber_volume": 0.0,
        "material_concrete_id": "concrete",
        "material_rebar_id": "rebar",
        "sdl": 2.0, "ll": 4.0, "max_span": 7.5,
        "unit": "metric",
    }


def _evaluate(materials_df, slab_depth, span_x_m=6.6, span_y_m=6.6,
              storey_count=3, governing_bay_span_m=6.6) -> pd.Series:
    df = pd.DataFrame([_two_way_slab_row(slab_depth)])
    evaluated, _ = _evaluate_component_carbon(
        df, materials_df, span_x_m=span_x_m, span_y_m=span_y_m, storey_height_m=3.1,
        required_loads=_REQUIRED_LOADS, trib_width_m=span_y_m, storey_count=storey_count,
        governing_bay_span_m=governing_bay_span_m,
    )
    return evaluated.iloc[0]


# ---------------------------------------------------------------------------
# Units: millimetre catalog depth must not be treated as metres
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("span_x,span_y,governing", [
    (6.6, 6.6, 6.6),   # warneford_6.6: square bay
    (6.6, 6.6, 7.5),   # warneford_7.5: rectangular bay, 7.5m governing
    (6.6, 6.6, 9.0),   # warneford_9.0: rectangular bay, 9.0m governing
])
def test_millimetre_slab_depth_gives_physically_plausible_rebar_ratio(materials_df, span_x, span_y, governing):
    """Reinforcement volume must never exceed a small fraction of the
    concrete volume of the same member -- no real RC design code permits
    anywhere near 1:1, let alone the ~11.9:1 this defect produced. This is
    the direct regression guard for W06/W34/W54."""
    r = _evaluate(materials_df, _REAL_SLAB_DEPTH_MM, span_x, span_y, governing_bay_span_m=governing)
    ratio = r["rebar_volume_per_m2"] / r["concrete_volume_per_m2"]
    assert ratio < 0.15, f"reinforcement ratio {ratio:.3f} is not physically credible (governing span={governing})"


def test_millimetre_and_prenormalized_metre_depth_agree(materials_df):
    """A depth already expressed in metres (<=10, the same magnitude
    threshold _values_to_m uses elsewhere in this codebase) must be left
    unconverted, and must give the identical result to the equivalent
    millimetre value being correctly divided by 1000 -- confirming the fix
    is a real unit-detection, not a hidden depth-specific hack."""
    r_mm = _evaluate(materials_df, _REAL_SLAB_DEPTH_MM)
    r_m = _evaluate(materials_df, _REAL_SLAB_DEPTH_MM / 1000.0)
    assert r_mm["rebar_volume_per_m2"] == pytest.approx(r_m["rebar_volume_per_m2"])
    assert r_mm["concrete_volume_per_m2"] == pytest.approx(r_m["concrete_volume_per_m2"])


def test_unconverted_bug_would_have_failed_this_test():
    """Direct dimensional check (independent of the pipeline) confirming
    the magnitude of the original defect: passing the raw catalog value
    (275) straight through as check_rc_beam's h_m (metres) argument, with
    no unit conversion, inflates As_req by three orders of magnitude
    relative to the physically correct 0.275 m depth."""
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    correct = check_rc_beam(h_m=0.275, b_m=1.0, L_m=6.6, g_k=1.0, q_k=5.0,
                             c_nom_mm=25.0, phi_main_mm=12.0, phi_link_mm=0.0, log_messages=False)
    bug = check_rc_beam(h_m=275.0, b_m=1.0, L_m=6.6, g_k=1.0, q_k=5.0,
                         c_nom_mm=25.0, phi_main_mm=12.0, phi_link_mm=0.0, log_messages=False)
    assert bug["As_req_mm2"] / correct["As_req_mm2"] > 100


# ---------------------------------------------------------------------------
# Bay/layout replication: rebar demand must respond to real geometry, not
# collapse to a span-invariant constant (the observed symptom of the bug)
# ---------------------------------------------------------------------------

def test_rebar_intensity_still_varies_with_governing_span(materials_df):
    """Before the fix, W06/W34/W54 reported byte-identical rebar mass at
    6.6m, 7.5m and 9.0m governing spans -- impossible for a genuine
    span-dependent flexural design. After the fix, the code-check component
    (when it exceeds the catalog fallback) must scale with span; here we
    assert the underlying check_rc_beam demand strictly increases with
    governing span, which is the mechanism that should flow through once
    the override becomes the binding term at longer spans."""
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    demands = [
        check_rc_beam(h_m=0.275, b_m=1.0, L_m=L, g_k=1.0, q_k=5.0,
                       c_nom_mm=25.0, phi_main_mm=12.0, phi_link_mm=0.0, log_messages=False)["As_req_mm2"]
        for L in (6.6, 7.5, 9.0)
    ]
    assert demands[0] < demands[1] < demands[2]


# ---------------------------------------------------------------------------
# GFA/floor-count normalization: the floor component's per-m2 basis must
# stay independent of storey_count (replication to whole-building totals
# happens later, in assembly_summary, not inside per-component evaluation)
# ---------------------------------------------------------------------------

def test_floor_rebar_intensity_independent_of_storey_count(materials_df):
    r1 = _evaluate(materials_df, _REAL_SLAB_DEPTH_MM, storey_count=1)
    r3 = _evaluate(materials_df, _REAL_SLAB_DEPTH_MM, storey_count=3)
    assert r1["rebar_volume_per_m2"] == pytest.approx(r3["rebar_volume_per_m2"])
    assert r1["concrete_volume_per_m2"] == pytest.approx(r3["concrete_volume_per_m2"])
