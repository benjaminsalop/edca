"""Direct regression guard for the two-way RC slab rebar unit fix (commit
096074f), addressing a QA gap in the original test file
(test_two_way_slab_rebar_unit_fix.py): those tests load the real
inputs/canonical/materials.csv via a repo-root-relative path, which is
fragile to the exact working directory / environment a harness runs pytest
from, and several of them assert only on a downstream *ratio* rather than
observing the actual defect mechanism directly.

This file is deliberately self-contained (a synthetic, in-memory
materials_df; no relative-path file reads) and asserts directly on the one
value the defect corrupts: the `h_m` keyword argument
_evaluate_component_carbon passes into check_rc_beam for a two-way slab's
rebar code-check override. That argument must be the slab depth in METRES
(0.275 for a 275mm slab); the pre-fix code passed the raw catalog value
(275, i.e. millimetres) unconverted.

Red-before/green-after, verified directly against both commits:
  - pre-fix parent (4089c8e, immediate parent of 096074f): captured h_m ==
    [275.0, 275.0]; rebar_volume_per_m2 == 1.0034 (3.65x the member's own
    concrete_volume_per_m2 == 0.275 -- physically impossible).
  - 096074f (this fix): captured h_m == [0.275, 0.275]; rebar_volume_per_m2
    == 0.002273 (0.83% of concrete volume -- an ordinary EC2 ratio).
"""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

import edca_code.scripts.code_checks.rc_beam as rc_beam_mod
from edca_code.scripts.run_edca import _evaluate_component_carbon

# Self-contained materials table -- no file I/O, no dependency on the repo's
# working directory or the live contents of inputs/canonical/materials.csv.
_MATERIALS_DF = pd.DataFrame([
    {"material_id": "concrete", "concrete_f_ck": 40.0, "density": 2400.0},
    {"material_id": "rebar",    "steel_fy": 500.0,     "density": 7850.0},
]).set_index("material_id")

_REQUIRED_LOADS = {
    "max_sdl": 1.0, "max_ll": 5.0, "max_total": 6.0,
    "max_factored_sdl": 1.35, "max_factored_ll": 7.5, "max_factored_total": 8.85,
}


def _two_way_slab_row(slab_depth: float) -> dict:
    """A minimal but real RC two-way slab row -- the exact catalog family
    (ec_cip_twoway_275) and reference catalog values (concrete_volume,
    static catalog rebar_volume) that exposed W06/W34/W54."""
    return {
        "component": "floor",
        "system_variant": "ec_cip_twoway_275_62",
        "system_family": "ec_cip_twoway_275",
        "floor_type": "two_way_slab",
        "material_family": "concrete",
        "beam_requirements": "primary",
        "slab_depth": slab_depth,
        "overall_depth": slab_depth,
        "concrete_volume": 0.275,
        "rebar_volume": 0.002273,
        "pt_volume": 0.0,
        "screed_volume": 0.0,
        "steel_volume": 0.0,
        "timber_volume": 0.0,
        "material_concrete_id": "concrete",
        "material_rebar_id": "rebar",
        "sdl": 2.0, "ll": 4.0, "max_span": 7.5,
        "unit": "metric",
    }


def _evaluate_and_capture_h_m(slab_depth: float, *, span_x_m=6.6, span_y_m=6.6,
                               governing_bay_span_m=6.6):
    """Run _evaluate_component_carbon through the real two-way-slab rebar
    override path, spying on every h_m value it passes to check_rc_beam."""
    captured: list[float] = []
    real_check_rc_beam = rc_beam_mod.check_rc_beam

    def _spy(*args, **kwargs):
        if "h_m" in kwargs:
            captured.append(kwargs["h_m"])
        return real_check_rc_beam(*args, **kwargs)

    df = pd.DataFrame([_two_way_slab_row(slab_depth)])
    with patch.object(rc_beam_mod, "check_rc_beam", side_effect=_spy):
        evaluated, _ = _evaluate_component_carbon(
            df, _MATERIALS_DF, span_x_m=span_x_m, span_y_m=span_y_m, storey_height_m=3.1,
            required_loads=_REQUIRED_LOADS, trib_width_m=span_y_m, storey_count=3,
            governing_bay_span_m=governing_bay_span_m,
        )
    return captured, evaluated.iloc[0]


def test_two_way_slab_rebar_check_receives_depth_in_metres_not_millimetres():
    """Exercises _evaluate_component_carbon through the actual RC
    two-way-slab rebar code-check path with the real catalog's raw
    slab_depth=275 (millimetres). Directly observes the h_m argument passed
    into check_rc_beam -- the exact value the defect corrupted -- rather
    than inferring it from a downstream ratio.

    On the pre-fix parent (4089c8e) this asserts h_m == 0.275 and FAILS,
    because the unpatched code actually passes h_m == 275.0 (the raw,
    unconverted catalog value, i.e. the slab treated as 275 metres thick).
    On 096074f this passes: h_m == 0.275 for both design-strip directions.
    """
    captured, _ = _evaluate_and_capture_h_m(275.0)
    assert captured, "check_rc_beam was never called -- eligibility filter or fixture drifted"
    for h_m in captured:
        assert h_m == pytest.approx(0.275), (
            f"check_rc_beam received h_m={h_m}, expected 0.275 m for a 275mm slab "
            "(pre-fix defect passes the raw millimetre value, 275.0, unconverted)"
        )


def test_two_way_slab_rebar_mass_stays_within_engineering_order_of_magnitude():
    """Engineering order-of-magnitude bound on the OUTPUT, not an
    implementation detail: reinforcement volume can never approach, let
    alone exceed, the concrete volume of the same member -- no EC2 (or any
    other) RC design permits areas of steel anywhere near 100% of the
    gross section. The pre-fix defect produced rebar_volume_per_m2=1.0034
    against concrete_volume_per_m2=0.275 (a 365% ratio); this asserts the
    ratio stays under a generously permissive 15% ceiling (real slabs are
    typically 0.5-3%)."""
    _, r = _evaluate_and_capture_h_m(275.0)
    ratio = r["rebar_volume_per_m2"] / r["concrete_volume_per_m2"]
    assert ratio < 0.15, f"reinforcement ratio {ratio:.3f} is not physically credible"


@pytest.mark.parametrize("depth_value,label", [(275.0, "275 mm"), (0.275, "0.275 m")])
def test_millimetre_and_metre_catalog_depth_representations_are_equivalent(depth_value, label):
    """Unit-equivalence: a catalog depth recorded as 275 (millimetres,
    the real catalog's own convention) and one recorded as 0.275 (metres)
    describe the identical physical slab and must produce identical
    reinforcement quantities. Both parametrizations are checked against
    the same expected h_m=0.275 and the same expected rebar intensity, so
    this fails immediately (for the mm case) against the pre-fix parent."""
    captured, r = _evaluate_and_capture_h_m(depth_value)
    for h_m in captured:
        assert h_m == pytest.approx(0.275), f"{label} input: expected h_m=0.275, got {h_m}"
    assert r["rebar_volume_per_m2"] == pytest.approx(0.002273), (
        f"{label} input: expected the catalog's own static rebar_volume (0.002273, since the "
        f"code-check demand at this span/load is below it) to win via max(catalog, override), "
        f"got {r['rebar_volume_per_m2']}"
    )
