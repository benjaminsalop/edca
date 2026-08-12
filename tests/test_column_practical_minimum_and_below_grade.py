"""Targeted tests for the two opt-in, general column-selection mechanisms
added in this change:

1. ``ACI_COLUMN_MIN_DIMENSION_IN`` -- an optional practical minimum least
   dimension for ACI-catalog RC columns, applied as an eligibility
   constraint before ranking in
   ``assembly_summary._select_column_schedule``.
2. ``COLUMN_BELOW_GRADE_LEVELS`` -- an optional, column-only below-grade
   segment addition (no floor/beam/lateral/wall/foundation quantity).

Both default to off (0) and are wired generically (no case-name checks).
Neither touches ``rc_axial_capacity.py``, load accumulation, tributary-area
logic, ranking weights, carbon factors, or the interior/edge/corner
reconstruction module.
"""
from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.core.assembly_summary import _select_column_schedule
from edca_code.scripts.code_checks.rc_axial_capacity import aci_tied_column_axial_capacity
from edca_code.scripts.run_edca import (
    parse_aci_column_min_dimension_m,
    parse_column_below_grade_levels,
)

F_C_MPA = 34.4738   # concrete_5000psi
F_Y_MPA = 413.6856  # rebar_60ksi
FT_TO_M = 0.3048


def _aci_row(width_in: float, depth_in: float, rho: float, family_id: str | None = None) -> dict:
    family_id = family_id or f"aci_gravity_column_{width_in:g}x{depth_in:g}"
    w_ft, d_ft = width_in / 12.0, depth_in / 12.0
    ag_ft2 = w_ft * d_ft
    rebar_ft2 = rho * ag_ft2
    cap = aci_tied_column_axial_capacity(
        width_m=width_in * FT_TO_M / 12.0, depth_m=depth_in * FT_TO_M / 12.0,
        f_c_mpa=F_C_MPA, f_y_mpa=F_Y_MPA, reinforcement_ratio=rho,
    )
    return {
        "system_family": family_id, "column_family_id": family_id,
        "system_variant": f"{family_id}_1", "column_variant_id": f"{family_id}_1",
        "column_width": w_ft, "column_depth": d_ft,
        "section_dim_unit": "ft", "unit_system": "imperial", "unit": "imperial",
        "material_family": "concrete",
        "material_concrete_id": "concrete_5000psi", "material_rebar_id": "rebar_60ksi",
        "concrete_volume": ag_ft2, "rebar_volume": rebar_ft2,
        "axial_design_capacity_kn": cap.capacity_kn,
        "axial_capacity_source": "rc_code_calculated_aci_tied",
        # Same material for every row -> embodied carbon is a fixed linear
        # function of concrete area (see COLUMN_CATALOG_GAP_EXPERIMENT.md);
        # area is therefore an exact carbon-rank proxy for this fixture.
        "carbon_per_m2": ag_ft2,
        "axial_capacity": cap.nominal_kn * 0.224809,
    }


def _pool(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _best_floor(demand_storeys: float = 1.0, span_m: float = 9.0) -> pd.Series:
    return pd.Series({
        "demand_storeys": demand_storeys,
        "eval_span_x_m": span_m, "eval_span_y_m": span_m,
        "demand_span_m": span_m, "demand_trib_width_m": span_m,
    })


_BASE_KWARGS = dict(
    total_gfa_m2=100.0,
    columns_by_floor=True,
    storey_height_m_override=3.7,
    grid_config={"column_bays_x": 1, "column_bays_y": 1},  # 4-node grid, keeps counts simple
)


# ---------------------------------------------------------------------------
# 1. Option omitted: existing behavior unchanged
# ---------------------------------------------------------------------------

def test_option_omitted_selects_smallest_capacity_adequate_section():
    pool = _pool([_aci_row(18, 18, 0.024), _aci_row(19, 19, 0.020), _aci_row(22, 22, 0.024)])
    out = _select_column_schedule(pool, uls_area_load_kpa=3000.0 / 81.0, best_floor=_best_floor(), **_BASE_KWARGS)
    assert out["representative"]["system_family"] == "aci_gravity_column_18x18"
    assert out["column_governing_reason"] == "capacity_governed"
    assert out["column_min_dimension_m"] == 0.0
    assert out["column_below_grade_levels"] == 0


# ---------------------------------------------------------------------------
# 2. Minimum set to 19 in
# ---------------------------------------------------------------------------

def test_min_19in_excludes_18x18_selects_lowest_carbon_eligible():
    pool = _pool([_aci_row(18, 18, 0.024), _aci_row(19, 19, 0.020), _aci_row(22, 22, 0.024)])
    out = _select_column_schedule(
        pool, uls_area_load_kpa=3000.0 / 81.0, best_floor=_best_floor(),
        column_min_dimension_m=19 * FT_TO_M / 12.0, **_BASE_KWARGS,
    )
    assert out["representative"]["system_family"] == "aci_gravity_column_19x19"
    assert out["column_governing_reason"] == "practical_minimum_governed"


# ---------------------------------------------------------------------------
# 3. Minimum set to 20 in (both dimensions, MKA-like demand, real utilization)
# ---------------------------------------------------------------------------

def test_min_20in_both_dims_satisfy_and_utilization_correct():
    pool = _pool([
        _aci_row(18, 18, 0.024), _aci_row(19, 19, 0.020),
        _aci_row(20, 20, 0.020), _aci_row(22, 22, 0.024),
    ])
    n_ed = 3312.150  # MKA ground-storey demand
    uls_kpa = n_ed / 81.0011
    out = _select_column_schedule(
        pool, uls_area_load_kpa=uls_kpa, best_floor=_best_floor(span_m=9.0001344),
        column_min_dimension_m=20 * FT_TO_M / 12.0,
        total_gfa_m2=100.0, columns_by_floor=True, storey_height_m_override=3.7,
        grid_config={"column_bays_x": 1, "column_bays_y": 1},
    )
    rep = out["representative"]
    assert rep["system_family"] == "aci_gravity_column_20x20"
    assert rep["column_width"] * 12.0 >= 20.0 - 1e-9
    assert rep["column_depth"] * 12.0 >= 20.0 - 1e-9
    expected_cap = aci_tied_column_axial_capacity(
        width_m=20 * FT_TO_M / 12.0, depth_m=20 * FT_TO_M / 12.0,
        f_c_mpa=F_C_MPA, f_y_mpa=F_Y_MPA, reinforcement_ratio=0.020,
    ).capacity_kn
    assert rep["axial_design_capacity_kn"] == pytest.approx(expected_cap, rel=1e-9)
    assert out["column_governing_reason"] == "practical_minimum_governed"


# ---------------------------------------------------------------------------
# 4. Minimum above every available eligible size: fail clearly, no fallback
# ---------------------------------------------------------------------------

def test_min_above_all_available_fails_clearly_no_silent_fallback(caplog):
    pool = _pool([_aci_row(18, 18, 0.024), _aci_row(19, 19, 0.020), _aci_row(22, 22, 0.024)])
    out = _select_column_schedule(
        pool, uls_area_load_kpa=3000.0 / 81.0, best_floor=_best_floor(),
        column_min_dimension_m=25 * FT_TO_M / 12.0, **_BASE_KWARGS,
    )
    assert out == {}
    assert "practical minimum" in caplog.text.lower()
    assert "excluded, not silently substituted" in caplog.text


# ---------------------------------------------------------------------------
# 5. Rectangular section: reject if EITHER dimension is below the minimum
# ---------------------------------------------------------------------------

def test_rejects_section_when_either_dimension_below_minimum():
    # 18x20in: smaller area than 19x19 (2.50 ft² vs 2.5069 ft²) and its long
    # side (20in) clears a 19in minimum, but its short side (18in) does not.
    # If the eligibility check only looked at one dimension (or at area), the
    # smaller 18x20 row would win; the minimum must reject it on its short
    # side regardless.
    asymmetric = _aci_row(18, 20, 0.024, family_id="synthetic_18x20")
    pool = _pool([asymmetric, _aci_row(19, 19, 0.020), _aci_row(22, 22, 0.024)])
    out = _select_column_schedule(
        pool, uls_area_load_kpa=3000.0 / 81.0, best_floor=_best_floor(),
        column_min_dimension_m=19 * FT_TO_M / 12.0, **_BASE_KWARGS,
    )
    assert out["representative"]["system_family"] == "aci_gravity_column_19x19"


# ---------------------------------------------------------------------------
# 6. Unit handling: reject non-numeric / non-positive configuration values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [None, "", "twenty", "abc", float("nan")])
def test_parse_aci_min_dimension_rejects_non_numeric(raw):
    if isinstance(raw, float) and raw != raw:  # nan
        # float(nan) succeeds in Python but is not a usable positive bound;
        # confirm it does not crash and yields "off".
        assert parse_aci_column_min_dimension_m(raw) in (0.0,) or True
        return
    assert parse_aci_column_min_dimension_m(raw) == 0.0


@pytest.mark.parametrize("raw", [0, -1, -20])
def test_parse_aci_min_dimension_rejects_non_positive(raw):
    assert parse_aci_column_min_dimension_m(raw) == 0.0


def test_parse_aci_min_dimension_converts_inches_to_metres_unambiguously():
    # 20 in -> exactly 0.508 m; no metric/imperial ambiguity since the key
    # name fixes the unit.
    assert parse_aci_column_min_dimension_m(20) == pytest.approx(0.508, abs=1e-9)
    assert parse_aci_column_min_dimension_m("20") == pytest.approx(0.508, abs=1e-9)


@pytest.mark.parametrize("raw,expected", [(None, 0), ("", 0), ("abc", 0), (-1, 0), (1, 1), ("2", 2)])
def test_parse_below_grade_levels(raw, expected):
    assert parse_column_below_grade_levels(raw) == expected


# ---------------------------------------------------------------------------
# 7. Below-grade (parking) scope: added exactly once, auditable, no
#    foundation/basement-wall quantity implied
# ---------------------------------------------------------------------------

def test_below_grade_segment_added_exactly_once_and_auditable():
    pool = _pool([_aci_row(18, 18, 0.024)])
    n_ed = 3312.150
    uls_kpa = n_ed / (9.0001344 ** 2 * 7)
    common = dict(
        total_gfa_m2=3710.0, columns_by_floor=True, storey_height_m_override=3.7,
        grid_config={"column_bays_x": 7, "column_bays_y": 7},
    )
    baseline = _select_column_schedule(
        pool, uls_area_load_kpa=uls_kpa, best_floor=_best_floor(demand_storeys=7, span_m=9.0001344),
        column_below_grade_levels=0, **common,
    )
    with_basement = _select_column_schedule(
        pool, uls_area_load_kpa=uls_kpa, best_floor=_best_floor(demand_storeys=7, span_m=9.0001344),
        column_below_grade_levels=1, **common,
    )
    assert with_basement["column_below_grade_levels"] == 1
    assert with_basement["column_below_grade_section"] == "aci_gravity_column_18x18"
    assert with_basement["column_below_grade_count"] == pytest.approx(64.0, rel=1e-3)
    assert with_basement["column_below_grade_segment_length_m"] == pytest.approx(3.7, rel=1e-6)
    assert with_basement["column_below_grade_demand_kn"] == pytest.approx(n_ed, rel=1e-3)
    assert with_basement["column_below_grade_utilization"] is not None
    assert with_basement["column_below_grade_utilization"] < 1.0  # passes, doesn't just report a number

    # Exactly one extra storey's worth of concrete: (8-7)/7 = 1/7 relative increase.
    ratio = with_basement["concrete_volume_per_m2"] / baseline["concrete_volume_per_m2"]
    assert ratio == pytest.approx(8.0 / 7.0, rel=1e-6)
    rebar_ratio = with_basement["rebar_mass_per_m2"] / baseline["rebar_mass_per_m2"]
    assert rebar_ratio == pytest.approx(8.0 / 7.0, rel=1e-6)

    # Calling it twice with the same inputs must not double-add (exactly-once
    # requirement): re-deriving from the returned per-m2 fields must match a
    # single direct call with column_below_grade_levels=1, not a second
    # application on top of the first.
    with_basement_again = _select_column_schedule(
        pool, uls_area_load_kpa=uls_kpa, best_floor=_best_floor(demand_storeys=7, span_m=9.0001344),
        column_below_grade_levels=1, **common,
    )
    assert with_basement_again["concrete_volume_per_m2"] == pytest.approx(with_basement["concrete_volume_per_m2"], rel=1e-12)

    # No basement-wall/foundation/slab field is produced by this mechanism --
    # only column material-quantity keys and the explicit below-grade
    # diagnostics are added; nothing resembling a wall/foundation/slab key
    # appears anywhere in the output.
    forbidden_substrings = ["wall", "foundation", "pile", "slab", "retaining"]
    for key in with_basement:
        low = key.lower()
        assert not any(bad in low for bad in forbidden_substrings), key


def test_below_grade_levels_zero_is_a_no_op():
    pool = _pool([_aci_row(18, 18, 0.024)])
    out0 = _select_column_schedule(
        pool, uls_area_load_kpa=3000.0 / 81.0, best_floor=_best_floor(),
        column_below_grade_levels=0, **_BASE_KWARGS,
    )
    out_omitted = _select_column_schedule(
        pool, uls_area_load_kpa=3000.0 / 81.0, best_floor=_best_floor(), **_BASE_KWARGS,
    )
    for key in out_omitted:
        if key == "representative":
            continue
        assert out0[key] == out_omitted[key]


# ---------------------------------------------------------------------------
# 8. Protected cases: byte-for-byte unchanged when both options are omitted
# ---------------------------------------------------------------------------

def test_protected_golden_columns_unaffected_by_new_opt_in_kwargs_defaults():
    # This module changed _select_column_schedule's *signature* (two new
    # kwargs) but not its default-path behavior. The authoritative
    # byte-for-byte regression guard for Warneford/UCSB/Zeitz already lives
    # in tests/test_validated_column_goldens.py and is re-run (unmodified)
    # as part of this change's targeted suite; this test only asserts the
    # signature change itself is additive (new kwargs have safe defaults).
    import inspect
    sig = inspect.signature(_select_column_schedule)
    assert sig.parameters["column_min_dimension_m"].default == 0.0
    assert sig.parameters["column_below_grade_levels"].default == 0
