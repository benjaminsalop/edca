import math

import pytest

from edca_code.scripts.early_design_assumptions.independent_rc_pt_space import (
    PT_ABSOLUTE_MIN_IN,
    enumerate_rc_geometry, enumerate_pt_thickness_in,
    pt_minimum_thickness_in,
    reinforcement_fit_width_in, pt_seed_thickness_in,
)


def test_search_width_is_distinct_from_two_bar_feasibility():
    assert reinforcement_fit_width_in() == 6.75
    candidates = enumerate_rc_geometry(span_m=6.096, tributary_width_m=6.096)
    assert min(c.width_in for c in candidates) == 10
    assert not any(c.width_in == 8 for c in candidates)
    assert {c.family for c in candidates} == {"rectangular", "integral_band_beam"}


def test_entire_grid_not_five_hand_selected_sections():
    # Synthetic 240in span: h_max=40in; grid above 24 starts 27,30,...,39.
    actual = enumerate_rc_geometry(span_m=6.096, tributary_width_m=1.2192)
    depths = [12, 14, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39]
    expected = {
        (b, h) for h in depths for b in range(10, min(48, 2 * h) + 1, 2)
    }
    assert {(c.width_in, c.depth_in) for c in actual} == expected
    assert len(actual) == len(expected)
    assert all((c.width_in <= c.depth_in) == (c.family == "rectangular") for c in actual)
    assert actual == enumerate_rc_geometry(span_m=6.096, tributary_width_m=1.2192)


def test_pt_independent_grid_can_naturally_include_six_inches():
    """6 in is reachable from span bounds and absolute units, never from a
    hand-picked ladder.  V5.2 (repair R-B) raised the floor from span/48 to the
    span/45 guidance seed, because EDCA performs no deflection or transfer-stress
    check and must not admit a thickness below the seed that guidance is
    conditional on.  The intent of this test is unchanged."""
    grid = enumerate_pt_thickness_in(span_m=6.096)
    assert pt_seed_thickness_in(span_m=6.096) == 5.5
    assert min(grid) == 5.5
    assert 6.0 in grid
    assert all(round(b - a, 9) == 0.5 for a, b in zip(grid, grid[1:]))


def test_pt_bounds_round_inward_not_to_preexisting_sizes():
    """V5.2 (repair R-B): the lower bound is max(span/45 seed, absolute
    detailing minimum) and the upper bound is an enumeration cap, not a design
    limit.  No bound is a pre-existing catalogue size."""
    span = 6.0
    values = enumerate_pt_thickness_in(span_m=span)
    assert min(values) == pt_minimum_thickness_in(span_m=span)
    assert min(values) >= pt_seed_thickness_in(span_m=span)
    assert min(values) >= PT_ABSOLUTE_MIN_IN
    assert all(round(b - a, 9) == 0.5 for a, b in zip(values, values[1:]))


@pytest.mark.parametrize("span", [0, -1, math.nan, math.inf])
def test_invalid_geometry_is_not_an_empty_valid_design(span):
    with pytest.raises(ValueError):
        enumerate_rc_geometry(span_m=span, tributary_width_m=6)
    with pytest.raises(ValueError):
        enumerate_pt_thickness_in(span_m=span)


def test_narrow_tributary_can_have_no_candidate_without_widening_domain():
    assert enumerate_rc_geometry(span_m=6, tributary_width_m=.20) == ()


def test_fit_depends_on_required_bar_count():
    assert reinforcement_fit_width_in(4) > reinforcement_fit_width_in(2)
    with pytest.raises(ValueError):
        reinforcement_fit_width_in(1)
