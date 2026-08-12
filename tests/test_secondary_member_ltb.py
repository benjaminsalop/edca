from scripts.core.secondary_member_ltb import ltb_check


SECTION = {"wpl_y_m3": 0.0011, "wel_y_m3": .0010, "iz_m4": 1.2e-5, "it_m4": 2.4e-7, "iw_m6": 1.3e-7,
           "width_m": .1524, "depth_m": .4498, "web_thickness_m": .0076, "flange_thickness_m": .0127}


def test_ec3_ltb_resistance_increases_with_restraint_length():
    full = ltb_check(SECTION, unbraced_length_m=6.6)
    short = ltb_check(SECTION, unbraced_length_m=1.5)
    assert full["mcr_knm"] > 0
    assert 0 < full["chi_lt"] < short["chi_lt"] <= 1
    assert full["ltb_resistance_knm"] < short["ltb_resistance_knm"]


def test_continuous_restraint_is_explicit_upper_bound_not_a_hidden_proxy():
    r = ltb_check(SECTION, unbraced_length_m=None)
    assert r["ltb_status"] == "continuous_restraint_upper_bound"
    assert r["chi_lt"] == 1
