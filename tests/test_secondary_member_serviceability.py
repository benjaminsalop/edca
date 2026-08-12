import math
from scripts.core.secondary_member_serviceability import evaluate_member, load_ledger, udl_deflection_mm

_UB457 = {"ub_designation": "457x152x52", "mass_kg_m": 52.3, "iy_m4": 21400e-8,
          "wpl_y_m3": 1100e-6, "depth_m": .4498, "web_thickness_m": .0076}

def test_simply_supported_udl_hand_formula_and_limit_outputs():
    expected = 5 * 10_000 * 6.6**4 / (384 * 210e9 * 21400e-8) * 1000
    assert math.isclose(udl_deflection_mm(w_kn_m=10, span_m=6.6, iy_m4=21400e-8), expected)
    r = evaluate_member(section=_UB457, span_m=6.6, tributary_m=2.2, permanent_kpa=8, imposed_kpa=3)
    assert r["deflection_total_mm"] > r["deflection_q_mm"] > 0
    assert r["moment_rd_knm"] > r["moment_ed_knm"]

def test_construction_load_is_explicit_not_hidden_default():
    no_stage = evaluate_member(section=_UB457, span_m=6.6, tributary_m=2.2, permanent_kpa=8, imposed_kpa=3)
    stage = evaluate_member(section=_UB457, span_m=6.6, tributary_m=2.2, permanent_kpa=8, imposed_kpa=3, construction_permanent_kpa=3.0)
    assert no_stage["construction_status"] == "not_applicable_or_load_not_separated"
    assert stage["construction_status"] == "steel_only_simply_supported"
    assert stage["construction_deflection_mm"] > 0

def test_load_ledger_keeps_edca_permanent_and_variable_components_separate():
    x = load_ledger(floor_self_weight_kpa=2, sdl_kpa=1, partition_kpa=1, live_kpa=4,
                    tributary_m=2, beam_self_weight_kn_m=.5)
    assert x["permanent_line_kn_m"] == 8.5
    assert x["imposed_line_kn_m"] == 8
    assert x["uls_line_kn_m"] == 1.35 * 8.5 + 1.5 * 8
