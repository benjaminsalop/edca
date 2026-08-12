from scripts.core.secondary_member_classification import classify_ub


def test_rolled_ub_classification_uses_conservative_clear_plate_widths():
    r = classify_ub({'width_m':.1524,'depth_m':.4498,'web_thickness_m':.0076,'flange_thickness_m':.0127})
    assert r['section_class'] == '1'
    assert r['resistance_basis'] == 'plastic'
    assert r['epsilon'] < 1
