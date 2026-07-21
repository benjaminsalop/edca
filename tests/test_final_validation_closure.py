from scripts.final_validation_closure import unique_semantic_match


def test_blank_modeled_row_is_not_silently_zero():
    row, reason = unique_semantic_match([], "floor_concrete_mass_per_m2")
    assert row is None
    assert reason == "missing modeled value"


def test_comparison_join_rejects_ambiguous_semantic_key():
    rows = [
        {"edca_field": "floor_concrete_mass_per_m2", "component": "floor", "floor_variant": "a"},
        {"edca_field": "floor_concrete_mass_per_m2", "component": "floor", "floor_variant": "b"},
    ]
    row, reason = unique_semantic_match(rows, "floor_concrete_mass_per_m2")
    assert row is None
    assert reason.startswith("ambiguous semantic key")


def test_comparison_join_uses_field_and_system_identity_not_row_number():
    rows = [{"edca_field": "floor_concrete_mass_per_m2", "component": "floor", "floor_variant": "stable-id", "mass_t": "12"}]
    row, reason = unique_semantic_match(rows, "floor_concrete_mass_per_m2")
    assert reason == ""
    assert row["floor_variant"] == "stable-id"
