import pandas as pd

from edca_code.scripts.core.validation_line_items import build_validation_line_items


def test_generic_validation_items_use_component_specific_mass_fields():
    assemblies = pd.DataFrame([
        {
            "rank_carbon": 1,
            "assembly_family": "CLT and glulam",
            "beam_timber_mass_per_m2": 5.0,
            "total_timber_mass_per_m2": 100.0,
            "beam_timber_material_id": "glulam",
            "total_timber_material_id": "mixed_timber",
        }
    ])

    items = build_validation_line_items(assemblies, total_gfa_m2=1000.0)
    beam = items[items["line_item_id"].eq("beam:timber")].iloc[0]
    total = items[items["line_item_id"].eq("total:timber")].iloc[0]

    assert beam["mass_t"] == 5.0
    assert beam["material_id"] == "glulam"
    assert total["mass_t"] == 100.0


def test_profiled_validation_items_report_tolerance_and_underestimate_band():
    assemblies = pd.DataFrame([
        {
            "rank_carbon": 1,
            "assembly_family": "Composite frame",
            "floor_rebar_mass_per_m2": 18.0,
            "floor_rebar_material_id": "rebar_500",
        }
    ])
    profile = {
        "line_items": [
            {
                "line_item_id": "floor_rebar",
                "component": "floor",
                "material_category": "rebar",
                "edca_field": "floor_rebar_mass_per_m2",
                "reference_mass_t": 20.0,
            }
        ]
    }

    items = build_validation_line_items(assemblies, total_gfa_m2=1000.0, profile=profile)
    row = items.iloc[0]

    assert row["mass_t"] == 18.0
    assert row["pct_error"] == -10.0
    assert row["within_plus_minus_10_pct"]
    assert row["preferred_underestimate_band"]
