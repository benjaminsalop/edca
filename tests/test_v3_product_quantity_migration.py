from __future__ import annotations

import pandas as pd
import pytest
import json

from edca_code.scripts.migrate_v3_product_quantity_data import migrate
from edca_code.scripts.run_edca import _component_pass_flags


def test_comflor_gauge_uses_product_identity_when_legacy_depth_is_overloaded(tmp_path):
    """A 3.5 legacy layout value is not silently reinterpreted as 3500 mm gauge."""
    path = tmp_path / "floor_systems.csv"
    pd.DataFrame([{
        "floor_type": "composite_deck", "floor_system_id": "ec_comflor60_case",
        "unit": "metric", "volume_unit": "m3", "deck_depth": 3.5,
        "material_steel_id": "eu_steel_0.9", "notes": "ComFlor60_G0.9",
        "steel_volume": 0.001276,
    }]).to_csv(path, index=False)

    migrate(path)
    result = pd.read_csv(path).iloc[0]

    assert result["deck_gauge_mm"] == pytest.approx(0.9)
    assert result["deck_profile_depth_m"] == pytest.approx(0.060)
    assert result["deck_flute_fill_m3_per_m2"] == pytest.approx(0.029)
    assert result["deck_sheet_mass_kg_per_m2"] == pytest.approx(0.001276 * 7850.0)


def test_comflor_steel_volume_is_not_metric_converted_for_imperial_rows(tmp_path):
    path = tmp_path / "floor_systems.csv"
    pd.DataFrame([{
        "floor_type": "composite_deck", "floor_system_id": "ec_comflor80_case",
        "unit": "imperial", "volume_unit": "ft3", "deck_depth": 0.001,
        "material_steel_id": "eu_steel_1.0", "steel_volume": 0.0015,
    }]).to_csv(path, index=False)

    migrate(path)
    result = pd.read_csv(path).iloc[0]

    assert result["deck_gauge_mm"] == pytest.approx(1.0)
    assert pd.isna(result["deck_sheet_mass_kg_per_m2"])


def test_coreslab_orlando_bare_weight_is_not_composite_topping_weight(tmp_path):
    path = tmp_path / "floor_systems.csv"
    pd.DataFrame([{
        "floor_type": "hollowcore", "floor_system_id": "coreslab_hc_6in_n4",
        "unit": "imperial", "source": "Coreslab Orlando web catalog D1",
    }]).to_csv(path, index=False)

    migrate(path)
    result = pd.read_csv(path).iloc[0]

    # Orlando D1 distinguishes 47 psf bare from 72 psf with a minimum 2-in topping.
    assert result["panel_mass_kg_per_m2"] == pytest.approx(47 * 4.882427636)
    assert "bare unit" in result["product_quantity_provenance"]
    assert "minimum 2-inch topping" in result["product_quantity_provenance"]


def test_source_identified_atex_waffle_variants_are_added_without_mutating_old_rows(tmp_path):
    path = tmp_path / "floor_systems.csv"
    pd.DataFrame([{"floor_type": "waffle_slab", "floor_system_id": "old_generated_waffle"}]).to_csv(path, index=False)

    migrate(path)
    result = pd.read_csv(path).set_index("floor_system_id")

    assert result.loc["atex_600_150", "top_slab_depth"] == pytest.approx(.050)
    assert result.loc["atex_600_150", "rib_spacing_x"] == pytest.approx(.600)
    assert result.loc["atex_600_180", "rib_width"] == pytest.approx(.103)
    assert pd.isna(result.loc["old_generated_waffle", "top_slab_depth"])


def test_hollowcore_load_span_table_uses_actual_live_load_not_static_max_span():
    row = pd.DataFrame([{
        "floor_type": "hollowcore", "system_variant": "fp_200", "unit": "metric",
        "max_span": None, "sdl": None, "ll": None,
        "hollowcore_load_span_table_json": json.dumps({"finishes_kN_m2": 1.5,
            "live_load_kN_m2": [2.0, 5.0], "clear_span_m": [9.7, 7.9]}),
    }])
    class Controls: resolved_code_family = "EC"; num_floors = 1; fire_resistance_period = 60
    demand = {"max_sdl": 1.5, "max_ll": 5.0, "max_total": 6.5}
    assert bool(_component_pass_flags(row, "floor", Controls(), [8.0], demand).iloc[0]["pass_span"]) is False
    assert bool(_component_pass_flags(row, "floor", Controls(), [7.8], demand).iloc[0]["pass_span"]) is True
