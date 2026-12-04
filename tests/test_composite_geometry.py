from __future__ import annotations

import pandas as pd
import pytest

from edca_code.scripts.core.composite_geometry import concrete_breakdown
from edca_code.scripts.core.takeoff import bom_per_m2_from_system_row


def test_composite_breakdown_is_volume_addition_not_density_or_area_scaling():
    result = concrete_breakdown(
        above_deck_m3_per_m2=0.080,
        deck_flutes_m3_per_m2=0.016,
    )
    assert result.total_m3_per_m2 == pytest.approx(0.096)


def test_takeoff_uses_explicit_composite_components_once():
    row = pd.Series({
        "floor_type": "composite_deck",
        "concrete_above_deck_volume": 0.080,
        "concrete_in_deck_flutes_volume": 0.016,
        "concrete_volume": 999.0,  # must not be added to explicit components
        "material_concrete_id": "concrete",
        "material_steel_id": "steel",
        "deck_profile_id": "verified-profile",
        "deck_gauge_mm": 1.0,
        "deck_sheet_mass_kg_per_m2": 12.0,
        "deck_depth": 0.06,
        "overall_depth": 0.12,
    })
    bom = bom_per_m2_from_system_row(row)
    assert bom["concrete:concrete"] == pytest.approx(0.096)
    assert bom["steel_kg:steel"] == pytest.approx(12.0)


def test_composite_breakdown_rejects_negative_volume():
    with pytest.raises(ValueError, match="non-negative"):
        concrete_breakdown(above_deck_m3_per_m2=0.080, deck_flutes_m3_per_m2=-0.016)
