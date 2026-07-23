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
        "steel_volume": 0.001,
        "material_steel_id": "steel",
    })
    bom = bom_per_m2_from_system_row(row)
    assert bom["concrete:concrete"] == pytest.approx(0.096)
    assert bom["steel_m3:steel"] == pytest.approx(0.001)


def test_composite_breakdown_rejects_negative_volume():
    with pytest.raises(ValueError, match="non-negative"):
        concrete_breakdown(above_deck_m3_per_m2=0.080, deck_flutes_m3_per_m2=-0.016)
