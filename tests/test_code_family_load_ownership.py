from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from edca_code.scripts.core.design_loads import (
    AreaDesignLoads,
    area_design_loads_from_floor_row,
)
from edca_code.scripts.core.loads import build_load_context


def test_ec_floor_self_weight_is_owned_once_by_permanent_action():
    loads = AreaDesignLoads(
        code_family="EC",
        dead_characteristic_kpa=2.0,
        live_characteristic_kpa=3.0,
        structural_floor_self_weight_kpa=4.0,
    )
    assert math.isclose(loads.uls_dead_kpa, 1.35 * (2.0 + 4.0))
    assert math.isclose(loads.uls_live_kpa, 1.50 * 3.0)
    assert math.isclose(loads.uls_total_kpa, 12.6)
    assert math.isclose(loads.sls_total_kpa, 9.0)


def test_asce_floor_self_weight_uses_1p2_not_ec_1p35():
    loads = AreaDesignLoads(
        code_family="ASCE",
        dead_characteristic_kpa=2.0,
        live_characteristic_kpa=3.0,
        structural_floor_self_weight_kpa=4.0,
    )
    assert math.isclose(loads.uls_dead_kpa, 1.20 * (2.0 + 4.0))
    assert math.isclose(loads.uls_live_kpa, 1.60 * 3.0)
    assert math.isclose(loads.uls_total_kpa, 12.0)
    assert math.isclose(loads.sls_total_kpa, 9.0)


def test_imperial_row_no_longer_drops_floor_self_weight():
    row = pd.Series(
        {
            "unit": "imperial",
            "selected_code": "ASCE",
            "demand_sdl_kpa": 2.0,
            "demand_ll_kpa": 3.0,
            "demand_factored_load_kpa": 7.2,
        }
    )
    loads = area_design_loads_from_floor_row(row, structural_floor_self_weight_kpa=4.0)
    assert loads.code_family == "ASCE"
    assert math.isclose(loads.uls_total_kpa, 12.0)


def test_precombined_fallback_adds_self_weight_exactly_once():
    row = pd.Series(
        {
            "unit": "metric",
            "demand_factored_load_kpa": 7.2,
            "demand_total_unfactored_kpa": 5.0,
        }
    )
    loads = area_design_loads_from_floor_row(row, structural_floor_self_weight_kpa=4.0)
    assert math.isclose(loads.uls_total_kpa, 7.2 + 1.35 * 4.0)
    assert math.isclose(loads.sls_total_kpa, 9.0)


def test_production_ec_context_keeps_characteristic_and_uls_actions_separate():
    root = Path(__file__).resolve().parents[1]
    cf = SimpleNamespace(
        program={0: "Office_EC"},
        program_default="Office_EC",
        num_floors=1,
        factored_loads=True,
        unit="metric",
        code_standard="Eurocode",
    )
    loads, _, rows = build_load_context(
        cf, root / "inputs/source/presets/loads/occupancies.csv"
    )
    assert loads["max_sdl"] == 2.0
    assert loads["max_ll"] == 2.5
    assert loads["max_factored_sdl"] == 2.7
    assert loads["max_factored_ll"] == 3.75
    assert rows.iloc[0]["characteristic_total"] == 4.5
