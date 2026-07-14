from __future__ import annotations

import pandas as pd

from edca_code.scripts.core.assembly_summary import _filter_beams_sw


def _timber_beams() -> pd.DataFrame:
    base = {
        "material_family": "timber",
        "material_timber_id": "hasslacher_gl30h",
        "unit_system": "metric",
        "section_dim_unit": "m",
        "beam_depth": 0.8,
        "moment_capacity": 10_000.0,
        "shear_capacity": 10_000.0,
        "timber_volume": 0.0,
        "eval_span_x_m": 6.6,
        "eval_span_y_m": 1.65,
    }
    return pd.DataFrame(
        [
            {**base, "system_variant": "hasslacher_gl30h_80x800_beam_1", "system_family": "hasslacher_gl30h_80x800_beam", "beam_width": 0.08},
            {**base, "system_variant": "hasslacher_gl30h_160x800_beam_1", "system_family": "hasslacher_gl30h_160x800_beam", "beam_width": 0.16},
            {**base, "system_variant": "hasslacher_gl30h_200x800_beam_1", "system_family": "hasslacher_gl30h_200x800_beam", "beam_width": 0.20},
        ]
    )


def test_hasslacher_gl30h_fire_prefilter_removes_rei60_undersized_width() -> None:
    filtered = _filter_beams_sw(
        _timber_beams(),
        5.0,
        timber_fire_resistance_minutes=60.0,
        timber_moment_capacity_factor=1.0,
    )

    assert "hasslacher_gl30h_80x800_beam_1" not in set(filtered["system_variant"])
    assert set(filtered["system_variant"]) == {
        "hasslacher_gl30h_160x800_beam_1",
        "hasslacher_gl30h_200x800_beam_1",
    }
    assert filtered["fire_filter_applied"].all()
    assert filtered["fire_filter_pass"].all()
    assert filtered["fire_filter_min_width_mm"].iloc[0] == 142.0
    assert filtered["fire_filter_d_char_mm"].iloc[0] == 49.0


def test_timber_fire_prefilter_can_be_disabled_with_zero_minutes() -> None:
    filtered = _filter_beams_sw(
        _timber_beams(),
        5.0,
        timber_fire_resistance_minutes=0.0,
        timber_moment_capacity_factor=1.0,
    )

    assert "hasslacher_gl30h_80x800_beam_1" in set(filtered["system_variant"])
    assert not filtered["fire_filter_applied"].any()


def test_timber_fire_prefilter_applies_to_other_timber_beam_systems() -> None:
    beams = _timber_beams()
    beams["material_timber_id"] = "stora_enso_lvl"
    beams["system_variant"] = beams["system_variant"].str.replace("hasslacher_gl30h", "stora_enso_lvl_g_s")
    beams["system_family"] = beams["system_family"].str.replace("hasslacher_gl30h", "stora_enso_lvl_g_s")

    filtered = _filter_beams_sw(
        beams,
        5.0,
        timber_fire_resistance_minutes=60.0,
        timber_moment_capacity_factor=1.0,
    )

    assert "stora_enso_lvl_g_s_80x800_beam_1" not in set(filtered["system_variant"])
    assert filtered["fire_filter_applied"].all()
    assert filtered["fire_filter_min_width_mm"].iloc[0] == 142.0


def test_timber_fire_prefilter_applies_to_adjacent_hasslacher_glulam_grade() -> None:
    beams = _timber_beams().iloc[[0]].copy()
    beams["material_timber_id"] = "hasslacher_glulam"
    beams["system_variant"] = "hasslacher_gl32h_80x800_beam_1"
    beams["system_family"] = "hasslacher_gl32h_80x800_beam"

    filtered = _filter_beams_sw(
        beams,
        5.0,
        timber_fire_resistance_minutes=60.0,
        timber_moment_capacity_factor=1.0,
    )

    assert filtered.empty
