from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from edca_code.scripts.run_edca import _evaluate_component_carbon


ROOT = Path(__file__).resolve().parents[1]


def _materials() -> pd.DataFrame:
    return pd.read_csv(ROOT / "inputs/canonical/materials.csv").set_index("material_id")


def _evaluate(row: dict, *, moment_frame: bool = False) -> pd.Series:
    evaluated, _ = _evaluate_component_carbon(
        pd.DataFrame([row]),
        _materials(),
        span_x_m=6.0,
        span_y_m=6.0,
        storey_height_m=3.0,
        required_loads={"max_factored_total": 5.0},
        storey_count=3,
        moment_frame_columns=moment_frame,
    )
    return evaluated.iloc[0]


def test_aci_gravity_column_never_runs_ec2_rebar_check():
    row = _evaluate(
        {
            "component": "column",
            "system_variant": "aci-hand-check",
            "unit": "imperial",
            "volume_unit": "ft3",
            "column_width": 1.5,
            "column_depth": 1.5,
            "concrete_volume": 2.25,
            "rebar_volume": 0.054,
            "material_concrete_id": "concrete_5000psi",
            "material_rebar_id": "rebar_60ksi",
        }
    )
    assert row["rc_column_code_family"] == "ACI"
    assert row["rc_column_design_scope"] == "aci_tied_gravity_axial_only"
    assert bool(row["pass_rc_column_rebar"])
    assert math.isclose(row["rebar_volume_analytical"], 0.054)
    assert row["rebar_volume_engineering_allowance"] == 0.0
    assert row["rebar_volume_detailing_allowance"] == 0.0


def test_aci_moment_frame_column_is_rejected_as_outside_implemented_scope():
    row = _evaluate(
        {
            "component": "column",
            "system_variant": "aci-moment-frame-hand-check",
            "unit": "imperial",
            "volume_unit": "ft3",
            "column_width": 1.5,
            "column_depth": 1.5,
            "concrete_volume": 2.25,
            "rebar_volume": 0.054,
            "material_concrete_id": "concrete_5000psi",
            "material_rebar_id": "rebar_60ksi",
        },
        moment_frame=True,
    )
    assert not bool(row["pass_rc_column_rebar"])
    assert row["pass_overall"] is False or not bool(row["pass_overall"])
    assert "outside" in row["rc_column_error"]


def test_ec2_column_reports_code_engineering_and_detailing_stages_once():
    row = _evaluate(
        {
            "component": "column",
            "system_variant": "ec2-hand-check",
            "unit": "metric",
            "volume_unit": "m3",
            "column_width": 0.5,
            "column_depth": 0.5,
            "concrete_volume": 0.25,
            "rebar_volume": 0.0025,
            "material_concrete_id": "concrete_30mpa",
            "material_rebar_id": "rebar",
        }
    )
    assert row["rc_column_code_family"] == "EC2"
    assert row["rc_column_design_scope"] == "ec2_first_order_n_m_non_slender"
    assert bool(row["pass_rc_column_rebar"])
    staged = (
        row["rebar_volume_code_required"]
        + row["rebar_volume_engineering_allowance"]
        + row["rebar_volume_detailing_allowance"]
    )
    assert math.isclose(row["rebar_volume_analytical"], staged, rel_tol=1e-12)

