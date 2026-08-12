import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edca_code.scripts.code_checks.rc_axial_capacity import aci_tied_column_axial_capacity, ec2_braced_column_axial_capacity
from edca_code.scripts.run_edca import _component_pass_flags
from edca_code.scripts.core.domain_models import ComponentType, SystemVariant
from edca_code.scripts.core.variant_selector import _ok_column_capacity, _ok_column_capacity_or_storeys
import pandas as pd


def test_mka_aci_tied_column_capacity_and_utilization():
    result = aci_tied_column_axial_capacity(
        width_m=18 * 0.0254, depth_m=18 * 0.0254,
        f_c_mpa=5000 * 0.00689476, f_y_mpa=60 * 6.89476,
        reinforcement_ratio=0.024,
    )
    assert result.capacity_kn == pytest.approx(4187.852, rel=1e-5)
    assert 3312.1500406653863 / result.capacity_kn == pytest.approx(0.790895, rel=1e-5)
    assert result.capacity_kn != pytest.approx(16026.565)


def test_aci_capacity_uses_net_concrete_area_and_factors_once():
    base = aci_tied_column_axial_capacity(width_m=0.4572, depth_m=0.4572, f_c_mpa=34.4738, f_y_mpa=413.6856, reinforcement_ratio=0.024)
    assert base.concrete_kn == pytest.approx(5978.199, rel=1e-5)
    assert base.capacity_kn == pytest.approx(base.nominal_kn * 0.65 * 0.80)
    assert aci_tied_column_axial_capacity(width_m=.4572, depth_m=.4572, f_c_mpa=34.4738, f_y_mpa=413.6856, reinforcement_ratio=.024).capacity_kn > aci_tied_column_axial_capacity(width_m=.4572, depth_m=.4572, f_c_mpa=34.4738, f_y_mpa=413.6856, reinforcement_ratio=.012).capacity_kn
    assert aci_tied_column_axial_capacity(width_m=.50, depth_m=.50, f_c_mpa=34.4738, f_y_mpa=413.6856, reinforcement_ratio=.024).capacity_kn > base.capacity_kn
    assert aci_tied_column_axial_capacity(width_m=.4572, depth_m=.4572, f_c_mpa=40, f_y_mpa=413.6856, reinforcement_ratio=.024).capacity_kn > base.capacity_kn


def test_metric_ec2_capacity_is_unit_consistent():
    result = ec2_braced_column_axial_capacity(width_m=.35, depth_m=.35, f_ck_mpa=40, f_yk_mpa=500, reinforcement_ratio=.003745/.1225)
    assert result.capacity_kn > 1366
    assert result.source == "rc_code_calculated_ec2_braced"


def test_catalog_capacity_cannot_govern_rc_column_selection():
    rows = pd.DataFrame([{
        "material_family": "concrete", "material_concrete_id": "concrete_5000psi",
        "material_rebar_id": "rebar_60ksi", "unit_system": "imperial",
        "section_dim_unit": "ft", "column_width": 1.5, "column_depth": 1.5,
        "rebar_volume": .054, "concrete_volume": 2.25,
        # Deliberately absurd metadata; it must not affect the pass decision.
        "axial_capacity": 99_999_999.0, "force_unit": "lbf",
    }])
    materials = pd.DataFrame({"concrete_f_ck": [5000.0, None], "steel_fy": [None, 60.0]}, index=["concrete_5000psi", "rebar_60ksi"])
    control = type("Control", (), {"num_floors": 7})()
    filtered = _component_pass_flags(
        rows, "column", control, [9.0], {"max_factored_total": 5.84136},
        bay_area_m2=81.002419, materials_df=materials,
    )
    assert filtered.loc[0, "axial_capacity_source"] == "rc_code_calculated_aci_tied"
    assert filtered.loc[0, "axial_design_capacity_kn"] == pytest.approx(4187.852, rel=1e-5)
    assert filtered.loc[0, "axial_utilization"] == pytest.approx(
        filtered.loc[0, "demand_N_kN"] / filtered.loc[0, "axial_design_capacity_kn"]
    )


def test_protected_18in_columns_remain_capacity_adequate_after_correction():
    result = aci_tied_column_axial_capacity(
        width_m=.4572, depth_m=.4572, f_c_mpa=34.4738, f_y_mpa=413.6856,
        reinforcement_ratio=.024,
    )
    # UCSB and Zeitz protected selections retain the same 18x18 section.
    assert 169.83412563022813 / result.capacity_kn < 1
    assert 2542.80323603497 / result.capacity_kn < 1


def test_incomplete_rc_candidate_fails_closed_without_catalog_fallback():
    rows = pd.DataFrame([{
        "material_family": "concrete", "material_concrete_id": "concrete_5000psi",
        "material_rebar_id": "rebar_60ksi", "unit_system": "imperial",
        "column_width": None, "column_depth": 1.5, "rebar_volume": .054,
        "axial_capacity": 99_999_999.0, "force_unit": "lbf",
    }])
    materials = pd.DataFrame({"concrete_f_ck": [5000.0, None], "steel_fy": [None, 60.0]}, index=["concrete_5000psi", "rebar_60ksi"])
    control = type("Control", (), {"num_floors": 7})()
    result = _component_pass_flags(rows, "column", control, [9.0], {"max_factored_total": 5.84136}, bay_area_m2=81.002419, materials_df=materials)
    assert result.loc[0, "axial_capacity_source"] == "rc_code_calculation_failed"
    assert pd.isna(result.loc[0, "axial_design_capacity_kn"])
    assert not result.loc[0, "pass_axial"]
    assert "geometry" in result.loc[0, "axial_capacity_error"]


def test_non_rc_catalog_capacity_behavior_is_preserved():
    rows = pd.DataFrame([{
        "material_family": "steel", "unit_system": "imperial",
        "axial_capacity": 1_000_000.0, "force_unit": "lbf",
    }])
    control = type("Control", (), {"num_floors": 1})()
    result = _component_pass_flags(rows, "column", control, [6.0], {"max_factored_total": 5.0}, bay_area_m2=36.0)
    assert result.loc[0, "axial_capacity_source"] == "catalog_metadata"
    assert result.loc[0, "axial_design_capacity_kn"] == pytest.approx(4448.2216)
    assert result.loc[0, "pass_axial"]


def test_legacy_variant_expander_does_not_use_rc_catalog_capacity():
    rc = SystemVariant(
        component=ComponentType.COLUMN, variant_id="rc", family_id="rc_family",
        properties={
            "material_family": "concrete", "material_concrete_id": "concrete_5000psi",
            "material_rebar_id": "rebar_60ksi", "axial_capacity": 1.0,
            "maximum_story_count": 10,
        },
    )
    # A 1 kN catalog value cannot reject an otherwise viable RC variant.
    assert _ok_column_capacity(rc, 3_000.0)
    assert _ok_column_capacity_or_storeys(rc, 3_000.0, 7)
