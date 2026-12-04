"""Regression tests for the 2026-12-04 code-review repairs.

Each test pins one repaired defect with an independent hand calculation or
a behavioural property, so the defect cannot silently return.
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ── 1. EC2 Eq. 7.16a/b ───────────────────────────────────────────────────────
def _hand_716(rho, fck, K, rho_p=0.0):
    s = math.sqrt(fck)
    r0 = 1e-3 * s
    if rho <= r0:
        return K * (11 + 1.5 * s * r0 / rho + 3.2 * s * (r0 / rho - 1) ** 1.5)
    return K * (11 + 1.5 * s * r0 / (rho - rho_p) + s / 12 * math.sqrt(rho_p / r0))


@pytest.mark.parametrize("rho", [0.0025, 0.004, 0.0054, 0.006, 0.008, 0.012, 0.02])
def test_span_depth_limit_matches_eq_716(rho):
    from edca_code.scripts.code_checks.rc_beam import ec2_span_depth_limit
    assert ec2_span_depth_limit(rho, 30.0, 1.3) == pytest.approx(_hand_716(rho, 30.0, 1.3), rel=1e-9)


def test_span_depth_limit_is_continuous_at_rho0():
    """The old 7.16b branch divided by (rho - rho0) and diverged just above rho0."""
    from edca_code.scripts.code_checks.rc_beam import ec2_span_depth_limit
    r0 = 1e-3 * math.sqrt(30.0)
    below = ec2_span_depth_limit(r0 * (1 - 1e-6), 30.0, 1.3)
    above = ec2_span_depth_limit(r0 * (1 + 1e-6), 30.0, 1.3)
    assert above == pytest.approx(below, rel=1e-3)
    assert above < 40.0


def test_two_way_slab_uses_corrected_limit_and_midspan_steel():
    from edca_code.scripts.code_checks.ec2_two_way_slab import check_ec2_two_way_slab
    r = check_ec2_two_way_slab(h_m=0.25, lx_m=7.5, ly_m=7.5, g_k=1.5, q_k=5.0)
    d = 250 - 25 - 6
    rho_pos = r["As_pos_x_mm2_m"] / (1000 * d)
    assert r["L_over_d_limit_x"] == pytest.approx(min(_hand_716(rho_pos, 30.0, 1.3), 50.0), rel=1e-9)
    assert r["g_total_kpa"] == pytest.approx(1.5 + 25.0 * 0.25)


# ── 2. rc_beam load handling ─────────────────────────────────────────────────
def test_rc_beam_n_only_does_not_use_example_loads():
    """n_ULS-only callers previously got M_span from g=30.2, q=11.5 kN/m."""
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    for n in (15.0, 40.0, 90.0):
        r = check_rc_beam(h_m=0.6, b_m=0.3, L_m=7.5, n_ULS=n, log_messages=False)
        assert r["M_span_kNm"] == pytest.approx(0.10 * n * 7.5 ** 2)
        assert r["M_support_kNm"] == pytest.approx(0.106 * n * 7.5 ** 2)


def test_rc_beam_span_and_support_use_same_combination():
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    g, q, L = 20.0, 8.0, 7.5
    r = check_rc_beam(h_m=0.6, b_m=0.3, L_m=L, g_k=g, q_k=q, log_messages=False)
    assert r["n_ULS_kNm"] == pytest.approx(1.35 * g + 1.5 * q)          # Eq. 6.10 governs
    assert r["M_span_kNm"] == pytest.approx((1.35 * g * 0.09 + 1.5 * q * 0.10) * L ** 2)


def test_rc_beam_shear_stress_on_b_times_z():
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    r = check_rc_beam(h_m=0.6, b_m=0.3, L_m=7.5, g_k=20, q_k=8, log_messages=False)
    assert r["v_Ed_MPa"] == pytest.approx(r["V_Ed_kN"] * 1e3 / (300 * 0.9 * r["d_m"] * 1e3))


def test_rc_beam_deflection_uses_midspan_steel():
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    r = check_rc_beam(h_m=0.6, b_m=0.3, L_m=7.5, g_k=20, q_k=8, log_messages=False)
    rho_span = max(r["As_span_mm2"], r["As_min_mm2"]) / (300 * r["d_m"] * 1e3)
    assert r["L_over_d_limit"] == pytest.approx(_hand_716(rho_span, 30.0, 1.3), rel=1e-9)


# ── 3. slab self-weight in the one-way strip rescue ─────────────────────────
def test_slab_strip_check_includes_self_weight(monkeypatch):
    import edca_code.scripts.code_checks.rc_beam as rc_beam_mod
    from edca_code.scripts.run_edca import _rc_slab_code_check_rows
    seen = []
    real = rc_beam_mod.check_rc_beam

    def spy(**kw):
        seen.append(kw["g_k"])
        return real(**kw)

    monkeypatch.setattr(rc_beam_mod, "check_rc_beam", spy)
    d = pd.DataFrame([{"material_family": "concrete", "slab_depth": 0.25,
                       "beam_requirements": "primary", "pt_volume": 0.0}])
    _rc_slab_code_check_rows(d, span_m=7.5, sdl_kpa=1.5, ll_kpa=5.0)
    assert seen and seen[0] == pytest.approx(1.5 + 25.0 * 0.25)


# ── 4. continuous-slab family ────────────────────────────────────────────────
@pytest.mark.parametrize("module", ["continuousslab", "flatslab", "ribbedslab", "simplysupportedslab"])
def test_slab_lever_arm_capped_at_095d(module):
    import importlib
    from edca_code.scripts.code_checks.code_loader import Material
    mod = importlib.import_module(f"edca_code.scripts.code_checks.{module}")
    mat = Material(material_id="c30", f_ck_MPa=30.0, f_yk_MPa=500.0)
    f = mod.flexural_design(ultimate_load_kN_m2=2.0, span_m=3.0, effective_depth_m=0.2, material=mat)
    assert f["z_mm"] <= 0.95 * 200.0 + 1e-9
    m_int = f["internal_moment_kNm_per_m"] * 1e6
    assert f["required_int_reinforcement"] >= m_int / (0.95 * 200.0 * 500 / 1.15) - 1e-6


@pytest.mark.parametrize("module", ["continuousslab", "flatslab", "ribbedslab", "simplysupportedslab"])
def test_slab_pass_logic_checks_interior_shear(module):
    src = inspect.getsource(__import__(f"edca_code.scripts.code_checks.{module}", fromlist=["x"]))
    assert "max(shear.get('V_ed_ext_kN') or 0.0, shear.get('V_ed_int_kN') or 0.0)" in src
    assert "K_factor_int=" in src


def test_simply_supported_slab_shear_is_half_nl():
    from edca_code.scripts.code_checks.code_loader import Material
    from edca_code.scripts.code_checks.simplysupportedslab import flexural_design
    mat = Material(material_id="c30", f_ck_MPa=30.0, f_yk_MPa=500.0)
    f = flexural_design(ultimate_load_kN_m2=10.0, span_m=5.0, effective_depth_m=0.2, material=mat)
    assert f["external_shear_kN_per_m"] == pytest.approx(25.0)
    assert f["support_shear_kN_per_m"] == pytest.approx(25.0)


# ── 5. carbon scope and transport distance ───────────────────────────────────
def _mat_df(**over):
    row = dict(material_id="m", density=2400.0, unit="metric", ec_a1a3_mass=0.1,
               ec_a1a3_volumetric=240.0, ec_a4_ton_km=0.1, transport_distance=300.0,
               ec_a5_mass=0.01)
    row.update(over)
    return pd.DataFrame([row]).set_index("material_id", drop=False)


def test_transport_distance_column_is_read():
    from edca_code.scripts.core.carbon import compute_assembly_carbon_from_bom
    r = compute_assembly_carbon_from_bom({"concrete_m3:m": 1.0}, _mat_df(), include_a4_a5=True)
    assert r["totals"]["total_a4"] == pytest.approx(0.1 * 2.4 * 300.0)


def test_headline_component_carbon_is_a1a3():
    from edca_code.scripts import run_edca
    src = inspect.getsource(run_edca._evaluate_component_carbon)
    assert "compute_assembly_carbon_from_bom(bom, materials_df, include_a4_a5=False)" in src
    assert 'out["carbon_scope"] = "A1-A3"' in src


def test_material_mass_and_volumetric_factors_agree():
    """ec_a1a3_mass x density must reproduce ec_a1a3_volumetric (pc_coreslab_orlando
    previously used lb instead of kg and gave 163 instead of 360 kgCO2e/m3)."""
    for rel in ("inputs/source/presets/materials/materials.csv", "inputs/canonical/materials.csv"):
        df = pd.read_csv(ROOT / rel)
        bad = []
        for _, r in df.iterrows():
            if pd.isna(r["ec_a1a3_mass"]) or pd.isna(r["ec_a1a3_volumetric"]) or pd.isna(r["density"]):
                continue
            dens = r["density"] * (16.01846 if str(r["unit"]).strip().lower() == "imperial" else 1.0)
            if abs(r["ec_a1a3_mass"] * dens - r["ec_a1a3_volumetric"]) > 0.02 * abs(r["ec_a1a3_volumetric"]):
                bad.append(r["material_id"])
        assert not bad, f"{rel}: {bad}"


# ── 6. column re-check at self-weight-inclusive demand ──────────────────────
def _ec2_col_row(**over):
    row = {"rc_column_code_family": "EC2", "rc_column_b_m": 0.4, "rc_column_h_m": 0.4,
           "rc_column_f_ck_MPa": 30.0, "rc_column_f_yk_MPa": 500.0,
           "rc_column_clear_height_m": 3.5, "rebar_volume_analytical": 0.0,
           "rc_column_rebar_ec_a1a3_per_m3": 6044.5, "carbon_per_m2": 10.0,
           "carbon_rebar_per_m2": 2.0}
    row.update(over)
    return pd.Series(row)


def test_column_recheck_rejects_overloaded_and_adds_rebar():
    from edca_code.scripts.core.rc_column_quantities import recheck_ec2_column
    assert recheck_ec2_column(_ec2_col_row(), N_Ed_kN=20000.0, M_02_kNm=0.0, bay_area_m2=50.0) is None
    adj = recheck_ec2_column(_ec2_col_row(), N_Ed_kN=2500.0, M_02_kNm=0.0, bay_area_m2=50.0)
    assert adj is not None and adj["extra_rebar_m3_per_m"] > 0
    assert adj["extra_carbon_per_m2"] == pytest.approx(adj["extra_rebar_m3_per_m"] * 3.5 / 50.0 * 6044.5)


def test_non_ec2_column_rows_unchanged():
    from edca_code.scripts.core.rc_column_quantities import recheck_ec2_column
    adj = recheck_ec2_column(pd.Series({"rc_column_code_family": "ACI"}), N_Ed_kN=1e9,
                             M_02_kNm=0.0, bay_area_m2=50.0)
    assert adj == {"extra_rebar_m3_per_m": 0.0, "extra_carbon_per_m2": 0.0, "checked": 0.0}


def test_assembly_column_pick_skips_rows_failing_recheck():
    from edca_code.scripts.core.assembly_summary import _pick_ec2_verified_column
    small = _ec2_col_row(rc_column_b_m=0.25, rc_column_h_m=0.25, carbon_per_m2=5.0, system_family="small")
    large = _ec2_col_row(rc_column_b_m=0.5, rc_column_h_m=0.5, carbon_per_m2=8.0, system_family="large")
    pick = _pick_ec2_verified_column(pd.DataFrame([small, large]), demand_kn=3000.0,
                                     moment_demand_knm=0.0, bay_area_m2=50.0)
    assert pick is not None and pick["system_family"] == "large"
    assert pick["rc_column_assembly_recheck"] == "passed"


# ── 7. RC beam rebar re-derived with floor self-weight ──────────────────────
def test_rc_beam_assembly_rebar_includes_floor_self_weight():
    from edca_code.scripts.core.assembly_summary import _rc_beam_selfweight_rebar_adjust
    beam = pd.DataFrame([{
        "rc_beam_b_m": 0.3, "rc_beam_h_m": 0.6, "rc_beam_f_ck_MPa": 30.0, "rc_beam_f_yk_MPa": 500.0,
        "rc_beam_sdl_kpa": 1.5, "rc_beam_ll_kpa": 2.5, "rc_beam_rebar_m3_per_m_used": 0.0005,
        "rc_beam_rebar_ec_a1a3_per_m3": 6044.5, "rebar_volume": 0.0005, "eval_span_y_m": 7.5,
        "carbon_per_m2": 20.0, "carbon_rebar_per_m2": 3.0, "unit": "metric",
    }])
    floor = pd.Series({"swt": 6.25, "concrete_volume_per_m2": 0.25})
    out = _rc_beam_selfweight_rebar_adjust(beam, span_m=7.5, trib_m=7.5, floor_row=floor)
    assert out.loc[0, "rc_beam_assembly_rebar_status"] == "rederived"
    extra = out.loc[0, "rc_beam_assembly_extra_rebar_m3_per_m"]
    assert extra > 0
    assert out.loc[0, "carbon_per_m2"] == pytest.approx(20.0 + extra / 7.5 * 6044.5)


# ── 8. beam design engine load split ────────────────────────────────────────
def test_beam_demand_carries_characteristic_split():
    from edca_code.scripts.core.analysis_models import BeamDemand
    bd = BeamDemand(role="primary", dead_line_load_kn_per_m=10.0, live_line_load_kn_per_m=5.0)
    assert (bd.dead_line_load_kn_per_m, bd.live_line_load_kn_per_m) == (10.0, 5.0)


def test_beam_engine_no_longer_sets_q_zero_or_hardcodes_restraint():
    from edca_code.scripts.core import beam_design_engine as bde
    src = inspect.getsource(bde.design_beam)
    assert "q_k = 0.0" not in src
    assert "fully_restrained=True" not in src
