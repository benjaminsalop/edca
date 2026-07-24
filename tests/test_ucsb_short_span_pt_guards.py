"""Focused regression checks for UCSB's explicit loading and short-span PT path."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from edca_code.scripts.core.loads import build_load_context
from edca_code.scripts.core.assembly_summary import _filter_beams_sw
from edca_code.scripts.run_edca import (
    _add_short_span_rc_band_beam_options,
    _add_pt_slab_primary_beam_options,
    _add_short_span_pt_beam_slab_options,
)


ROOT = Path(__file__).resolve().parent.parent


def test_ucsb_control_is_explicit_100_psf_assembly_load_not_residential_fallback():
    text = (ROOT / "setup/control_files/control_file_ucsb.yaml").read_text()
    assert "occupancy: Assembly_ASCE" in text
    assert "PROGRAM_DEFAULT: Assembly_ASCE" in text


def test_unknown_validation_occupancy_raises_instead_of_silent_residential_fallback(tmp_path):
    occupancies = tmp_path / "occupancies.csv"
    occupancies.write_text("use,unit,sdl,ll\nResidential_ASCE,imperial,20,40\nAssembly_ASCE,imperial,20,100\n")
    (tmp_path / "load_values.yaml").write_text("{}")
    (tmp_path / "load_combinations.yaml").write_text("ASCE7: {LRFD: {}}")
    cf = SimpleNamespace(program={0: "missing_use"}, program_default="missing_use", num_floors=1,
                         factored_loads=False, unit="imperial", code_standard="ASCE")
    with pytest.raises(KeyError, match="Occupancy 'missing_use' not found"):
        build_load_context(cf, occupancies)


def test_short_span_rc_beam_family_is_aci_checked_and_smaller_than_the_22_26ft_families():
    seed = pd.DataFrame([{
        "system_variant": "aci_primary_beam_14x30_1", "system_family": "aci_primary_beam_14x30",
        "beam_width": 14 / 12, "beam_depth": 2.5, "concrete_volume": 14 / 12 * 2.5,
        "material_family": "concrete", "max_span": 22.0, "unit": "imperial",
        "moment_capacity": 164817.79300681752, "shear_capacity": 108576.46670043672,
    }])
    derived = _add_short_span_rc_band_beam_options(seed)
    new_rows = derived[derived["system_variant"].str.startswith("aci_short_span_beam_")]
    assert len(new_rows) == 5
    assert set(new_rows["max_span"]) == {14.0, 15.0, 16.0, 18.0}
    assert (new_rows["framing_topology"] == "one_way_primary_band").all()
    # Every variant must actually be a smaller section than the 22-26ft
    # primary-beam families it supplements -- oversizing was the original
    # defect (14x30/16x34 selected for a 13.42ft grid).
    assert (new_rows["concrete_volume"] < seed.iloc[0]["concrete_volume"]).all()
    # Moment/shear capacity must be independently computed per section, not
    # inherited unchanged from the 14x30 seed row onto a much smaller
    # section (a prior version of this function did exactly that).
    assert new_rows["moment_capacity"].nunique() == 5
    assert new_rows["shear_capacity"].nunique() == 5
    assert not (new_rows["moment_capacity"] == seed.iloc[0]["moment_capacity"]).any()
    assert not (new_rows["shear_capacity"] == seed.iloc[0]["shear_capacity"]).any()
    assert (new_rows["moment_capacity"] > 0).all()
    # Capacity must scale monotonically with rated span/section size.
    ordered = new_rows.sort_values("max_span")["moment_capacity"].tolist()
    assert ordered == sorted(ordered)
    row_10x18 = new_rows[new_rows["system_variant"] == "aci_short_span_beam_10x18_1"].iloc[0]
    assert row_10x18.intended_span_min_m == pytest.approx(10 * 0.3048)
    assert row_10x18.intended_span_max_m == pytest.approx(14 * 0.3048)
    # 8x16 is a genuinely lighter, independently-verified option covering the
    # same 10-14ft eligibility window as 10x18 (added so the assembly
    # builder's mass/carbon ranking can select it over the larger section
    # for a project whose real geometry needs both to be candidates). An
    # even smaller 8x14 was tried first but rejected: it cuts concrete
    # further but pushes the required steel ratio up enough to swing
    # reinforcement out of its own acceptance band -- 8x16 is the smallest
    # size that keeps both concrete and reinforcement in band together.
    row_8x16 = new_rows[new_rows["system_variant"] == "aci_short_span_beam_8x16_1"].iloc[0]
    assert row_8x16.intended_span_min_m == pytest.approx(10 * 0.3048)
    assert row_8x16.intended_span_max_m == pytest.approx(14 * 0.3048)
    assert row_8x16.concrete_volume < row_10x18.concrete_volume


def test_shallow_derived_pt_slab_declares_one_way_band_topology():
    floors = pd.DataFrame([{
        "floor_variant_id": "pt_10", "floor_family_id": "pt_flat_10in_aci",
        "system_variant": "pt_10", "system_family": "pt_flat_10in_aci",
        "floor_type": "pt_slab", "beam_requirements": "none", "slab_depth": 10.0,
        "overall_depth": 10.0, "unit": "imperial", "depth_unit": "ft",
        "concrete_volume": 1.0, "rebar_volume": 0.01, "pt_volume": 0.01,
        "swt": 1.0, "max_span": 20.0,
    }])
    out = _add_pt_slab_primary_beam_options(floors, {
        "family_id": "floor_family_id", "variant_id": "floor_variant_id",
    })
    derived = out.iloc[-1]
    assert derived.slab_depth == pytest.approx(8.0)
    assert derived.framing_topology == "one_way_primary_band"


def test_short_span_pt_beam_slab_family_is_check_pt_slab_derived_and_scales_with_thickness():
    seed = pd.DataFrame([{
        "system_variant": "pt_flat_10in_aci_1_primary_beams",
        "system_family": "pt_flat_10in_aci_primary_beams",
        "beam_requirements": "primary", "slab_depth": 8.0, "overall_depth": 8.0,
        "unit": "imperial", "max_span": 20.8,
        "concrete_volume": 0.6666667, "rebar_volume": 0.0004145, "pt_volume": 0.00087504,
        "swt": 101.85,
    }])
    derived = _add_short_span_pt_beam_slab_options(seed)
    new_rows = derived[derived["system_variant"].str.startswith("aci_short_span_pt_beam_")]
    assert len(new_rows) == 4
    assert set(new_rows["slab_depth"]) == {6.0, 7.0, 8.0, 9.0}
    assert (new_rows["framing_topology"] == "one_way_primary_band").all()
    ordered = new_rows.sort_values("slab_depth")
    # Concrete (direct thickness) and PT tendon quantity must strictly
    # increase with thickness -- not inherited flat from the seed row
    # unchanged.
    assert ordered["concrete_volume"].is_monotonic_increasing
    assert ordered["pt_volume"].is_monotonic_increasing
    # Mild reinforcement is NOT expected to be strictly monotonic with
    # thickness: 7/8/9in are all governed by the ACI minimum bonded-steel
    # ratio (which does scale linearly with thickness), but 6in's flexural
    # demand at its own rated span genuinely exceeds that minimum -- a real,
    # code-derived result of less depth carrying the same span, not a bug.
    # It must still be independently derived per row (not inherited flat).
    assert ordered["rebar_volume"].nunique() == 4
    assert (ordered["rebar_volume"] > 0).all()
    assert ordered["pt_volume"].nunique() == 4
    row_7in = new_rows[new_rows["slab_depth"] == 7.0].iloc[0]
    assert row_7in.intended_span_min_m == pytest.approx(10 * 0.3048)
    assert row_7in.intended_span_max_m == pytest.approx(14 * 0.3048)
    # 6in is a genuinely lighter, independently-verified option covering the
    # same 10-14ft window as 7in (added so the assembly builder's
    # mass/carbon ranking can select it over the thicker slab for a project
    # whose real geometry needs both to be candidates).
    row_6in = new_rows[new_rows["slab_depth"] == 6.0].iloc[0]
    assert row_6in.intended_span_min_m == pytest.approx(10 * 0.3048)
    assert row_6in.intended_span_max_m == pytest.approx(14 * 0.3048)
    assert row_6in.concrete_volume < row_7in.concrete_volume


def test_short_span_pt_beam_mild_reinforcement_covers_both_directions_and_unbalanced_flexure():
    """Regression guard for the complete UCSB reinforcement hand-calc: total
    mild reinforcement = spanning-direction top (support) + bottom (span)
    flexural mats, governed by the unbalanced-moment flexural demand or the
    ACI 318-19 24.4.3.2 code minimum (whichever is larger at each zone) --
    PLUS the perpendicular (beam/band) direction's shrinkage-and-temperature
    minimum only (no flexural demand there; the band beam carries that
    direction's load). This pins the exact relationship to check_pt_slab and
    check_pt_slab_unbalanced_flexure's own outputs so a future regression
    back to a partial (shrinkage-and-temperature-only, or single-direction)
    model is caught."""
    from edca_code.scripts.code_checks.pt_slab import check_pt_slab, check_pt_slab_unbalanced_flexure
    seed = pd.DataFrame([{
        "system_variant": "pt_flat_10in_aci_1_primary_beams",
        "system_family": "pt_flat_10in_aci_primary_beams",
        "beam_requirements": "primary", "slab_depth": 8.0, "overall_depth": 8.0,
        "unit": "imperial", "max_span": 20.8,
        "concrete_volume": 0.6666667, "rebar_volume": 0.0004145, "pt_volume": 0.00087504,
        "swt": 101.85,
    }])
    derived = _add_short_span_pt_beam_slab_options(seed)
    row_7in = derived[derived["system_variant"] == "aci_short_span_pt_beam_7in_1"].iloc[0]

    FT_TO_M = 0.3048
    h_m = 7.0 / 12.0 * FT_TO_M
    L_m = 14.0 * FT_TO_M
    w_self = h_m * 23.6
    sdl = 20.0 * 0.0478803
    ll = 100.0 * 0.0478803
    r = check_pt_slab(h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=sdl,
                       code_family="ACI", log_messages=False)
    flex = check_pt_slab_unbalanced_flexure(h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=sdl,
                                            q_k_kpa=ll, log_messages=False)
    As_min = r["As_bonded_min_mm2"]
    As_span = max(flex["As_flexure_span_mm2"], As_min)
    As_support = max(flex["As_flexure_support_mm2"], As_min)
    expected_total_mm2 = As_span + As_support + As_min
    expected_rebar_volume = (expected_total_mm2 * 1e-6) / FT_TO_M
    assert row_7in.rebar_volume == pytest.approx(expected_rebar_volume, rel=1e-6)
    # Sanity: the complete model must exceed the old shrinkage-and-
    # temperature-only, two-direction figure (the previous, incomplete fix).
    shrinkage_temp_only_two_directions = (2.0 * As_min * 1e-6) / FT_TO_M
    assert row_7in.rebar_volume > shrinkage_temp_only_two_directions


def test_short_span_pt_beam_slab_declares_a_load_rating_that_matches_its_own_design_load():
    """Regression guard for a real defect found while proving this fix end to
    end: `_load_component_catalog`'s pass_total_load gate compares each
    floor row's OWN declared sdl/ll rating against project demand -- an
    entirely separate bookkeeping check from check_pt_slab. The seed row's
    inherited 20/40psf (ASCE Residential) rating is far below the 20/100psf
    Assembly-occupancy load this family is actually designed under above,
    which silently eliminated every derived short-span PT variant (and, in a
    live CLI run, the entire 'CIP PT Flat Slab Floor, RC Primary Beams, RC
    Columns' structural class) the moment UCSB's occupancy was corrected
    from Residential to Assembly_ASCE -- passing in isolation is not enough;
    the declared rating must also match."""
    seed = pd.DataFrame([{
        "system_variant": "pt_flat_10in_aci_1_primary_beams",
        "system_family": "pt_flat_10in_aci_primary_beams",
        "beam_requirements": "primary", "slab_depth": 8.0, "overall_depth": 8.0,
        "unit": "imperial", "max_span": 20.8, "sdl": 20.0, "ll": 40.0,
        "concrete_volume": 0.6666667, "rebar_volume": 0.0004145, "pt_volume": 0.00087504,
        "swt": 101.85,
    }])
    derived = _add_short_span_pt_beam_slab_options(seed)
    new_rows = derived[derived["system_variant"].str.startswith("aci_short_span_pt_beam_")]
    assert (new_rows["sdl"] == 20.0).all()
    assert (new_rows["ll"] == 100.0).all()


def test_short_grid_rejects_transfer_family_when_short_span_option_exists():
    # 13.42 ft = 4.09 m. Both sections are otherwise feasible; the intended-
    # span guard must stop a 22-26ft transfer family from winning by carbon.
    beams = pd.DataFrame([
        {"system_family": "aci_transfer_beam_30x72", "system_variant": "transfer", "max_span": 26 * 0.3048,
         "intended_span_min_m": 22 * 0.3048, "eval_span_x_m": 13.42 * 0.3048,
         "eval_span_y_m": 13.42 * 0.3048, "material_family": "concrete",
         "moment_capacity": float("nan"), "shear_capacity": float("nan"), "carbon_per_m2": 1.0},
        {"system_family": "aci_short_span_beam_12x24", "system_variant": "short", "max_span": 18 * 0.3048,
         "intended_span_min_m": 8 * 0.3048, "eval_span_x_m": 13.42 * 0.3048,
         "eval_span_y_m": 13.42 * 0.3048, "material_family": "concrete",
         "moment_capacity": float("nan"), "shear_capacity": float("nan"), "carbon_per_m2": 2.0},
    ])
    selected = _filter_beams_sw(beams, 10.0, rc_span_depth_checks=False)
    assert selected.system_variant.tolist() == ["short"]
