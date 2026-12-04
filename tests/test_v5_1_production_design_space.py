import pandas as pd
import pytest

from edca_code.scripts.core.independent_rc_pt_catalog import add_rc_beams, add_pt_slabs
from edca_code.scripts.core.rc_floor_integrity import rc_floor_reinforcement_status
from edca_code.scripts.core.takeoff import bom_per_m2_from_system_row


def test_full_rc_grid_is_retained_with_explicit_rejections():
    seed = pd.DataFrame([dict(system_family="aci_primary_beam_14x30", system_variant="seed",
                              beam_width=14/12, beam_depth=30/12, unit="imperial")])
    rows = add_rc_beams(seed, span_m=6.096, tributary_width_m=1.2192, sdl_kpa=1, ll_kpa=2).iloc[1:]
    assert len(rows) > 5
    assert rows.beam_width.min()*12 == pytest.approx(10)
    assert rows.intended_span_min_m.isna().all()
    admitted = rows[rows.pass_generated_admission.astype(bool)]
    assert len(admitted) > 0
    assert admitted.generated_deflection_pass.all()
    assert admitted.generated_reinforcement_fit.all()
    assert admitted.generated_family_supported.all()
    assert not rows.loc[rows.generated_geometry_family.eq("integral_band_beam"), "pass_generated_admission"].any()


def test_pt_grid_contains_six_only_by_span_bounds_and_absolute_units():
    seed = pd.DataFrame([dict(system_family="pt_flat_10in_aci", system_variant="seed", unit="imperial")])
    rows = add_pt_slabs(seed, span_m=6.096, sdl_kpa=1, ll_kpa=2).iloc[1:]
    # V5.2 repair R-B: floor is max(span/45 seed, absolute detailing minimum).
    from edca_code.scripts.early_design_assumptions.independent_rc_pt_space import (
        enumerate_pt_thickness_in,
    )
    assert rows.slab_depth.tolist() == list(enumerate_pt_thickness_in(span_m=6.096))
    assert min(rows.slab_depth) == 5.5
    assert 6 in rows.slab_depth.values
    assert (rows.concrete_volume*.3048 == rows.slab_depth*.0254).all()
    assert rows.pt_verification_scope.str.contains("no explicit transfer-stage").all()
    longer = add_pt_slabs(seed, span_m=10, sdl_kpa=1, ll_kpa=2).iloc[1:]
    assert 6 not in longer.slab_depth.values


def test_no_span_means_no_invented_generic_ladder():
    seed = pd.DataFrame([dict(system_family="pt_flat_10in_aci", system_variant="seed")])
    pd.testing.assert_frame_equal(add_pt_slabs(seed), seed)


def test_generated_pt_does_not_inherit_seed_reinforcement_and_converts_once():
    seed = pd.DataFrame([dict(system_family="pt_flat_10in_aci", system_variant="seed",
                             unit="imperial", rebar_volume_analytical=999)])
    once = add_pt_slabs(seed, span_m=6.096, sdl_kpa=1, ll_kpa=2)
    twice = add_pt_slabs(once, span_m=6.096, sdl_kpa=1, ll_kpa=2)
    assert len(once) == len(twice)
    row = once.iloc[1]
    assert pd.isna(row.rebar_volume_analytical)
    bom = bom_per_m2_from_system_row(row)
    assert sum(v for k,v in bom.items() if k.startswith("rebar_m3:")) == pytest.approx(row.rebar_volume*.3048)
    assert sum(v for k,v in bom.items() if k.startswith("pt_m3:")) == pytest.approx(row.pt_volume*.3048)


@pytest.mark.parametrize("bom", [{}, {"rebar:rebar": 0}, {"rebar:rebar": float("nan")}])
def test_waffle_missing_reinforcement_is_coverage_not_zero(bom):
    assert rc_floor_reinforcement_status({"floor_type": "waffle_slab"}, bom) == "waffle_reinforcement_design_unavailable"


def test_existing_waffle_reinforcement_is_preserved():
    assert rc_floor_reinforcement_status({"floor_type": "waffle_slab"}, {"rebar:rebar": .003}) == "supported_or_not_applicable"
