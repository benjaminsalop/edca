"""Focused regression checks for UCSB's explicit loading and short-span PT path."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from edca_code.scripts.core.loads import build_load_context
from edca_code.scripts.core.assembly_summary import _filter_beams_sw
from edca_code.scripts.run_edca import _add_short_span_rc_band_beam_options, _add_pt_slab_primary_beam_options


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


def test_short_span_band_is_net_of_8in_slab_and_is_code_check_candidate():
    seed = pd.DataFrame([{
        "system_variant": "aci_primary_beam_14x30_1", "system_family": "aci_primary_beam_14x30",
        "beam_width": 14 / 12, "beam_depth": 2.5, "concrete_volume": 14 / 12 * 2.5,
        "material_family": "concrete", "max_span": 22.0,
    }])
    derived = _add_short_span_rc_band_beam_options(seed)
    row = derived.iloc[-1]
    assert row.system_variant == "aci_short_span_band_14x18_8in_slab"
    assert row.concrete_volume == pytest.approx((14 / 12) * (10 / 12))
    assert row.intended_span_min_m == pytest.approx(8 * 0.3048)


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


def test_short_grid_rejects_transfer_family_when_short_span_option_exists():
    # 13.42 ft = 4.09 m. Both sections are otherwise feasible; the intended-
    # span guard must stop a 22-26ft transfer family from winning by carbon.
    beams = pd.DataFrame([
        {"system_family": "aci_transfer_beam_30x72", "system_variant": "transfer", "max_span": 26 * 0.3048,
         "intended_span_min_m": 22 * 0.3048, "eval_span_x_m": 13.42 * 0.3048,
         "eval_span_y_m": 13.42 * 0.3048, "material_family": "concrete",
         "moment_capacity": float("nan"), "shear_capacity": float("nan"), "carbon_per_m2": 1.0},
        {"system_family": "aci_short_span_band_14x18", "system_variant": "short", "max_span": 18 * 0.3048,
         "intended_span_min_m": 8 * 0.3048, "eval_span_x_m": 13.42 * 0.3048,
         "eval_span_y_m": 13.42 * 0.3048, "material_family": "concrete",
         "moment_capacity": float("nan"), "shear_capacity": float("nan"), "carbon_per_m2": 2.0},
    ])
    selected = _filter_beams_sw(beams, 10.0, rc_span_depth_checks=False)
    assert selected.system_variant.tolist() == ["short"]
