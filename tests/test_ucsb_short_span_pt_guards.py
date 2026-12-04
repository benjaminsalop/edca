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


def test_obsolete_short_span_hooks_do_not_generate_without_project_geometry():
    # Fixed historical ladders are removed. Full systematic production tests
    # live in test_v5_1_production_design_space.py and use synthetic spans.
    empty = pd.DataFrame()
    assert _add_short_span_rc_band_beam_options(empty).empty
    assert _add_short_span_pt_beam_slab_options(empty).empty


def test_uniform_depth_scaled_pt_clone_is_withdrawn():
    floors = pd.DataFrame([{"system_family": "pt_flat_10in_aci", "slab_depth": 10.0}])
    pd.testing.assert_frame_equal(_add_pt_slab_primary_beam_options(floors, {}), floors)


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
