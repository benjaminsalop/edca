"""RC primary-beam fix, pre-registered 2026-10-20.

See outputs/rc_beam_fix_20261020/PREREGISTRATION.md.
  C1  generated EC2 RC primary-beam section grid in the beam catalogue
  C2  slab-overlap deduction on RC beam concrete under cast-in-place slabs
  C3  FLOOR_PLATE length/width used by the beam layout
"""
import math
import unittest
from pathlib import Path

import pandas as pd

from edca_code.scripts.core.assembly_summary import (
    _apply_slab_overlap,
    _beam_layout_factors,
)
from edca_code.scripts.run_edca import _plate_dims_grid_config

REPO = Path(__file__).resolve().parents[1]


def _floor_row(span_m: float, storeys: float = 1.0, **extra) -> pd.Series:
    row = {
        "eval_span_x_m": span_m,
        "eval_span_y_m": span_m,
        "demand_span_m": span_m,
        "demand_trib_width_m": span_m,
        "demand_storeys": storeys,
        "material_family": "concrete",
        "max_span": span_m,
        "unit": "metric",
        "unit_system": "metric",
    }
    row.update(extra)
    return pd.Series(row)


class TestPlateDimsLayout(unittest.TestCase):
    """C3: strip plans are laid out from the declared aspect ratio."""

    def test_hart_001_strip_is_4_by_1_not_2_by_2(self):
        # Hart Table S2 geometry 001: 26.468 x 7.523 m plate, 7.523 m span.
        area = 26.468 * 7.523
        row = _floor_row(7.523)
        square = _beam_layout_factors(row, area, needs_primary=True, needs_secondary=False)
        self.assertEqual((square["beam_bays_x"], square["beam_bays_y"]), (2, 2))

        grid = _plate_dims_grid_config({"mode": "dims", "length": 26.468, "width": 7.523})
        strip = _beam_layout_factors(row, area, needs_primary=True, needs_secondary=False,
                                     grid_config=grid)
        self.assertEqual((strip["beam_bays_x"], strip["beam_bays_y"]), (4, 1))
        self.assertAlmostEqual(strip["primary_beam_layout_factor"], 2.0)

    def test_length_unit_does_not_matter(self):
        # Same plan declared in feet must give the same layout (aspect only).
        area = 26.468 * 7.523
        row = _floor_row(7.523)
        m = _beam_layout_factors(row, area, needs_primary=True, needs_secondary=False,
                                 grid_config=_plate_dims_grid_config(
                                     {"mode": "dims", "length": 26.468, "width": 7.523}))
        ft = _beam_layout_factors(row, area, needs_primary=True, needs_secondary=False,
                                  grid_config=_plate_dims_grid_config(
                                      {"mode": "dims", "length": 26.468 / 0.3048,
                                       "width": 7.523 / 0.3048}))
        self.assertEqual((m["beam_bays_x"], m["beam_bays_y"]), (ft["beam_bays_x"], ft["beam_bays_y"]))

    def test_explicit_structural_grid_still_wins(self):
        row = _floor_row(7.5)
        grid = {"beam_bays_x": 3, "beam_bays_y": 3, "plate_length_m": 60.0, "plate_width_m": 7.5}
        out = _beam_layout_factors(row, 506.25, needs_primary=True, needs_secondary=False,
                                   grid_config=grid)
        self.assertEqual((out["beam_bays_x"], out["beam_bays_y"]), (3, 3))

    def test_area_mode_and_missing_dims_give_no_config(self):
        self.assertEqual(_plate_dims_grid_config({"mode": "area", "area_per_floor": 500}), {})
        self.assertEqual(_plate_dims_grid_config({"mode": "dims", "length": None, "width": 7}), {})
        self.assertEqual(_plate_dims_grid_config(None), {})


class TestSlabOverlap(unittest.TestCase):
    """C2: beam concrete beneath a cast-in-place slab is not double counted."""

    def _beams(self):
        return pd.DataFrame({
            "material_family": ["concrete", "steel"],
            "beam_depth": [650.0, 400.0],
            "section_dim_unit": ["mm", "mm"],
            "unit": ["metric", "metric"],
            "concrete_volume_per_m2": [0.0260, 0.0],
            "carbon_concrete_per_m2": [5.0, 0.0],
            "carbon_per_m2": [10.0, 7.0],
            "rebar_volume_per_m2": [0.0008, 0.0],
        })

    def test_cast_in_place_slab_removes_overlap_only_from_rc_concrete(self):
        floor = pd.Series({"construction_method": "cast_in_place", "material_family": "concrete",
                           "concrete_volume_per_m2": 0.160})
        out = _apply_slab_overlap(self._beams(), floor)
        keep = (0.650 - 0.160) / 0.650
        self.assertAlmostEqual(out.loc[0, "concrete_volume_per_m2"], 0.0260 * keep)
        self.assertAlmostEqual(out.loc[0, "carbon_concrete_per_m2"], 5.0 * keep)
        self.assertAlmostEqual(out.loc[0, "carbon_per_m2"], 10.0 - 5.0 * (1 - keep))
        self.assertAlmostEqual(out.loc[0, "rebar_volume_per_m2"], 0.0008)  # rebar untouched
        self.assertAlmostEqual(out.loc[1, "carbon_per_m2"], 7.0)           # steel untouched

    def test_precast_or_timber_floor_is_not_deducted(self):
        for floor in (
            pd.Series({"construction_method": "precast", "material_family": "concrete",
                       "concrete_volume_per_m2": 0.150}),
            pd.Series({"construction_method": "cast_in_place", "material_family": "timber",
                       "concrete_volume_per_m2": 0.0}),
            None,
        ):
            out = _apply_slab_overlap(self._beams(), floor)
            self.assertAlmostEqual(out.loc[0, "concrete_volume_per_m2"], 0.0260)

    def test_beam_shallower_than_slab_keeps_no_concrete(self):
        floor = pd.Series({"construction_method": "cast_in_place", "material_family": "concrete",
                           "concrete_volume_per_m2": 0.300})
        beams = self._beams().iloc[[0]].assign(beam_depth=250.0)
        out = _apply_slab_overlap(beams, floor)
        self.assertAlmostEqual(out.iloc[0]["concrete_volume_per_m2"], 0.0)


class TestGeneratedPrimaryBeamCatalogue(unittest.TestCase):
    """C1: the generated grid exists in source and canonical, with catalogue conventions."""

    def test_source_rows(self):
        src = pd.read_csv(REPO / "inputs/source/presets/systems/beam_systems.csv", low_memory=False)
        gen = src[src["beam_system_id"].astype(str).str.startswith("ec_primary_beam_gen_")]
        self.assertEqual(len(gen), 82)
        self.assertEqual(gen["beam_system_id"].nunique(), 82)
        self.assertTrue(gen["can_be_primary"].astype(str).str.lower().eq("true").all())
        area = gen["beam_width"] * gen["beam_depth"] / 1e6
        self.assertTrue(((gen["concrete_volume"] - area).abs() < 1e-6).all())
        self.assertTrue(((gen["rebar_volume"] - 0.0318 * area).abs() < 1e-6).all())
        aspect = gen["beam_depth"] / gen["beam_width"]
        self.assertTrue(aspect.between(0.5, 3.0).all())
        # Existing EC families are unchanged in count.
        self.assertEqual((src["beam_system_id"] == "ec_primary_beam_300x650").sum(), 135)

    def test_canonical_tables_regenerated(self):
        v = pd.read_parquet(REPO / "inputs/canonical/beam_variants.parquet")
        f = pd.read_parquet(REPO / "inputs/canonical/beam_families.parquet")
        self.assertEqual(v["beam_family_id"].astype(str).str.startswith("ec_primary_beam_gen_").sum(), 82)
        fam = f[f["beam_family_id"].astype(str).str.startswith("ec_primary_beam_gen_")]
        self.assertEqual(len(fam), 82)
        self.assertTrue(fam["material_family"].eq("concrete").all())


if __name__ == "__main__":
    unittest.main()
