"""Tests for bay-count geometry layout (F6).

The catalogue span is treated as the maximum allowable span (a capacity limit).
Bay count is computed with math.ceil so that the actual bay spacing
  plate / n  ≤  span
always holds.  round()+guard is algebraically equivalent to ceil for all
positive inputs (proved below), so ceil is used directly for clarity.

Proof sketch: for L/s = k + f (k integer, 0 ≤ f < 1):
  - 0 < f < 0.5:  round → k, guard fires → k+1 = ceil(k+f)  ✓
  - f = 0.5:      banker's round → k or k+1; guard fires iff k;  result = k+1 = ceil  ✓
  - 0.5 < f < 1:  round → k+1, no guard;  k+1 = ceil(k+f)  ✓
  - f = 0 (exact): round → k, L/k = s, guard (strict >) doesn't fire;  k = ceil  ✓
"""
import math
import unittest

import pandas as pd

from edca_code.scripts.core.assembly_summary import (
    _beam_layout_factors,
    _filter_beams_sw,
    _floor_grid_from_row,
    _secondary_beam_structural_span_from_floor,
)


def _floor_row(
    span_m: float,
    floor_area: float,
    mat_fam: str = "concrete",
    max_span: float = 0.0,
    storeys: float = 1.0,
) -> pd.Series:
    """Build a minimal floor row for layout tests."""
    return pd.Series({
        "eval_span_x_m": span_m,
        "eval_span_y_m": span_m,
        "demand_span_m": span_m,
        "demand_trib_width_m": span_m,
        "demand_storeys": storeys,
        "material_family": mat_fam,
        "max_span": max_span if max_span > 0 else span_m,
        "secondary_beam_spacing_m": None,
        "secondary_beam_spacing_used_m": None,
        "unit": "metric",
        "unit_system": "metric",
    })


def _actual_spacing(floor_area: float, span: float, n: int) -> float:
    """Actual bay spacing after grid fit."""
    plate = math.sqrt(floor_area * span / span)  # square plate for equal spans
    return plate / n


class TestBayCountCeil(unittest.TestCase):
    """ceil semantics: actual bay spacing must never exceed declared span (capacity limit)."""

    def _grid(self, span: float, floor_area: float):
        row = _floor_row(span, floor_area)
        return _floor_grid_from_row(row, total_gfa_m2=floor_area)

    def test_exact_ratio(self):
        # plate = 36m, span = 9m → ratio = 4.0, ceil = 4
        g = self._grid(9.0, 36.0 ** 2)
        self.assertEqual(g["beam_bays_x"], 4)

    def test_below_half_integer_ceil(self):
        # plate = 39.9m, span = 9m → ratio = 4.433, ceil = 5
        plate = 39.9
        g = self._grid(9.0, plate ** 2)
        n = g["beam_bays_x"]
        actual = plate / n
        self.assertEqual(n, 5)
        self.assertLessEqual(actual, 9.0 + 1e-9,
                             f"Actual spacing {actual:.3f}m exceeds declared span 9m")

    def test_above_half_integer_ceil(self):
        # plate = 41m, span = 9m → ratio = 4.556, ceil = 5
        plate = 41.0
        g = self._grid(9.0, plate ** 2)
        n = g["beam_bays_x"]
        actual = plate / n
        self.assertEqual(n, 5)
        self.assertLessEqual(actual, 9.0 + 1e-9)

    def test_just_below_half_integer(self):
        # ratio = 4.4999 → ceil = 5
        plate = 4.4999 * 9.0
        g = self._grid(9.0, plate ** 2)
        n = g["beam_bays_x"]
        actual = plate / n
        self.assertEqual(n, 5)
        self.assertLessEqual(actual, 9.0 + 1e-9)

    def test_just_above_half_integer(self):
        # ratio = 4.5001 → ceil = 5
        plate = 4.5001 * 9.0
        g = self._grid(9.0, plate ** 2)
        n = g["beam_bays_x"]
        self.assertEqual(n, 5)

    def test_col_density_uses_floor_area(self):
        # column density must equal nodes / floor_area (not 1 / bay_area)
        floor_area = 900.0  # 30m × 30m
        span = 9.0
        g = self._grid(span, floor_area)
        n_x, n_y = g["beam_bays_x"], g["beam_bays_y"]
        expected_nodes = (n_x + 1) * (n_y + 1)
        expected_density = expected_nodes / floor_area
        self.assertAlmostEqual(g["column_density_per_m2"], expected_density, places=8)

    def test_actual_spacing_never_exceeds_span_sweep(self):
        """Sweep over a range of plate/span ratios and confirm invariant."""
        span = 7.5
        for ratio in [i * 0.1 for i in range(10, 80)]:
            plate = ratio * span
            g = self._grid(span, plate ** 2)
            n = g["beam_bays_x"]
            actual = plate / n
            self.assertLessEqual(
                actual, span + 1e-9,
                f"ratio={ratio:.1f}: actual spacing {actual:.3f}m > span {span}m (n={n})"
            )


class TestBeamLayoutFactorsCeil(unittest.TestCase):
    """ceil semantics via _beam_layout_factors path."""

    def _bays(self, span: float, floor_area: float):
        row = _floor_row(span, floor_area, mat_fam="concrete", max_span=span)
        result = _beam_layout_factors(
            row, total_gfa_m2=floor_area,
            needs_primary=True, needs_secondary=False,
        )
        return result["beam_bays_x"]

    def test_just_below_half_integer_beam(self):
        plate = 4.4999 * 9.0
        n = self._bays(9.0, plate ** 2)
        actual = plate / n
        self.assertLessEqual(actual, 9.0 + 1e-9)
        self.assertEqual(n, 5)

    def test_just_above_half_integer_beam(self):
        plate = 4.5001 * 9.0
        n = self._bays(9.0, plate ** 2)
        self.assertEqual(n, 5)


class TestF6EdgeConditions(unittest.TestCase):
    """Span inputs that are zero, negative, or non-finite must not reach math.ceil."""

    def _grid_spans(self, span_x, span_y, floor_area=900.0):
        row = pd.Series({
            "eval_span_x_m": span_x,
            "eval_span_y_m": span_y,
            "demand_span_m": span_x,
            "demand_trib_width_m": span_y,
            "demand_storeys": 1.0,
            "material_family": "concrete",
            "max_span": 9.0,
            "secondary_beam_spacing_m": None,
            "secondary_beam_spacing_used_m": None,
            "unit": "metric",
            "unit_system": "metric",
        })
        return _floor_grid_from_row(row, total_gfa_m2=floor_area)

    def test_zero_span_does_not_raise(self):
        g = self._grid_spans(0.0, 9.0)
        self.assertGreaterEqual(g["beam_bays_x"], 1)

    def test_negative_span_does_not_raise(self):
        g = self._grid_spans(-5.0, 9.0)
        self.assertGreaterEqual(g["beam_bays_x"], 1)

    def test_inf_span_does_not_raise(self):
        g = self._grid_spans(float("inf"), 9.0)
        self.assertGreaterEqual(g["beam_bays_x"], 1)

    def test_nan_span_does_not_raise(self):
        g = self._grid_spans(float("nan"), 9.0)
        self.assertGreaterEqual(g["beam_bays_x"], 1)

    def _layout_spans(self, span_x, span_y, floor_area=900.0):
        row = pd.Series({
            "eval_span_x_m": span_x,
            "eval_span_y_m": span_y,
            "demand_span_m": span_x,
            "demand_trib_width_m": span_y,
            "demand_storeys": 1.0,
            "material_family": "concrete",
            "max_span": 9.0,
            "secondary_beam_spacing_m": None,
            "secondary_beam_spacing_used_m": None,
            "unit": "metric",
            "unit_system": "metric",
        })
        return _beam_layout_factors(row, total_gfa_m2=floor_area,
                                    needs_primary=True, needs_secondary=False)

    def test_beam_layout_zero_span_does_not_raise(self):
        result = self._layout_spans(0.0, 9.0)
        self.assertGreaterEqual(result["beam_bays_x"], 1)

    def test_beam_layout_negative_span_does_not_raise(self):
        result = self._layout_spans(-3.0, 9.0)
        self.assertGreaterEqual(result["beam_bays_x"], 1)

    def test_beam_layout_inf_span_does_not_raise(self):
        result = self._layout_spans(float("inf"), 9.0)
        self.assertGreaterEqual(result["beam_bays_x"], 1)

    def test_beam_layout_nan_span_does_not_raise(self):
        result = self._layout_spans(float("nan"), 9.0)
        self.assertGreaterEqual(result["beam_bays_x"], 1)


class TestCompositeDeckSecondaryBeam(unittest.TestCase):
    """Composite-deck secondary-beam spacing must resolve from max_span (the
    deck's declared structural span capacity), the same fallback every other
    deck-type floor system (steel, precast) already uses -- not from
    secondary_beam_spacing_m, which stores deck trough pitch, not structural
    spacing.

    Regression guard: a prior defect made _secondary_spacing_from_floor return
    (None, "composite_deck_secondary_spacing_unchecked") unconditionally for
    composite deck, which made every composite-deck assembly requiring a
    secondary beam permanently incomplete/ineligible (assembly_rejection_reason
    "sec_beam:secondary_spacing_unverified") in every case study, since nearly
    all composite-deck catalogue rows declare beam_requirements="secondary".
    See SUMMARY_ASSEMBLIES_RANKED_MASS_SCHEMA restoration notes / commit
    4d8d5b97 for the full history.
    """

    def _composite_row(self, span_x_m=8.0, max_span=3.0, floor_area=900.0):
        return pd.Series({
            "eval_span_x_m": span_x_m,
            "eval_span_y_m": max_span,
            "demand_span_m": max_span,
            "demand_trib_width_m": max_span,
            "demand_storeys": 1.0,
            "material_family": "composite",
            "floor_type": "composite_deck",
            "max_span": max_span,
            "secondary_beam_spacing_m": 1.65,  # trough pitch — NOT structural spacing
            "secondary_beam_spacing_used_m": None,
            "unit": "metric",
            "unit_system": "metric",
        })

    def test_composite_deck_secondary_required_resolves_from_max_span(self):
        row = self._composite_row()
        layout = _beam_layout_factors(
            row, total_gfa_m2=900.0,
            needs_primary=True, needs_secondary=True,
        )
        self.assertIsNone(
            layout.get("secondary_spacing_status"),
            "Composite deck must resolve a real spacing, not be flagged unavailable"
        )
        self.assertEqual(layout["secondary_beam_spacing_source"], "max_span_structural")
        self.assertEqual(layout["secondary_beam_spacing_m"], 3.0)

    def test_composite_deck_secondary_not_required_no_status(self):
        # When no secondary beam is required, spacing resolution is moot.
        row = self._composite_row()
        layout = _beam_layout_factors(
            row, total_gfa_m2=900.0,
            needs_primary=True, needs_secondary=False,
        )
        self.assertIsNone(layout.get("secondary_spacing_status"))

    def test_nonzero_secondary_factor_when_deck_span_shorter_than_bay(self):
        # bay span (8.0) exceeds the deck's own structural span capacity
        # (max_span=3.0), so intermediate secondary beams are genuinely needed
        # -- and must now be counted and costed, not silently zeroed/rejected.
        row = self._composite_row(span_x_m=8.0, max_span=3.0)
        layout = _beam_layout_factors(
            row, total_gfa_m2=900.0,
            needs_primary=True, needs_secondary=True,
        )
        self.assertGreater(layout["n_secondary_beams"], 0)
        self.assertGreater(layout["secondary_beam_layout_factor"], 0.0)
        self.assertIsNone(layout.get("secondary_spacing_status"))

    def test_composite_deck_with_blank_material_family_still_resolves(self):
        # Some manufacturer catalogue rows (e.g. SMD) leave material_family
        # blank and rely on floor_type=="composite_deck" alone for detection.
        row = self._composite_row()
        row["material_family"] = ""
        layout = _beam_layout_factors(
            row, total_gfa_m2=900.0,
            needs_primary=True, needs_secondary=True,
        )
        self.assertIsNone(layout.get("secondary_spacing_status"))
        self.assertEqual(layout["secondary_beam_spacing_source"], "max_span_structural")

    def test_non_composite_floor_no_unavailable_status(self):
        # A concrete flat slab should not be flagged, even without secondary beams.
        row = pd.Series({
            "eval_span_x_m": 9.0,
            "eval_span_y_m": 9.0,
            "demand_span_m": 9.0,
            "demand_trib_width_m": 9.0,
            "demand_storeys": 1.0,
            "material_family": "concrete",
            "floor_type": "flat_slab",
            "max_span": 9.0,
            "secondary_beam_spacing_m": None,
            "secondary_beam_spacing_used_m": None,
            "unit": "metric",
            "unit_system": "metric",
        })
        layout = _beam_layout_factors(
            row, total_gfa_m2=900.0,
            needs_primary=True, needs_secondary=False,
        )
        self.assertIsNone(layout.get("secondary_spacing_status"))


class TestA2ColumnGridGeometry(unittest.TestCase):
    """A2: column counts use plan dimensions, bay dimensions, and gridlines."""

    def _grid(self, plan_x, plan_y, bay_x, bay_y):
        row = pd.Series({
            "eval_span_x_m": bay_x,
            "eval_span_y_m": bay_y,
            "demand_span_m": bay_x,
            "demand_trib_width_m": bay_y,
            "demand_storeys": 1.0,
            "unit": "metric",
            "unit_system": "metric",
        })
        return _floor_grid_from_row(
            row,
            total_gfa_m2=plan_x * plan_y,
            grid_config={
                "plan_length_x_m": plan_x,
                "plan_length_y_m": plan_y,
                "bay_x_m": bay_x,
                "bay_y_m": bay_y,
            },
        )

    def test_square_grid_counts_bays_and_gridlines(self):
        g = self._grid(33.0, 33.0, 6.6, 6.6)
        self.assertEqual(g["beam_bays_x"], 5)
        self.assertEqual(g["beam_bays_y"], 5)
        self.assertEqual(g["column_gridlines_x"], 6)
        self.assertEqual(g["column_gridlines_y"], 6)
        self.assertEqual(g["column_nodes_per_floor"], 36)

    def test_rectangular_grid_counts_each_direction_independently(self):
        g = self._grid(39.6, 45.0, 6.6, 7.5)
        self.assertEqual(g["beam_bays_x"], 6)
        self.assertEqual(g["beam_bays_y"], 6)
        self.assertEqual(g["column_nodes_per_floor"], 49)

    def test_warneford_6p6_by_6p6(self):
        g = self._grid(39.6, 39.6, 6.6, 6.6)
        self.assertEqual((g["beam_bays_x"], g["beam_bays_y"]), (6, 6))
        self.assertEqual(g["column_nodes_per_floor"], 49)

    def test_warneford_6p6_by_7p5(self):
        g = self._grid(39.6, 45.0, 6.6, 7.5)
        self.assertEqual((g["beam_bays_x"], g["beam_bays_y"]), (6, 6))
        self.assertEqual(g["column_nodes_per_floor"], 49)

    def test_warneford_6p6_by_9p0(self):
        g = self._grid(39.6, 54.0, 6.6, 9.0)
        self.assertEqual((g["beam_bays_x"], g["beam_bays_y"]), (6, 6))
        self.assertEqual(g["column_nodes_per_floor"], 49)

    def test_exact_divisible_dimensions(self):
        g = self._grid(30.0, 24.0, 6.0, 6.0)
        self.assertEqual((g["beam_bays_x"], g["beam_bays_y"]), (5, 4))
        self.assertEqual((g["column_gridlines_x"], g["column_gridlines_y"]), (6, 5))
        self.assertEqual(g["column_nodes_per_floor"], 30)

    def test_partial_final_bay_uses_ceil(self):
        g = self._grid(31.0, 24.1, 6.0, 6.0)
        self.assertEqual((g["beam_bays_x"], g["beam_bays_y"]), (6, 5))
        self.assertEqual(g["column_nodes_per_floor"], 42)

    def test_column_count_decreases_monotonically_as_bay_width_increases(self):
        counts = [
            self._grid(60.0, 36.0, bay, 6.0)["column_nodes_per_floor"]
            for bay in [5.0, 6.0, 7.5, 10.0]
        ]
        self.assertEqual(counts, sorted(counts, reverse=True))

    def test_column_section_dimensions_are_not_changed_by_grid_resolution(self):
        from edca_code.scripts.core.assembly_summary import _select_column_schedule

        floor = pd.Series({
            "eval_span_x_m": 6.0,
            "eval_span_y_m": 6.0,
            "demand_storeys": 2,
        })
        columns = pd.DataFrame([{
            "system_family": "col",
            "system_variant": "col",
            "material_family": "concrete",
            "carbon_per_m2": 1.0,
            "concrete_volume": 0.09,
            "column_width": 0.30,
            "column_depth": 0.40,
            "axial_capacity": 999999.0,
        }])
        selected = _select_column_schedule(
            columns,
            uls_area_load_kpa=5.0,
            best_floor=floor,
            total_gfa_m2=60.0 * 36.0 * 2,
            columns_by_floor=False,
            storey_height_m_override=3.5,
            grid_config={
                "plan_length_x_m": 60.0,
                "plan_length_y_m": 36.0,
                "bay_x_m": 6.0,
                "bay_y_m": 6.0,
            },
        )
        self.assertEqual(selected["avg_column_width"], 0.30)
        self.assertEqual(selected["avg_column_depth"], 0.40)


class TestA3SecondaryBeamGeometry(unittest.TestCase):
    """A3: secondary-beam structural span and count are independent."""

    def _row(self, span_x=9.0, span_y=6.6, spacing=3.0, material="concrete", floor_type="ribbed"):
        return pd.Series({
            "eval_span_x_m": span_x,
            "eval_span_y_m": span_y,
            "demand_span_m": span_x,
            "demand_trib_width_m": span_y,
            "demand_storeys": 1.0,
            "material_family": material,
            "floor_type": floor_type,
            "max_span": spacing,
            "secondary_beam_spacing_m": spacing,
            "secondary_beam_spacing_used_m": None,
            "unit": "metric",
            "unit_system": "metric",
        })

    def test_changing_spacing_changes_count_not_structural_span(self):
        a = _beam_layout_factors(self._row(spacing=3.0), 900.0, needs_primary=True, needs_secondary=True)
        b = _beam_layout_factors(self._row(spacing=4.5), 900.0, needs_primary=True, needs_secondary=True)
        self.assertEqual(a["secondary_beam_span_m"], 6.6)
        self.assertEqual(b["secondary_beam_span_m"], 6.6)
        self.assertNotEqual(a["n_secondary_beams"], b["n_secondary_beams"])

    def test_changing_support_span_changes_section_span_not_spacing(self):
        a = self._row(span_y=6.6, spacing=3.0)
        b = self._row(span_y=9.0, spacing=3.0)
        self.assertEqual(_secondary_beam_structural_span_from_floor(a), 6.6)
        self.assertEqual(_secondary_beam_structural_span_from_floor(b), 9.0)
        self.assertEqual(
            _beam_layout_factors(a, 900.0, needs_primary=True, needs_secondary=True)["secondary_beam_spacing_m"],
            _beam_layout_factors(b, 900.0, needs_primary=True, needs_secondary=True)["secondary_beam_spacing_m"],
        )

    def test_total_secondary_beam_length_per_bay_equals_count_times_span(self):
        layout = _beam_layout_factors(self._row(span_x=9.0, span_y=6.6, spacing=3.0), 900.0, needs_primary=True, needs_secondary=True)
        self.assertEqual(layout["n_secondary_beams"], 2)
        self.assertAlmostEqual(
            layout["n_secondary_beams"] * layout["secondary_beam_span_m"],
            13.2,
        )

    def test_secondary_section_sizing_uses_support_span_not_spacing(self):
        beams = pd.DataFrame([
            {"system_variant": "light", "material_family": "steel", "moment_capacity": 100.0, "shear_capacity": 9999.0, "carbon_per_m2": 1.0},
            {"system_variant": "heavy", "material_family": "steel", "moment_capacity": 200.0, "shear_capacity": 9999.0, "carbon_per_m2": 2.0},
        ])
        short = _filter_beams_sw(beams, 5.0, secondary=True, floor_row=self._row(span_y=6.6, spacing=3.0))
        long = _filter_beams_sw(beams, 5.0, secondary=True, floor_row=self._row(span_y=9.0, spacing=3.0))
        self.assertIn("light", set(short["system_variant"]))
        self.assertNotIn("light", set(long["system_variant"]))
        self.assertIn("heavy", set(long["system_variant"]))

    def test_beam_supported_floor_support_logic_is_preserved(self):
        clt = self._row(material="timber", floor_type="clt_floor", spacing=4.0)
        hollow = self._row(material="precast", floor_type="hollowcore", spacing=5.0)
        composite = self._row(material="composite", floor_type="composite_deck", spacing=1.65)
        self.assertEqual(_beam_layout_factors(clt, 900.0, needs_primary=True, needs_secondary=True)["secondary_beam_spacing_source"], "secondary_beam_spacing_m")
        self.assertEqual(_beam_layout_factors(hollow, 900.0, needs_primary=True, needs_secondary=True)["secondary_beam_spacing_source"], "max_span_structural")
        # Composite deck's secondary_beam_spacing_m stores deck trough pitch, not
        # structural spacing, so (like steel/precast) it is skipped in favour of
        # max_span -- the same fallback hollowcore uses, not a rejection.
        composite_layout = _beam_layout_factors(composite, 900.0, needs_primary=True, needs_secondary=True)
        self.assertEqual(composite_layout["secondary_beam_spacing_source"], "max_span_structural")
        self.assertIsNone(composite_layout["secondary_spacing_status"])

    def test_beamless_slabs_unaffected(self):
        layout = _beam_layout_factors(self._row(floor_type="flat_slab"), 900.0, needs_primary=False, needs_secondary=False)
        self.assertEqual(layout["secondary_beam_layout_factor"], 0.0)
        self.assertEqual(layout["n_secondary_beams"], 0)


class TestCatalogueUnitInterpretation(unittest.TestCase):
    """Catalogue rows carry their own unit_system; _row_length_to_m converts accordingly.

    A project with UNIT=metric does NOT trigger geometry conversion on control-file
    inputs (they are already in metres).  Catalogue row conversions are driven by
    the row's own unit_system / length_unit fields, independently of project UNIT.

    unit_system on a catalogue row means:
      - "imperial": stored length values are in feet → _row_length_to_m converts ft→m
      - "metric":   stored length values are already in metres → no conversion needed
    It does NOT mean the row is excluded from metric projects.
    """

    def _make_imperial_row(self, max_span_ft: float, mat_fam: str = "concrete") -> pd.Series:
        return pd.Series({
            "eval_span_x_m": 0.0,          # not used in this test path
            "eval_span_y_m": 0.0,
            "demand_span_m": 0.0,
            "demand_trib_width_m": 0.0,
            "demand_storeys": 1.0,
            "material_family": mat_fam,
            "floor_type": "flat_slab",
            "max_span": max_span_ft,        # stored in ft
            "secondary_beam_spacing_m": None,
            "secondary_beam_spacing_used_m": None,
            "unit": "imperial",             # row's own unit indicator
            "unit_system": "imperial",
            "length_unit": "",              # no explicit length_unit → falls back to unit_system
        })

    def test_imperial_catalogue_max_span_converted_to_m(self):
        from edca_code.scripts.core.assembly_summary import _row_length_to_m
        row = self._make_imperial_row(max_span_ft=30.0)
        span_m = _row_length_to_m(row, "max_span")
        self.assertAlmostEqual(span_m, 30.0 * 0.3048, places=4,
                               msg="Imperial row max_span=30 ft must convert to ~9.14 m")

    def test_metric_catalogue_max_span_unchanged(self):
        from edca_code.scripts.core.assembly_summary import _row_length_to_m
        row = pd.Series({
            "max_span": 9.0,
            "unit": "metric",
            "unit_system": "metric",
            "length_unit": "",
        })
        span_m = _row_length_to_m(row, "max_span")
        self.assertAlmostEqual(span_m, 9.0, places=4,
                               msg="Metric row max_span=9 m must remain 9 m")

    def test_project_unit_does_not_affect_catalogue_row_conversion(self):
        # The catalogue row's own unit_system drives conversion.
        # Whether the project is metric or imperial is irrelevant here.
        from edca_code.scripts.core.assembly_summary import _row_length_to_m
        imperial_row = self._make_imperial_row(max_span_ft=20.0)
        metric_row = pd.Series({
            "max_span": 6.0,
            "unit": "metric",
            "unit_system": "metric",
            "length_unit": "",
        })
        imp_m = _row_length_to_m(imperial_row, "max_span")
        met_m = _row_length_to_m(metric_row, "max_span")
        self.assertAlmostEqual(imp_m, 20.0 * 0.3048, places=4)
        self.assertAlmostEqual(met_m, 6.0, places=4)


if __name__ == "__main__":
    unittest.main()
