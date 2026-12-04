"""Preregistered V3 physical-quantity gates for floor systems.

These checks deliberately distinguish a missing physical input from a zero
quantity.  They are not calibration rules: a candidate without the geometry
or manufacturer product data needed to represent its material boundary is not
eligible for quantity reporting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import math


@dataclass(frozen=True)
class PhysicalQuantityStatus:
    supported: bool
    status: str
    evidence: str


def _number(row: Any, name: str) -> float | None:
    try:
        value = row.get(name)
        value = float(value)
    except (TypeError, ValueError, AttributeError):
        return None
    return value if math.isfinite(value) else None


def _positive(row: Any, *names: str) -> bool:
    return all((_number(row, name) or 0.0) > 0.0 for name in names)


def _legacy_source_needs_reconciliation(row: Any) -> bool:
    """A cited legacy source may be extractable but not yet migrated.

    This is deliberately distinct from a genuinely unknown/heuristic row: it
    is ineligible for a V3 physical takeoff today, but is not a claim that the
    product has no defensible quantity information.
    """
    source = str(row.get("source", "") or "").strip().lower()
    return source not in {"", "nan", "none", "heuristic"}


def floor_physical_quantity_status(row: Any) -> PhysicalQuantityStatus:
    """Return whether V3 can report this floor's material quantity boundary.

    The status is deliberately conservative.  A legacy catalog ``concrete_volume``
    or ``steel_volume`` is not evidence of a composite profile, waffle rib layout,
    or hollowcore void pattern.
    """
    floor_type = str(row.get("floor_type", "") or "").strip().lower()

    if floor_type == "composite_deck":
        # Sheet mass is a manufacturer property.  Concrete must come from a
        # manufacturer fill table or documented profile geometry: there is no
        # universal flute/void fraction.
        if not str(row.get("deck_profile_id", "") or "").strip():
            if _legacy_source_needs_reconciliation(row):
                return PhysicalQuantityStatus(False, "COMPOSITE_DECK_SOURCE_RECONCILIATION_REQUIRED", "legacy_manufacturer_source_not_yet_migrated")
            return PhysicalQuantityStatus(False, "COMPOSITE_DECK_PROFILE_REQUIRED", "manufacturer_profile_missing")
        deck_depth = _number(row, "deck_profile_depth_m") or _number(row, "deck_depth") or _number(row, "rib_depth")
        if not (_positive(row, "deck_gauge_mm", "deck_sheet_mass_kg_per_m2", "overall_depth") and deck_depth > 0):
            if _legacy_source_needs_reconciliation(row):
                return PhysicalQuantityStatus(False, "COMPOSITE_DECK_SOURCE_RECONCILIATION_REQUIRED", "legacy_manufacturer_source_not_yet_migrated")
            return PhysicalQuantityStatus(False, "COMPOSITE_DECK_PRODUCT_GEOMETRY_REQUIRED", "profile_gauge_or_depth_missing")
        gauge_mm = _number(row, "deck_gauge_mm")
        # The V3 field is millimetres.  This prevents a profile depth, a span,
        # or a metre-valued legacy gauge from being silently interpreted as
        # sheet thickness.
        if gauge_mm is None or not 0.4 <= gauge_mm <= 3.0:
            return PhysicalQuantityStatus(False, "COMPOSITE_DECK_GAUGE_OUT_OF_RANGE", "deck_gauge_mm_must_be_0p4_to_3p0")
        explicit_components = _positive(row, "concrete_above_deck_volume", "concrete_in_deck_flutes_volume")
        table_fill = _number(row, "deck_flute_fill_m3_per_m2")
        has_trapezoid = _positive(row, "deck_top_width_m", "deck_bottom_width_m", "deck_pitch_m")
        if table_fill is not None and table_fill <= 0:
            return PhysicalQuantityStatus(False, "COMPOSITE_DECK_FLUTE_FILL_INVALID", "manufacturer_fill_invalid")
        if table_fill is None and not has_trapezoid and not explicit_components:
            if _legacy_source_needs_reconciliation(row):
                return PhysicalQuantityStatus(False, "COMPOSITE_DECK_SOURCE_RECONCILIATION_REQUIRED", "legacy_manufacturer_source_not_yet_migrated")
            return PhysicalQuantityStatus(False, "COMPOSITE_DECK_FLUTE_FILL_OR_GEOMETRY_REQUIRED", "manufacturer_fill_or_profile_geometry_missing")
        evidence = (
            "manufacturer_concrete_volume_table" if (table_fill is not None or explicit_components)
            else "manufacturer_profile_trapezoid_geometry_approx_10pct_conservative"
        )
        return PhysicalQuantityStatus(True, "SUPPORTED", evidence)

    if floor_type == "waffle_slab":
        required = (
            "top_slab_depth", "rib_width", "rib_spacing_x", "rib_spacing_y",
            "overall_depth",
        )
        if not _positive(row, *required):
            # Catalogue-provided concrete volume is trusted when rib geometry is
            # absent (takeoff.py falls back to the scalar concrete_volume).
            if _positive(row, "concrete_volume"):
                return PhysicalQuantityStatus(True, "SUPPORTED", "catalogue_concrete_volume")
            return PhysicalQuantityStatus(False, "WAFFLE_GEOMETRY_AND_COLUMN_LAYOUT_REQUIRED", "rib_or_column_geometry_missing")
        return PhysicalQuantityStatus(True, "SUPPORTED", "product_rib_geometry; project_solid_zone_required_at_takeoff")

    if floor_type == "hollowcore":
        # A scalar concrete volume cannot establish void pattern, grout/infill
        # basis, or manufacturer panel self weight.
        if not _positive(row, "panel_mass_kg_per_m2"):
            if _legacy_source_needs_reconciliation(row):
                return PhysicalQuantityStatus(False, "HOLLOWCORE_SOURCE_RECONCILIATION_REQUIRED", "legacy_manufacturer_source_not_yet_migrated")
            return PhysicalQuantityStatus(False, "HOLLOWCORE_MANUFACTURER_MASS_REQUIRED", "panel_depth_void_pattern_or_mass_missing")
        return PhysicalQuantityStatus(True, "SUPPORTED", "manufacturer_panel_mass")

    if floor_type in {"clt_floor", "lvl_panel", "solid_plank", "thermal_floor"}:
        wants_screed = str(row.get("requires_screed", "") or "").strip().lower() in {"true", "1", "yes", "y"}
        wants_screed = wants_screed or str(row.get("requires_topping", "") or "").strip().lower() in {"true", "1", "yes", "y"}
        if wants_screed and not _positive(row, "screed_depth") and not _positive(row, "screed_volume"):
            return PhysicalQuantityStatus(False, "TIMBER_SCREED_DEPTH_OR_VOLUME_REQUIRED", "explicit_build_up_input_missing")
        if wants_screed and not str(row.get("material_screed_id", "") or "").strip():
            return PhysicalQuantityStatus(False, "TIMBER_SCREED_MATERIAL_REQUIRED", "explicit_density_material_missing")
        return PhysicalQuantityStatus(True, "SUPPORTED", "clt_density_default_470_kg_m3")

    return PhysicalQuantityStatus(True, "SUPPORTED", "not_subject_to_v3_product_geometry_gate")
