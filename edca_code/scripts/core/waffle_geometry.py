"""Geometry-based material takeoff for two-way waffle slabs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WaffleGeometry:
    top_thickness_m: float
    rib_depth_below_top_m: float
    rib_width_m: float
    rib_spacing_x_m: float
    rib_spacing_y_m: float
    solid_zone_fraction: float = 0.0


def volume_per_area(geometry: WaffleGeometry) -> float:
    """Net m³/m²: top slab + both rib directions − their intersections.

    A solid-zone fraction replaces its ribbed portion with full-depth concrete,
    so column strips/drops cannot be double-counted with the rib network.
    """
    g = geometry
    if min(g.top_thickness_m, g.rib_depth_below_top_m, g.rib_width_m,
           g.rib_spacing_x_m, g.rib_spacing_y_m) <= 0:
        raise ValueError("waffle geometry dimensions must be positive")
    if not 0 <= g.solid_zone_fraction <= 1:
        raise ValueError("solid_zone_fraction must be between zero and one")
    ribs_x = g.rib_width_m * g.rib_depth_below_top_m / g.rib_spacing_x_m
    ribs_y = g.rib_width_m * g.rib_depth_below_top_m / g.rib_spacing_y_m
    overlap = g.rib_width_m ** 2 * g.rib_depth_below_top_m / (g.rib_spacing_x_m * g.rib_spacing_y_m)
    ribbed = g.top_thickness_m + ribs_x + ribs_y - overlap
    solid = g.top_thickness_m + g.rib_depth_below_top_m
    return (1 - g.solid_zone_fraction) * ribbed + g.solid_zone_fraction * solid
