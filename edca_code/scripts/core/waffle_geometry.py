"""Geometry-based material takeoff for two-way waffle slabs."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WaffleGeometry:
    top_thickness_m: float
    rib_depth_below_top_m: float
    rib_width_m: float
    rib_spacing_x_m: float
    rib_spacing_y_m: float
    solid_zone_fraction: float = 0.0


def preliminary_solid_zone_fraction(*, span_x_m: float, span_y_m: float,
                                    spacing_x_m: float, spacing_y_m: float,
                                    floor_area_m2: float, interior_columns: int = 1,
                                    edge_columns: int = 0, corner_columns: int = 0,
                                    override: float | None = None) -> float:
    """ACI 318-14 8.2.4(b) via StructurePoint, preliminary waffle head rule.

    This is an early-design engineering assumption, not an EC2 punching
    perimeter or a code-derived concrete boundary.  Column counts and floor
    area are project state supplied by the resolved assembly.
    """
    if override is not None:
        if not 0 <= override <= 1:
            raise ValueError("solid-zone override must be between zero and one")
        return override
    if min(span_x_m, span_y_m, spacing_x_m, spacing_y_m, floor_area_m2) <= 0:
        raise ValueError("project panel geometry is required for waffle solid zones")
    ax = math.ceil((span_x_m / 3.0) / spacing_x_m) * spacing_x_m
    ay = math.ceil((span_y_m / 3.0) / spacing_y_m) * spacing_y_m
    area = ax * ay * (interior_columns + .75 * edge_columns + .5625 * corner_columns)
    return min(area / floor_area_m2, 1.0)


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
