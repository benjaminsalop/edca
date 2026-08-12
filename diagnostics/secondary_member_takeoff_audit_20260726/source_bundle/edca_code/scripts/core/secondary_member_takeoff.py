"""Explicit, fixed-area secondary-member geometry and quantity takeoff.

The default assembly path remains the legacy normalized takeoff.  This module
is a physically traceable opt-in candidate: it tiles a stated floor area using
nominal bay proportions, closes it with partial perimeter bays, and enumerates
interior secondary-beam segments without shared-member duplication.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SecondaryMember:
    member_id: str
    start_x_m: float
    start_y_m: float
    end_x_m: float
    end_y_m: float
    length_m: float
    tributary_width_m: float
    x_bay_index: int
    y_bay_index: int
    classification: str = "interior_secondary"


def _tile(length_m: float, nominal_bay_m: float) -> list[float]:
    if length_m <= 0 or nominal_bay_m <= 0:
        return []
    full = int(math.floor(length_m / nominal_bay_m + 1e-9))
    remainder = length_m - full * nominal_bay_m
    bays = [nominal_bay_m] * full
    if remainder > 1e-8:
        bays.append(remainder)
    return bays or [length_m]


def fixed_area_plan_bays(area_m2: float, bay_x_m: float, bay_y_m: float) -> tuple[list[float], list[float]]:
    """Return full and partial bay dimensions for a fixed-area nominal-aspect plan."""
    if area_m2 <= 0 or bay_x_m <= 0 or bay_y_m <= 0:
        return [], []
    width_m = math.sqrt(area_m2 * bay_x_m / bay_y_m)
    length_m = area_m2 / width_m
    return _tile(width_m, bay_x_m), _tile(length_m, bay_y_m)


def enumerate_interior_secondary_members(
    *,
    area_m2: float,
    bay_x_m: float,
    bay_y_m: float,
    interior_lines_per_bay: int,
) -> list[SecondaryMember]:
    """Enumerate y-spanning secondary segments inside every x bay.

    Each interior line is owned by exactly one x bay.  It is segmented at
    primary y-grid lines, so the output represents fabricated/analytical
    members rather than a density coefficient or a duplicate shared line.
    """
    if interior_lines_per_bay <= 0:
        return []
    x_bays, y_bays = fixed_area_plan_bays(area_m2, bay_x_m, bay_y_m)
    members: list[SecondaryMember] = []
    x0 = 0.0
    for ix, x_bay in enumerate(x_bays):
        y0 = 0.0
        for line in range(1, interior_lines_per_bay + 1):
            x = x0 + x_bay * line / (interior_lines_per_bay + 1)
            for iy, y_bay in enumerate(y_bays):
                members.append(SecondaryMember(
                    member_id=f"secondary-x{ix}-line{line}-y{iy}",
                    start_x_m=x, start_y_m=y0, end_x_m=x, end_y_m=y0 + y_bay,
                    length_m=y_bay, tributary_width_m=x_bay / (interior_lines_per_bay + 1),
                    x_bay_index=ix, y_bay_index=iy,
                ))
                y0 += y_bay
        x0 += x_bay
    return members


def secondary_member_takeoff_summary(**kwargs: float | int) -> dict[str, float | int]:
    """Return direct member totals plus the comparable legacy normalized length."""
    members = enumerate_interior_secondary_members(**kwargs)  # type: ignore[arg-type]
    area_m2 = float(kwargs["area_m2"])
    bay_x_m = float(kwargs["bay_x_m"])
    lines = int(kwargs["interior_lines_per_bay"])
    length = sum(member.length_m for member in members)
    return {
        "physical_segments": len(members),
        "physical_length_m": length,
        "normalized_length_m": area_m2 * lines / bay_x_m if bay_x_m > 0 else 0.0,
        "takeoff_ratio": length / (area_m2 * lines / bay_x_m) if area_m2 > 0 and bay_x_m > 0 and lines > 0 else 1.0,
    }
