"""Experimental explicit secondary-member geometry for released Warneford rows.

This module deliberately does not participate in production quantity reporting.
It exposes the convention hidden by the existing area-normalized takeoff by
enumerating every interior secondary member segment for fixed-area and
fixed-grid plans.  Members are split at primary grid lines; no member or line
is counted more than once.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

AREA = 5690.0
FLOORS = 3
Y_BAY = 6.6
FAMILIES = {
    "Composite": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
    "Hollowcore": "Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
    "CLT": "Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
}


@dataclass(frozen=True)
class Plan:
    convention: str
    width_m: float
    length_m: float
    x_bays: tuple[float, ...]
    y_bays: tuple[float, ...]


def _tile(length: float, nominal: float) -> tuple[float, ...]:
    whole = int(math.floor(length / nominal + 1e-9))
    residual = length - whole * nominal
    bays = [nominal] * whole
    if residual > 1e-8:
        bays.append(residual)
    return tuple(bays or [length])


def fixed_area_plan(x_bay: float, y_bay: float = Y_BAY) -> Plan:
    # Aspect ratio follows nominal bays; partial perimeter bays close the exact area.
    width = math.sqrt(AREA * x_bay / y_bay)
    length = AREA / width
    return Plan("fixed_area_nominal_aspect", width, length, _tile(width, x_bay), _tile(length, y_bay))


def fixed_grid_plan(x_bay: float, y_bay: float, n_x: int, n_y: int) -> Plan:
    return Plan("fixed_diagnostic_grid", n_x * x_bay, n_y * y_bay, tuple([x_bay] * n_x), tuple([y_bay] * n_y))


def secondary_members(plan: Plan, interior_lines_per_bay: int, *, orientation: str) -> list[dict]:
    """Enumerate interior secondary segments; bounding primary grid lines are excluded."""
    members: list[dict] = []
    x0 = 0.0
    if orientation == "current":
        # Secondary beams divide every x bay and span each y bay.
        for ix, x_bay in enumerate(plan.x_bays):
            y0 = 0.0
            for line in range(1, interior_lines_per_bay + 1):
                x = x0 + x_bay * line / (interior_lines_per_bay + 1)
                for iy, y_bay in enumerate(plan.y_bays):
                    members.append({"member_id": f"S-X{ix}-L{line}-Y{iy}", "x0_m": x, "y0_m": y0, "x1_m": x, "y1_m": y0 + y_bay, "length_m": y_bay, "x_bay": ix, "y_bay": iy, "classification": "interior_secondary"})
                    y0 += y_bay
            x0 += x_bay
    else:
        # Sensitivity: nominal span is the secondary span; swap directions.
        y0 = 0.0
        for iy, y_bay in enumerate(plan.y_bays):
            x0 = 0.0
            for line in range(1, interior_lines_per_bay + 1):
                y = y0 + y_bay * line / (interior_lines_per_bay + 1)
                for ix, x_bay in enumerate(plan.x_bays):
                    members.append({"member_id": f"S-Y{iy}-L{line}-X{ix}", "x0_m": x0, "y0_m": y, "x1_m": x0 + x_bay, "y1_m": y, "length_m": x_bay, "x_bay": ix, "y_bay": iy, "classification": "interior_secondary"})
                    x0 += x_bay
            y0 += y_bay
    return members


def run(repo: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict] = []
    member_rows: list[dict] = []
    for nominal in (6.6, 7.5, 9.0):
        ranked = pd.read_csv(repo / f"outputs/full/warneford_{nominal}/summary_assemblies_ranked.csv", low_memory=False)
        mass = pd.read_csv(repo / f"outputs/full/warneford_{nominal}/summary_assemblies_ranked_mass.csv", low_memory=False)
        for family, cls in FAMILIES.items():
            row = ranked[ranked.structural_class.eq(cls)].iloc[0]
            mass_row = mass[mass.structural_class.eq(cls)].iloc[0]
            current_lines = int(row.n_secondary_beams)
            kg_m = float(mass_row.secondary_beam_steel_mass_kg) / (AREA * current_lines / float(row.column_bay_x_m) * FLOORS)
            for plan in (
                fixed_area_plan(float(row.column_bay_x_m)),
                fixed_grid_plan(
                    float(row.column_bay_x_m), float(row.column_bay_y_m),
                    int(row.beam_bays_x), int(row.beam_bays_y),
                ),
            ):
                for orientation in ("current", "secondary_span_sensitivity"):
                    members = secondary_members(plan, current_lines, orientation=orientation)
                    length_per_floor = sum(m["length_m"] for m in members)
                    normalized_per_floor = AREA * current_lines / float(row.column_bay_x_m)
                    total_mass = length_per_floor * FLOORS * kg_m
                    summaries.append({
                        "family": family, "nominal_span_m": nominal, "convention": plan.convention,
                        "orientation": orientation, "plan_width_m": plan.width_m, "plan_length_m": plan.length_m,
                        "plan_area_m2": plan.width_m * plan.length_m, "x_full_bays": len(plan.x_bays) - int(plan.x_bays[-1] != float(row.column_bay_x_m)),
                        "y_full_bays": len(plan.y_bays) - int(plan.y_bays[-1] != Y_BAY),
                        "x_partial_bay_m": plan.x_bays[-1] if plan.x_bays[-1] != float(row.column_bay_x_m) else 0.0,
                        "y_partial_bay_m": plan.y_bays[-1] if plan.y_bays[-1] != Y_BAY else 0.0,
                        "interior_lines_per_bay": current_lines, "physical_segments_per_floor": len(members),
                        "continuous_line_equivalents_per_floor": length_per_floor / float(row.secondary_beam_span_m),
                        "explicit_secondary_length_m_per_floor": length_per_floor,
                        "normalized_secondary_length_m_per_floor": normalized_per_floor,
                        "section_kg_per_m": kg_m, "explicit_secondary_mass_kg": total_mass,
                        "baseline_secondary_mass_kg": float(mass_row.secondary_beam_steel_mass_kg),
                    })
                    for m in members:
                        member_rows.append({"family": family, "nominal_span_m": nominal, "convention": plan.convention, "orientation": orientation, **m})
    return pd.DataFrame(summaries), pd.DataFrame(member_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary, members = run(args.repo)
    summary.to_csv(args.out_dir / "explicit_secondary_geometry_summary.csv", index=False)
    members.to_csv(args.out_dir / "explicit_secondary_members.csv", index=False)


if __name__ == "__main__":
    main()
