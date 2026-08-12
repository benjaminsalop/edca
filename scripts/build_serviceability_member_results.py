"""Persist the existing non-production serviceability sweep at member level.

This is deliberately an audit writer: it neither reads controls nor changes
production selection.  The rule labels retain the definitions used by the
published 189-row experiment so the aggregate can be reproduced from the
durable member results rather than an opaque list of section designations.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import pandas as pd

from edca_code.scripts.core.secondary_member_takeoff import (
    enumerate_interior_secondary_members,
)
from scripts.core.secondary_member_serviceability import evaluate_member


AREA_M2 = 5690.0
SPAN_M = 6.6
FLOORS = 3
RULES = {
    "S0": (),
    "S1": ("total_l250_util",),
    "S2": ("total_l300_util",),
    "S3": ("imposed_l360_util",),
    "S4": ("imposed_l500_util",),
    "S5": ("total_l300_util", "imposed_l360_util"),
    "S6": ("total_l300_util", "imposed_l500_util"),
}
# These are the load ledgers explicitly used in the completed aggregate
# experiment.  They are held here, rather than inferred, so its numerical
# result remains reproducible and clearly non-production.
FAMILIES = {
    "Composite": {"permanent_kpa": 2.308, "imposed_kpa": 7.5},
    "Hollowcore": {"permanent_kpa": 4.55, "imposed_kpa": 10.0},
    "CLT": {"permanent_kpa": 4.065056, "imposed_kpa": 4.0},
}


def governing_check(result: dict, required: tuple[str, ...]) -> str:
    checks = {"moment_util": result["moment_util"], "shear_util": result["shear_util"]}
    checks.update({key: result[key] for key in required})
    return max(checks, key=checks.get)


def first_passing(sections: list[dict], *, span_m: float, tributary_m: float,
                  permanent_kpa: float, imposed_kpa: float, required: tuple[str, ...]) -> dict:
    for section in sections:
        result = evaluate_member(section=section, span_m=span_m, tributary_m=tributary_m,
                                 permanent_kpa=permanent_kpa, imposed_kpa=imposed_kpa)
        if result["moment_util"] <= 1 and result["shear_util"] <= 1 and all(result[key] <= 1 for key in required):
            return result
    raise RuntimeError(f"no passing UB for span={span_m}, tributary={tributary_m}, required={required}")


def aggregate_member_results(rows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate durable per-member data back to the original 189-row shape."""
    keys = ["family", "nominal_span_m", "lines", "rule_set"]
    result = []
    for key, group in rows.groupby(keys, sort=True):
        counts = Counter(group["selected_section"])
        distribution = ";".join(sorted(counts))
        governing = group["governing_util"].max()
        result.append({
            **dict(zip(keys, key)),
            "physical_members_per_floor": len(group),
            "physical_length_m_per_floor": group["member_length_m"].sum(),
            "permanent_area_kpa": group["permanent_area_kpa"].iloc[0],
            "imposed_area_kpa": group["imposed_area_kpa"].iloc[0],
            "selected_sections": distribution,
            "mean_kg_m": group["physical_member_mass_kg"].sum() / group["member_length_m"].sum(),
            "total_mass_kg": group["physical_member_mass_kg"].sum() * FLOORS,
            "governing_util": governing,
        })
    return pd.DataFrame(result)


def build(sections: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for family, loads in FAMILIES.items():
        for nominal_grid in (6.6, 7.5, 9.0):
            # Preserve the completed experiment's practical-density bounds:
            # at 9 m it evaluated 3/4/5 rather than 2/3/4 lines.
            for lines in ((2, 3, 4) if nominal_grid < 9.0 else (3, 4, 5)):
                members = enumerate_interior_secondary_members(
                    area_m2=AREA_M2, bay_x_m=nominal_grid, bay_y_m=SPAN_M,
                    interior_lines_per_bay=lines,
                )
                for rule, required in RULES.items():
                    for member in members:
                        r = first_passing(sections, span_m=member.length_m,
                                          tributary_m=member.tributary_width_m,
                                          permanent_kpa=loads["permanent_kpa"],
                                          imposed_kpa=loads["imposed_kpa"], required=required)
                        check_values = {key: r[key] for key in (
                            "moment_util", "shear_util", "total_l250_util", "total_l300_util",
                            "imposed_l360_util", "imposed_l500_util",
                        )}
                        rows.append({
                            "case_id": f"warneford_{family.lower()}_{nominal_grid:g}",
                            "family": family, "nominal_span_m": nominal_grid,
                            "floor_designation": "representative_typical_floor", "floor_index": 1,
                            "layout_id": f"grid_{nominal_grid:g}_lines_{lines}", "lines": lines,
                            "actual_support_spacing_m": nominal_grid / (lines + 1),
                            "rule_set": rule, "member_id": member.member_id,
                            "bay_id": f"x{member.x_bay_index}-y{member.y_bay_index}",
                            "zone_id": "perimeter_partial" if (
                                member.length_m < SPAN_M - 1e-9 or member.tributary_width_m < nominal_grid / (lines + 1) - 1e-9
                            ) else "repeated_full_bay",
                            "member_classification": member.classification,
                            "length_status": "partial_edge" if member.length_m < SPAN_M - 1e-9 else "full_length",
                            "start_x_m": member.start_x_m, "start_y_m": member.start_y_m,
                            "end_x_m": member.end_x_m, "end_y_m": member.end_y_m,
                            "member_length_m": member.length_m, "span_m": member.length_m,
                            "tributary_width_m": member.tributary_width_m,
                            "permanent_area_kpa": loads["permanent_kpa"], "imposed_area_kpa": loads["imposed_kpa"],
                            "permanent_line_kn_m": r["g_line_kn_m"], "imposed_line_kn_m": r["q_line_kn_m"],
                            "beam_self_weight_kn_m": r["steel_self_weight_kn_m"],
                            "uls_moment_ed_knm": r["moment_ed_knm"], "uls_shear_ed_kn": r["shear_ed_kn"],
                            "permanent_deflection_mm": r["deflection_g_mm"], "imposed_deflection_mm": r["deflection_q_mm"],
                            "total_deflection_mm": r["deflection_total_mm"],
                            "selected_section": r["section"],
                            "section_mass_kg_m": next(s["mass_kg_m"] for s in sections if s["ub_designation"] == r["section"]),
                            **check_values, "governing_check": governing_check(r, required),
                            "governing_util": max([r["moment_util"], r["shear_util"]] + [r[key] for key in required]),
                            "physical_member_mass_kg": next(s["mass_kg_m"] for s in sections if s["ub_designation"] == r["section"]) * member.length_m,
                        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--properties", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aggregate-out", type=Path, required=True)
    args = parser.parse_args()
    cols = ["ub_designation", "mass_kg_m", "iy_m4", "wpl_y_m3", "depth_m", "web_thickness_m"]
    sections = pd.read_csv(args.properties)[cols].sort_values("mass_kg_m").to_dict("records")
    detailed = build(sections)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)
    aggregate_member_results(detailed).to_csv(args.aggregate_out, index=False)


if __name__ == "__main__":
    main()
