"""Apply explicitly defined, non-production section-rationalization modes.

The input is the persisted member sweep.  No quantities are scaled and no
length is changed: a mode can only replace a member's selected UB designation
with a section already required by an explicitly defined member group.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from scripts.build_serviceability_member_results import RULES
from scripts.core.secondary_member_serviceability import evaluate_member

FLOORS = 3
REFERENCE_T = {
    ("Composite", 6.6): 840.000, ("Composite", 7.5): 1064.862, ("Composite", 9.0): 1367.488,
    ("Hollowcore", 6.6): 1008.000, ("Hollowcore", 7.5): 1014.208, ("Hollowcore", 9.0): 1179.390,
    ("CLT", 6.6): 1380.000, ("CLT", 7.5): 2021.694, ("CLT", 9.0): 2841.930,
}
_LINE = re.compile(r"secondary-x(?P<x>\d+)-line(?P<line>\d+)-y(?P<y>\d+)")


def _max_section(frame: pd.DataFrame, rank: dict[str, float]) -> str:
    return max(frame["standard_section"], key=lambda section: rank[section])


def _replace_by_group(frame: pd.DataFrame, mask: pd.Series, columns: list[str], rank: dict[str, float]) -> None:
    grouper: str | list[str] = columns[0] if len(columns) == 1 else columns
    for _, index in frame.loc[mask].groupby(grouper, dropna=False).groups.items():
        frame.loc[index, "standard_section"] = _max_section(frame.loc[index], rank)


def standardize(frame: pd.DataFrame, *, u_mode: str, p_mode: str, rank: dict[str, float]) -> pd.DataFrame:
    """Return sections after the requested U/P rule, preserving member lengths."""
    out = frame.copy()
    out["standard_section"] = out["selected_section"]
    # U modes distinguish repeated interior bays from *every* perimeter bay;
    # P modes retain the narrower physical partial-segment designation.
    partial = out["length_status"].eq("partial_edge")
    interior_full = out["length_status"].eq("full_length") & out["zone_id"].eq("repeated_full_bay")
    if u_mode == "U1":
        _replace_by_group(out, pd.Series(True, index=out.index),
                          ["span_m", "tributary_width_m", "permanent_area_kpa", "imposed_area_kpa", "rule_set"], rank)
    elif u_mode == "U2":
        # Every secondary member in a complete x/y structural bay shares one
        # designation. Perimeter partial bays are deliberately untouched.
        _replace_by_group(out, interior_full, ["bay_id"], rank)
    elif u_mode == "U3":
        _replace_by_group(out, interior_full, ["floor_designation"], rank)
        _replace_by_group(out, ~interior_full, ["floor_designation"], rank)
    elif u_mode in {"U4", "U5"}:
        _replace_by_group(out, pd.Series(True, index=out.index), ["floor_designation"], rank)
    elif u_mode != "U0":
        raise ValueError(u_mode)

    if p_mode == "P1":
        # A partial y-segment inherits the designation on the explicit same
        # x-bay/line full segment. It remains a separate member and length.
        parsed = out.member_id.str.extract(_LINE)
        out["_line_id"] = "x" + parsed["x"] + "-line" + parsed["line"]
        full_sections = out.loc[~partial].groupby("_line_id").apply(lambda x: _max_section(x, rank), include_groups=False)
        for index, line_id in out.loc[partial, "_line_id"].items():
            if line_id in full_sections.index:
                out.loc[index, "standard_section"] = full_sections.loc[line_id]
        out.drop(columns="_line_id", inplace=True)
    elif p_mode == "P2":
        _replace_by_group(out, partial, ["floor_designation"], rank)
    elif p_mode == "P3":
        # Same geometric line only; this does not merge segments or supports.
        parsed = out.member_id.str.extract(_LINE)
        out["_line_id"] = "x" + parsed["x"] + "-line" + parsed["line"]
        _replace_by_group(out, pd.Series(True, index=out.index), ["_line_id"], rank)
        out.drop(columns="_line_id", inplace=True)
    elif p_mode != "P0":
        raise ValueError(p_mode)
    return out


def _evaluated(frame: pd.DataFrame, properties: dict[str, dict]) -> pd.DataFrame:
    rows = []
    required = RULES[frame["rule_set"].iloc[0]]
    for row in frame.itertuples(index=False):
        r = evaluate_member(section=properties[row.standard_section], span_m=row.span_m,
                            tributary_m=row.tributary_width_m,
                            permanent_kpa=row.permanent_area_kpa, imposed_kpa=row.imposed_area_kpa)
        checks = {"moment_util": r["moment_util"], "shear_util": r["shear_util"]}
        checks.update({name: r[name] for name in required})
        check = max(checks, key=checks.get)
        rows.append((r["moment_util"], r["shear_util"], r["total_l250_util"], r["total_l300_util"],
                     r["imposed_l360_util"], r["imposed_l500_util"], check, checks[check]))
    return pd.DataFrame(rows, columns=["moment_util", "shear_util", "total_l250_util", "total_l300_util",
                                       "imposed_l360_util", "imposed_l500_util", "governing_check", "governing_util"], index=frame.index)


def build_matrix(detailed: pd.DataFrame, properties: pd.DataFrame) -> pd.DataFrame:
    prop = properties.set_index("ub_designation")[["mass_kg_m", "iy_m4", "wpl_y_m3", "depth_m", "web_thickness_m"]].to_dict("index")
    rank = properties.set_index("ub_designation")["mass_kg_m"].to_dict()
    chosen = detailed[(detailed.rule_set.isin(["S0", "S5", "S6"]))].copy()
    rows = []
    scenario_keys = ["family", "nominal_span_m", "layout_id", "lines", "rule_set"]
    for key, scenario in chosen.groupby(scenario_keys, sort=True):
        base = standardize(scenario, u_mode="U0", p_mode="P0", rank=rank)
        base_mass = sum(rank[s] * length for s, length in zip(base.standard_section, base.member_length_m)) * FLOORS
        for u_mode in ("U0", "U1", "U2", "U3", "U4", "U5"):
            for p_mode in ("P0", "P1", "P2", "P3"):
                applied = standardize(scenario, u_mode=u_mode, p_mode=p_mode, rank=rank)
                checks = _evaluated(applied, prop)
                mass_floor = sum(rank[s] * length for s, length in zip(applied.standard_section, applied.member_length_m))
                counts = Counter(applied.standard_section)
                governing_index = checks.governing_util.idxmax()
                ref_kg = REFERENCE_T[(key[0], key[1])] * 1000
                rows.append({
                    **dict(zip(scenario_keys, key)), "u_mode": u_mode, "p_mode": p_mode,
                    "physical_members_per_floor": len(applied), "direct_length_m_per_floor": applied.member_length_m.sum(),
                    "distinct_section_count": len(counts),
                    "section_frequencies": ";".join(f"{s}:{counts[s]}" for s in sorted(counts)),
                    "governing_member_id": applied.loc[governing_index, "member_id"],
                    "governing_check": checks.loc[governing_index, "governing_check"],
                    "governing_util": checks.governing_util.max(),
                    "median_governing_util": checks.governing_util.median(),
                    "max_overdesign_ratio": (1 / checks.governing_util).max(),
                    "median_overdesign_ratio": (1 / checks.governing_util).median(),
                    "average_kg_m": mass_floor / applied.member_length_m.sum(),
                    "total_mass_kg": mass_floor * FLOORS,
                    "increase_vs_u0_p0_pct": 100 * (mass_floor * FLOORS / base_mass - 1),
                    "reference_mass_kg": ref_kg,
                    "error_vs_literal_pct": 100 * (mass_floor * FLOORS / ref_kg - 1),
                    "section_change_count": (applied.standard_section != scenario.selected_section).sum(),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--properties", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    matrix = build_matrix(pd.read_csv(args.members), pd.read_csv(args.properties))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
