"""Read-only integer-layout experiments for Warneford steel secondary beams.

This is intentionally an experiment harness, not production design logic.  It
uses released selected-row loads plus the canonical steel catalogue to compare
integer support-line layouts.  The available catalogue has moment, shear and
depth fields, but not section inertia, shear-connection or construction-stage
deck properties; those checks are explicitly reported as unavailable rather
than silently approximated.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from edca_code.scripts.core.secondary_member_takeoff import secondary_member_takeoff_summary

AREA_PER_FLOOR_M2 = 5690.0
FLOORS = 3
G_KN_PER_KG = 9.81 / 1000.0
STEEL_DENSITY_KG_M3 = 7850.0
KGF_TO_KN = 0.00980665

CASES = {
    "6.6": {
        "Composite": 840_000.0,
        "Hollowcore": 1_008_000.0,
        "CLT": 1_380_000.0,
    },
    "7.5": {
        "Composite": 1_064_862.0,
        "Hollowcore": 1_014_208.0,
        "CLT": 2_021_694.0,
    },
    "9.0": {
        "Composite": 1_367_488.0,
        "Hollowcore": 1_179_390.0,
        "CLT": 2_841_930.0,
    },
}
CLASSES = {
    "Composite": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
    "Hollowcore": "Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
    "CLT": "Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
}


def _steel_sections(path: Path) -> pd.DataFrame:
    beams = pd.read_parquet(path)
    out = beams[beams["beam_variant_id"].astype(str).str.startswith("uk_ub_")].copy()
    out["kg_per_m"] = pd.to_numeric(out["steel_volume"], errors="coerce") * STEEL_DENSITY_KG_M3
    out["moment_knm"] = pd.to_numeric(out["moment_capacity"], errors="coerce") * KGF_TO_KN
    out["shear_kn"] = pd.to_numeric(out["shear_capacity"], errors="coerce") * KGF_TO_KN
    out["depth_m"] = pd.to_numeric(out["beam_depth"], errors="coerce")
    out["max_span_m"] = pd.to_numeric(out["max_span"], errors="coerce")
    return out.dropna(subset=["kg_per_m", "moment_knm", "shear_kn", "depth_m", "max_span_m"])


def _select_section(sections: pd.DataFrame, *, span_m: float, uls_area_kpa: float,
                    tributary_m: float, span_depth_ratio: float) -> tuple[pd.Series | None, dict[str, float]]:
    self_weight = 1.35 * sections["kg_per_m"] * G_KN_PER_KG
    line_load = uls_area_kpa * tributary_m + self_weight
    moment = line_load * span_m**2 / 8.0
    shear = line_load * span_m * 0.63
    feasible = sections[
        (sections["max_span_m"] + 1e-9 >= span_m)
        & (sections["moment_knm"] >= moment)
        & (sections["shear_kn"] >= shear)
        & (sections["depth_m"] + 1e-9 >= span_m / span_depth_ratio)
    ]
    if feasible.empty:
        return None, {"line_load_kn_m": float("nan"), "moment_knm": float("nan"), "shear_kn": float("nan")}
    chosen = feasible.sort_values(["kg_per_m", "beam_variant_id"]).iloc[0]
    return chosen, {
        "line_load_kn_m": float(uls_area_kpa * tributary_m + 1.35 * chosen["kg_per_m"] * G_KN_PER_KG),
        "moment_knm": float((uls_area_kpa * tributary_m + 1.35 * chosen["kg_per_m"] * G_KN_PER_KG) * span_m**2 / 8.0),
        "shear_kn": float((uls_area_kpa * tributary_m + 1.35 * chosen["kg_per_m"] * G_KN_PER_KG) * span_m * 0.63),
    }


def run(repo: Path) -> pd.DataFrame:
    sections = _steel_sections(repo / "inputs/canonical/beam_variants.parquet")
    records: list[dict] = []
    for nominal_span, references in CASES.items():
        ranked = pd.read_csv(repo / f"outputs/full/warneford_{nominal_span}/summary_assemblies_ranked.csv", low_memory=False)
        masses = pd.read_csv(repo / f"outputs/full/warneford_{nominal_span}/summary_assemblies_ranked_mass.csv", low_memory=False)
        for family, structural_class in CLASSES.items():
            row = ranked[ranked["structural_class"].eq(structural_class)].iloc[0]
            mass_row = masses[masses["structural_class"].eq(structural_class)].iloc[0]
            current_width = float(row["column_bay_x_m"])
            current_sec_span = float(row["secondary_beam_span_m"])
            base_trib = float(row["secondary_beam_design_tributary_width_m"])
            base_line = float(row["secondary_beam_design_line_load_kn_m"])
            # The published diagnostic line load includes selected-beam self weight.
            # Remove only that term to obtain the area-load component for a new section.
            selected_kg_m = float(mass_row["secondary_beam_steel_mass_kg"]) / (
                AREA_PER_FLOOR_M2 * float(row["secondary_beam_layout_factor"]) / current_sec_span * FLOORS
            )
            uls_area = max(0.0, (base_line - 1.35 * selected_kg_m * G_KN_PER_KG) / base_trib)
            # The released controls hold the secondary member span at 6.6 m and
            # vary the perpendicular bay width.  The second orientation is a
            # deliberately separate validation hypothesis: labels mean the
            # secondary span and the perpendicular bay remains 6.6 m.
            orientations = (
                ("released_orientation", current_sec_span, current_width),
                ("alternate_label_is_secondary_span", float(nominal_span), 6.6),
            )
            for orientation, sec_span, width in orientations:
                min_lines = max(1, int(-(-width // 2.6)) - 1)
                max_lines = max(min_lines, int(-(-width // 1.5)) - 1)
                for span_depth_ratio, group in [(16.0, "density_only_current_L16"), (12.0, "density_plus_practical_L12")]:
                    for interior_lines in range(min_lines, max_lines + 1):
                        strips = interior_lines + 1
                        actual_spacing = width / strips
                        section, demands = _select_section(
                            sections, span_m=sec_span, uls_area_kpa=uls_area,
                            tributary_m=actual_spacing, span_depth_ratio=span_depth_ratio,
                        )
                        takeoff = secondary_member_takeoff_summary(
                            area_m2=AREA_PER_FLOOR_M2,
                            bay_x_m=width,
                            bay_y_m=sec_span,
                            interior_lines_per_bay=interior_lines,
                        )
                        total_length = float(takeoff["physical_length_m"]) * FLOORS
                        rec = {
                        "experiment_group": group,
                        "span_orientation": orientation,
                        "family": family,
                        "nominal_span_m": float(nominal_span),
                        "secondary_span_m": sec_span,
                        "perpendicular_bay_width_m": width,
                        "interior_lines_per_bay": interior_lines,
                        "supported_strips_per_bay": strips,
                        "actual_strip_width_m": actual_spacing,
                        "total_secondary_length_m": total_length,
                        "physical_segments_per_floor": takeoff["physical_segments"],
                        "normalized_length_m_per_floor": takeoff["normalized_length_m"],
                        "physical_length_m_per_floor": takeoff["physical_length_m"],
                        "uls_area_load_kpa_reconstructed": uls_area,
                        "reference_secondary_steel_mass_kg": references[family],
                        "baseline_secondary_steel_mass_kg": float(mass_row["secondary_beam_steel_mass_kg"]),
                            "construction_stage_status": "not_available_in_catalogue",
                            "explicit_deflection_status": "not_available_in_catalogue",
                            "vibration_status": "not_available_in_catalogue",
                            "ltb_status": "not_available_in_catalogue",
                        }
                        if section is None:
                            rec.update({"selected_section": "", "section_kg_per_m": float("nan"), "secondary_steel_mass_kg": float("nan"), "error_pct": float("nan"), **demands})
                        else:
                            predicted = total_length * float(section["kg_per_m"])
                            rec.update({
                                "selected_section": section["beam_variant_id"],
                                "section_kg_per_m": float(section["kg_per_m"]),
                                "secondary_steel_mass_kg": predicted,
                                "error_pct": 100.0 * (predicted / references[family] - 1.0),
                                **demands,
                            })
                        records.append(rec)
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args.repo).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
