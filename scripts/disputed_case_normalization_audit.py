#!/usr/bin/env python3
"""Build normalization/aggregation evidence for MKA, Kumar, and UCSB rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


CASE_CONTROL = {
    "MKA": "setup/control_files/control_file_mka.yaml",
    "Kumar": "setup/control_files/control_file_kumar.yaml",
    "UCSB": "setup/control_files/control_file_ucsb.yaml",
}

FT2_TO_M2 = 0.09290304


def norm(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def safe_float(value: object) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def control_geometry(path: Path) -> dict[str, float | str]:
    data = yaml.safe_load(path.read_text()) or {}
    floor_plate = data.get("FLOOR_PLATE") or {}
    area_per_floor = safe_float(floor_plate.get("area_per_floor"))
    floors = safe_float(data.get("NUM_FLOORS")) or 1.0
    unit = norm(data.get("UNIT")).lower()
    area_m2 = area_per_floor * FT2_TO_M2 if area_per_floor and unit == "imperial" else area_per_floor
    return {
        "control_path": str(path),
        "unit": unit,
        "area_per_floor_source_units": area_per_floor,
        "area_per_floor_m2": area_m2,
        "floor_count": floors,
        "total_area_m2": area_m2 * floors if area_m2 else None,
    }


def matching_manifest_rows(manifest_dir: Path, run: str, prediction_t: float | None, material_hint: str) -> tuple[str, str]:
    if prediction_t is None:
        return "", ""
    path = manifest_dir / run / "summary_assemblies_ranked_mass.csv"
    if not path.exists():
        return "", "manifest_missing"
    df = pd.read_csv(path, low_memory=False)
    mass_cols = [c for c in df.columns if c.endswith("_mass_kg") and material_hint in c]
    matches = []
    for col in mass_cols:
        pred = df[col].map(safe_float).fillna(0.0) / 1000.0
        close = df[(pred - prediction_t).abs() <= max(1e-6, abs(prediction_t) * 1e-5)]
        for _, row in close.iterrows():
            matches.append(f"{col}@rank_carbon={row.get('rank_carbon', '')}")
    return ";".join(matches[:10]), "ok" if matches else "no_manifest_value_match"


def duplicate_mapping_note(group: pd.DataFrame, row: pd.Series) -> str:
    pred = safe_float(row.get("after_prediction_t"))
    if pred is None:
        return ""
    same = group[group["after_prediction_t"].map(safe_float).sub(pred).abs() <= max(1e-6, abs(pred) * 1e-8)]
    same = same[same["obs_id"].ne(row["obs_id"])]
    if same.empty:
        return ""
    return "same prediction as " + ",".join(same["obs_id"].astype(str))


def aggregation_note(row: pd.Series, included_components: str, duplicate_note: str) -> str:
    status = norm(row.get("corrected_status_category"))
    match = norm(row.get("match_status"))
    component = norm(row.get("component"))
    edca_field = norm(row.get("edca_field"))
    if status == "reference_aggregation_mismatch":
        return "classified non-comparable: reference aggregation does not match available model component"
    if status == "model_output_missing" or match == "model_output_missing":
        return "model output missing for requested component"
    if duplicate_note:
        return "duplicate prediction mapping within design option"
    if component == "other_structural" or edca_field == "other_structural_mass":
        return "other_structural bucket has no single live production component"
    return ""


def build(final_table: Path, manifest_dir: Path) -> pd.DataFrame:
    final = pd.read_csv(final_table, low_memory=False)
    target = final[final["case_study"].isin(CASE_CONTROL)].copy()
    geometries = {case: control_geometry(Path(path)) for case, path in CASE_CONTROL.items()}
    records = []
    for (case, design), group in target.groupby(["case_study", "design_option"], dropna=False):
        geom = geometries[case]
        ref_total = group["ref_mass_t"].map(safe_float).dropna().sum()
        model_total = group["after_prediction_t"].map(safe_float).dropna().sum()
        included_components = ";".join(
            f"{r.obs_id}:{r.component}/{r.edca_field}"
            for r in group.itertuples()
        )
        for _, row in group.iterrows():
            pred = safe_float(row.get("after_prediction_t"))
            ref = safe_float(row.get("ref_mass_t"))
            duplicate_note = duplicate_mapping_note(group, row)
            material_hint = {
                "concrete": "concrete",
                "rebar": "rebar",
                "timber": "timber",
                "steel_pt": "pt",
                "mixed": "mass",
            }.get(norm(row.get("material_class")).lower(), "mass")
            manifest_matches, manifest_match_status = matching_manifest_rows(
                manifest_dir,
                norm(row["manifest_run"]),
                pred,
                material_hint,
            )
            records.append({
                "obs_id": row["obs_id"],
                "case_study": case,
                "design_option": design,
                "component": row["component"],
                "edca_field": row["edca_field"],
                "material_class": row["material_class"],
                "status": row["corrected_status_category"],
                "match_status": row["match_status"],
                "reference_row_mass_t": ref,
                "model_row_mass_t": pred,
                "row_error_pct": row["after_signed_error_pct"],
                "reference_design_total_mass_t": ref_total,
                "model_design_total_mass_t_non_null": model_total,
                "reference_area_m2": geom["total_area_m2"],
                "reference_floors": geom["floor_count"],
                "model_area_m2": geom["total_area_m2"],
                "model_floors": geom["floor_count"],
                "reference_row_kg_m2": ref * 1000.0 / geom["total_area_m2"] if ref and geom["total_area_m2"] else None,
                "model_row_kg_m2": pred * 1000.0 / geom["total_area_m2"] if pred and geom["total_area_m2"] else None,
                "reference_design_total_kg_m2": ref_total * 1000.0 / geom["total_area_m2"] if geom["total_area_m2"] else None,
                "model_design_total_kg_m2_non_null": model_total * 1000.0 / geom["total_area_m2"] if geom["total_area_m2"] else None,
                "included_components_same_design": included_components,
                "duplicate_prediction_mapping": duplicate_note,
                "manifest_value_matches": manifest_matches,
                "manifest_match_status": manifest_match_status,
                "aggregation_or_normalization_issue": aggregation_note(row, included_components, duplicate_note),
                "control_path": geom["control_path"],
            })
    return pd.DataFrame(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-table", default="outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv")
    parser.add_argument("--manifest-dir", default="outputs/final_runs")
    parser.add_argument("--out", default="outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/disputed_case_normalization_audit.csv")
    args = parser.parse_args()

    out = build(Path(args.final_table), Path(args.manifest_dir))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} disputed-case rows -> {out_path}")
    issues = out[out["aggregation_or_normalization_issue"].map(norm).ne("")]
    if issues.empty:
        print("No aggregation/normalization issues flagged.")
    else:
        print(issues[[
            "obs_id", "case_study", "component", "status", "reference_row_mass_t",
            "model_row_mass_t", "duplicate_prediction_mapping",
            "aggregation_or_normalization_issue",
        ]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
