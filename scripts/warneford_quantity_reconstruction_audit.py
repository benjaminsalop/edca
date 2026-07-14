#!/usr/bin/env python3
"""Build Warneford beam/column quantity reconstruction and formula trace tables."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


AREA_PER_FLOOR_M2 = 5690.0
FLOORS = 3.0
STOREY_HEIGHT_M = 3.1

RUN_SHEET = {
    "warneford_6.6": "6.6x6.6",
    "warneford_7.5": "6.6x7.5",
    "warneford_9.0": "6.6x9.0",
}

COMPONENT_TO_LABEL_TOKENS = {
    "primary_beam": ["primary", "beams"],
    "secondary_beam": ["secondary"],
    "column": ["column"],
}

MATERIAL_DENSITY_KG_M3 = {
    "concrete": 2400.0,
    "steel": 7850.0,
    "timber": 500.0,
    "rebar": 7850.0,
}

SELFWEIGHT_REMATCH_GROUPS = [
    ("warneford_6.6", "uk_ub", {"W21", "W22", "W23", "W24"}),
    ("warneford_6.6", "hasslacher|stora_enso", {"W25", "W26", "W27", "W28"}),
    ("warneford_9.0", "hasslacher|stora_enso", {"W73", "W74", "W75", "W76"}),
]


def norm(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def safe_float(value: object) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def selected_summary_row(row: pd.Series, manifest_dir: Path) -> tuple[pd.Series | None, str]:
    run = norm(row["manifest_run"])
    df = pd.read_csv(manifest_dir / run / "summary_assemblies_ranked.csv", low_memory=False)

    for rematch_run, beam_pattern, obs_ids in SELFWEIGHT_REMATCH_GROUPS:
        if run == rematch_run and row["obs_id"] in obs_ids:
            sub = df[
                df["floor_variant"].map(norm).eq("klh_floor_5s_120mm_tl_9")
                & df["beam_variant"].map(norm).str.contains(beam_pattern, na=False, regex=True)
            ]
            if not sub.empty:
                return sub.sort_values("rank_carbon").iloc[0], "rematched_after_selfweight_fix"

    mask = (
        df["floor_variant"].map(norm).eq(norm(row["floor_variant"]))
        & df["beam_variant"].map(norm).eq(norm(row["beam_variant"]))
        & df["secondary_beam_variant"].map(norm).eq(norm(row["secondary_beam_variant"]))
        & df["column_variant"].map(norm).eq(norm(row["column_variant"]))
    )
    sub = df[mask]
    if not sub.empty:
        return sub.iloc[0], f"exact(n={len(sub)})"

    mask = (
        df["floor_variant"].map(norm).eq(norm(row["floor_variant"]))
        & df["beam_variant"].map(norm).eq(norm(row["beam_variant"]))
        & df["secondary_beam_variant"].map(norm).eq(norm(row["secondary_beam_variant"]))
    )
    sub = df[mask]
    if not sub.empty:
        return sub.iloc[0], f"floor_beam_secondary(n={len(sub)})"
    return None, "no_summary_match"


def selected_mass_row(summary: pd.Series, manifest_dir: Path, run: str) -> pd.Series | None:
    path = manifest_dir / run / "summary_assemblies_ranked_mass.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    mask = (
        df["floor_variant"].map(norm).eq(norm(summary.get("floor_variant")))
        & df["beam_variant"].map(norm).eq(norm(summary.get("beam_variant")))
        & df["secondary_beam_variant"].map(norm).eq(norm(summary.get("secondary_beam_variant")))
        & df["column_variant"].map(norm).eq(norm(summary.get("column_variant")))
    )
    sub = df[mask]
    if sub.empty:
        return None
    return sub.iloc[0]


def selected_summary_row_by_mass(row: pd.Series, manifest_dir: Path) -> tuple[pd.Series | None, str]:
    run = norm(row["manifest_run"])
    material = norm(row["material_class"]).lower()
    component = norm(row["component"])
    mcol = mass_column(component, material)
    if not mcol:
        return None, "no_mass_column"
    mass_path = manifest_dir / run / "summary_assemblies_ranked_mass.csv"
    ranked_path = manifest_dir / run / "summary_assemblies_ranked.csv"
    if not mass_path.exists() or not ranked_path.exists():
        return None, "manifest_missing"
    mass_df = pd.read_csv(mass_path, low_memory=False)
    ranked_df = pd.read_csv(ranked_path, low_memory=False)
    if mcol not in mass_df.columns:
        return None, f"mass_column_missing:{mcol}"
    target = safe_float(row.get("after_prediction_t"))
    if target is None:
        return None, "missing_final_prediction"
    floors = safe_float(row.get("normalization_num_floors")) or FLOORS
    candidates = mass_df.copy()
    candidates["_prediction_t"] = candidates[mcol].map(safe_float).fillna(0.0) / floors / 1000.0
    candidates["_abs_delta"] = (candidates["_prediction_t"] - target).abs()
    candidates = candidates.sort_values(["_abs_delta", "rank_carbon" if "rank_carbon" in candidates.columns else "_abs_delta"])
    if candidates.empty or candidates.iloc[0]["_abs_delta"] > max(1e-6, abs(target) * 1e-5):
        return None, "no_mass_match"
    winner = candidates.iloc[0]
    mask = (
        ranked_df["floor_variant"].map(norm).eq(norm(winner.get("floor_variant")))
        & ranked_df["beam_variant"].map(norm).eq(norm(winner.get("beam_variant")))
        & ranked_df["secondary_beam_variant"].map(norm).eq(norm(winner.get("secondary_beam_variant")))
        & ranked_df["column_variant"].map(norm).eq(norm(winner.get("column_variant")))
    )
    sub = ranked_df[mask]
    if sub.empty:
        return None, "mass_match_no_ranked_row"
    return sub.iloc[0], f"mass_backmatch(delta_t={winner['_abs_delta']:.6g})"


def variant_kg_per_m(variant_id: str, material: str, beams: pd.DataFrame, columns: pd.DataFrame, is_column: bool) -> float | None:
    df = columns if is_column else beams
    id_col = "column_variant_id" if is_column else "beam_variant_id"
    sub = df[df[id_col].map(norm).eq(norm(variant_id))]
    if sub.empty:
        return None
    rec = sub.iloc[0]
    density = MATERIAL_DENSITY_KG_M3.get(material)
    if density is None:
        return None
    volume_col = {
        "concrete": "concrete_volume",
        "steel": "steel_volume",
        "timber": "timber_volume",
        "rebar": "rebar_volume",
    }.get(material)
    vol = safe_float(rec.get(volume_col))
    if vol is None or vol <= 0:
        return None
    return vol * density


def mass_column(component: str, material: str) -> str | None:
    if component == "primary_beam":
        return f"primary_beam_{material}_mass_kg"
    if component == "secondary_beam":
        return f"secondary_beam_{material}_mass_kg"
    if component == "column":
        return f"column_{material}_mass_kg"
    return None


def nearest_multiplier(ratio: float | None) -> str:
    if ratio is None or ratio <= 0:
        return ""
    candidates = {
        "2x": 2.0,
        "3x": 3.0,
        "4x": 4.0,
        "floors(3x)": FLOORS,
        "both_plan_directions(2x)": 2.0,
    }
    near = [label for label, target in candidates.items() if abs(ratio - target) / target <= 0.12]
    return ";".join(dict.fromkeys(near))


def candidate_defect(row: dict) -> str:
    ratio = safe_float(row.get("reference_to_modeled_length_ratio"))
    mass_ratio = safe_float(row.get("reference_to_reported_mass_ratio"))
    flags = nearest_multiplier(ratio) or nearest_multiplier(mass_ratio)
    if flags:
        return f"integer/geometric multiplier candidate: {flags}"
    if row.get("component") == "secondary_beam" and ratio and ratio > 2.5:
        return "secondary beam reference implies substantially more total length than live layout"
    if row.get("component") == "column" and mass_ratio and mass_ratio > 2.0:
        return "column reference implies more count/length or heavier schedule than live modeled output"
    return ""


def build_reconstruction(
    final_table: Path,
    calibrated_predictions: Path,
    manifest_dir: Path,
    beams_path: Path,
    columns_path: Path,
) -> pd.DataFrame:
    final = pd.read_csv(final_table, low_memory=False)
    cal = pd.read_csv(calibrated_predictions, low_memory=False) if calibrated_predictions.exists() else None
    beams = pd.read_csv(beams_path, low_memory=False)
    columns = pd.read_csv(columns_path, low_memory=False)

    if cal is not None:
        merged = final.merge(
            cal[[
                "obs_id", "floor_variant", "beam_variant", "secondary_beam_variant",
                "column_variant", "normalization_num_floors", "mass_column_used",
            ]],
            on="obs_id",
            how="left",
        )
    else:
        merged = final.copy()
        if "normalization_num_floors" not in merged.columns:
            merged["normalization_num_floors"] = FLOORS
    warneford = merged[
        merged["case_study"].eq("Warneford")
        & merged["component"].isin(["primary_beam", "secondary_beam", "column"])
    ].copy()

    records = []
    for _, row in warneford.iterrows():
        if {"floor_variant", "beam_variant", "secondary_beam_variant", "column_variant"}.issubset(row.index):
            summary, match_status = selected_summary_row(row, manifest_dir)
        else:
            summary, match_status = selected_summary_row_by_mass(row, manifest_dir)
        if summary is None and "after_prediction_t" in row.index:
            summary, match_status = selected_summary_row_by_mass(row, manifest_dir)
        rec = {
            "obs_id": row["obs_id"],
            "design_option": row["design_option"],
            "component": row["component"],
            "material_class": row["material_class"],
            "manifest_run": row["manifest_run"],
            "ref_mass_t": row["ref_mass_t"],
            "reported_model_mass_t": row["after_prediction_t"],
            "reported_error_pct": row["after_signed_error_pct"],
            "summary_match_status": match_status,
            "normalization_num_floors": row.get("normalization_num_floors"),
        }
        if summary is None:
            rec["candidate_defect"] = "no live summary row matched"
            records.append(rec)
            continue

        span_x = safe_float(summary.get("column_bay_x_m")) or safe_float(summary.get("demand_span_m"))
        span_y = safe_float(summary.get("column_bay_y_m")) or safe_float(summary.get("demand_trib_width_m"))
        bay_area = span_x * span_y if span_x and span_y else None
        rec.update({
            "bay_x_m": span_x,
            "bay_y_m": span_y,
            "bay_area_m2": bay_area,
            "beam_bays_x": summary.get("beam_bays_x"),
            "beam_bays_y": summary.get("beam_bays_y"),
            "column_count_per_floor": summary.get("column_count_per_floor"),
            "column_grid_bays_x": summary.get("column_grid_bays_x"),
            "column_grid_bays_y": summary.get("column_grid_bays_y"),
            "column_schedule": summary.get("column_schedule_by_floor"),
            "selected_primary_beam_variant": summary.get("beam_variant"),
            "selected_secondary_beam_variant": summary.get("secondary_beam_variant"),
            "selected_column_variant": summary.get("column_variant"),
        })

        material = norm(row["material_class"]).lower()
        component = norm(row["component"])
        mcol = mass_column(component, material)
        reported_whole_building_t = None
        mass_summary = selected_mass_row(summary, manifest_dir, norm(row["manifest_run"]))
        if mcol and mass_summary is not None and mcol in mass_summary.index:
            val = safe_float(mass_summary[mcol])
            if val is not None:
                reported_whole_building_t = val / 1000.0
        rec["manifest_component_mass_t_before_floor_normalization"] = reported_whole_building_t

        if component in {"primary_beam", "secondary_beam"}:
            variant = summary["beam_variant"] if component == "primary_beam" else summary["secondary_beam_variant"]
            kg_m = variant_kg_per_m(variant, material, beams, columns, is_column=False)
            layout_factor = safe_float(summary.get("primary_beam_layout_factor" if component == "primary_beam" else "secondary_beam_layout_factor"))
            span = safe_float(summary.get("demand_span_m" if component == "primary_beam" else "secondary_beam_span_m"))
            total_length = layout_factor * span / bay_area * AREA_PER_FLOOR_M2 if layout_factor and span and bay_area else None
            ref_len = row["ref_mass_t"] * 1000.0 / kg_m if kg_m else None
            recon_t = total_length * kg_m / 1000.0 if total_length and kg_m else None
            rec.update({
                "beam_lines_or_layout_factor": layout_factor,
                "segments_or_count_per_bay": summary.get("secondary_beam_count_per_bay") if component == "secondary_beam" else "",
                "span_m": span,
                "floor_count": FLOORS,
                "modeled_total_length_m_per_level": total_length,
                "selected_section_kg_per_m": kg_m,
                "reconstructed_mass_t_per_level": recon_t,
                "reference_implied_total_length_m": ref_len,
                "reference_to_modeled_length_ratio": ref_len / total_length if ref_len and total_length else None,
                "reference_to_reported_mass_ratio": row["ref_mass_t"] / row["after_prediction_t"] if row["after_prediction_t"] else None,
            })
        elif component == "column":
            count = safe_float(summary.get("column_count_per_floor"))
            total_length = count * STOREY_HEIGHT_M if count else None
            pred_t = safe_float(row["after_prediction_t"])
            kg_m = pred_t * 1000.0 / total_length if pred_t and total_length else None
            ref_count = row["ref_mass_t"] * 1000.0 / (kg_m * STOREY_HEIGHT_M) if kg_m else None
            rec.update({
                "column_count": count,
                "storeys": FLOORS,
                "modeled_total_length_m_per_level": total_length,
                "selected_section_kg_per_m": kg_m,
                "reconstructed_mass_t_per_level": pred_t,
                "reference_implied_column_count": ref_count,
                "reference_to_modeled_count_ratio": ref_count / count if ref_count and count else None,
                "reference_to_reported_mass_ratio": row["ref_mass_t"] / pred_t if pred_t else None,
            })
        rec["candidate_defect"] = candidate_defect(rec)
        records.append(rec)
    return pd.DataFrame(records)


def workbook_row_lookup(extracted_rows: Path) -> pd.DataFrame:
    rows = pd.read_csv(extracted_rows, low_memory=False)
    return rows[
        rows["workbook"].eq("Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx")
        & rows["has_weight_pair"].fillna(False).astype(bool)
    ].copy()


def match_workbook_row(obs_row: pd.Series, extracted: pd.DataFrame) -> pd.Series | None:
    sheet = RUN_SHEET.get(norm(obs_row["manifest_run"]))
    sub = extracted[extracted["sheet"].eq(sheet)].copy()
    sub = sub[sub["ref_option_group"].map(norm).eq(norm(obs_row["design_option"]))]
    tokens = COMPONENT_TO_LABEL_TOKENS.get(norm(obs_row["component"]), [])
    if tokens:
        label = sub["component_label"].map(norm).str.lower()
        mask = False
        for token in tokens:
            mask = mask | label.str.contains(token, na=False)
        sub = sub[mask]
    material = norm(obs_row["material_class"]).lower()
    if material in {"steel", "timber", "concrete"}:
        material_mask = sub["component_category"].map(norm).str.lower().isin([material, "wood" if material == "timber" else material])
        if material_mask.any():
            sub = sub[material_mask]
    if sub.empty:
        return None
    return sub.iloc[0]


def referenced_cells(formula: object) -> str:
    if not isinstance(formula, str) or not formula.startswith("="):
        return ""
    refs = re.findall(r"([A-Za-z0-9_ ]+![A-Z]{1,3}\d+)", formula)
    return ";".join(refs)


def build_formula_trace(final_table: Path, calibrated_predictions: Path, extracted_rows: Path, workbook_path: Path) -> pd.DataFrame:
    final = pd.read_csv(final_table, low_memory=False)
    if calibrated_predictions.exists():
        cal = pd.read_csv(calibrated_predictions, low_memory=False)
        merged = final.merge(cal[["obs_id", "manifest_run"]], on="obs_id", how="left", suffixes=("", "_cal"))
    else:
        merged = final.copy()
    extracted = workbook_row_lookup(extracted_rows)
    wb_formula = load_workbook(workbook_path, data_only=False)
    wb_values = load_workbook(workbook_path, data_only=True)

    out = []
    target = merged[
        merged["case_study"].eq("Warneford")
        & merged["component"].isin(["primary_beam", "secondary_beam", "column"])
    ]
    for _, obs in target.iterrows():
        wb_row = match_workbook_row(obs, extracted)
        if wb_row is None:
            out.append({"obs_id": obs["obs_id"], "formula_trace_status": "no_workbook_row_match"})
            continue
        sheet = wb_row["sheet"]
        excel_row = int(wb_row["excel_row"])
        wf = wb_formula[sheet]
        wv = wb_values[sheet]
        formulas = []
        referenced = []
        for col in range(20, 29):  # T:AB, tool total and material buckets
            f = wf.cell(excel_row, col).value
            if f not in (None, ""):
                formulas.append(f"{wf.cell(excel_row, col).coordinate}:{f}")
                refs = referenced_cells(f)
                if refs:
                    referenced.append(refs)
        out.append({
            "obs_id": obs["obs_id"],
            "design_option": obs["design_option"],
            "component": obs["component"],
            "material_class": obs["material_class"],
            "sheet": sheet,
            "excel_row": excel_row,
            "reference_cell": f"{sheet}!C{excel_row}",
            "reference_mass_t": wv[f"C{excel_row}"].value,
            "tool_total_cell": f"{sheet}!T{excel_row}",
            "tool_total_formula": wf[f"T{excel_row}"].value,
            "tool_total_value_t": wv[f"T{excel_row}"].value,
            "tool_3_level_cell": f"{sheet}!U{excel_row}",
            "tool_3_level_formula": wf[f"U{excel_row}"].value,
            "tool_3_level_value_t": wv[f"U{excel_row}"].value,
            "material_bucket_formulas": " | ".join(formulas),
            "referenced_summary_cells": ";".join(referenced),
            "formula_trace_status": "ok",
        })
    return pd.DataFrame(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-table", default="outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery/final_corrected_observation_table.csv")
    parser.add_argument("--calibrated-predictions", default="outputs/calibration_prep/calibrated_predictions.csv")
    parser.add_argument("--manifest-dir", default="outputs/final_runs")
    parser.add_argument("--extracted-rows", default="figures/validation_comparison/extracted_component_rows.csv")
    parser.add_argument("--workbook", default="figures/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx")
    parser.add_argument("--beams", default="inputs/canonical/beam_variants.csv")
    parser.add_argument("--columns", default="inputs/canonical/column_variants.csv")
    parser.add_argument("--out-dir", default="outputs/calibration_prep/final_repair_2026_07_13_zeitz_recovery")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recon = build_reconstruction(
        Path(args.final_table),
        Path(args.calibrated_predictions),
        Path(args.manifest_dir),
        Path(args.beams),
        Path(args.columns),
    )
    recon_path = out_dir / "warneford_beam_column_quantity_reconstruction.csv"
    recon.to_csv(recon_path, index=False)

    trace = build_formula_trace(
        Path(args.final_table),
        Path(args.calibrated_predictions),
        Path(args.extracted_rows),
        Path(args.workbook),
    )
    trace_path = out_dir / "warneford_workbook_formula_trace.csv"
    trace.to_csv(trace_path, index=False)

    print(f"Wrote {len(recon)} reconstruction rows -> {recon_path}")
    print(f"Wrote {len(trace)} formula trace rows -> {trace_path}")
    print("Candidate defects:")
    defects = recon[recon["candidate_defect"].map(norm).ne("")]
    if defects.empty:
        print("  none")
    else:
        print(defects[["obs_id", "component", "design_option", "reported_error_pct", "reference_to_modeled_length_ratio", "reference_to_reported_mass_ratio", "candidate_defect"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
