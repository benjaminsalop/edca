#!/usr/bin/env python3
"""Production extraction pipeline: build the final corrected observation table
from fresh manifest outputs. This is the only supported way to regenerate
outputs/calibration_prep/final_repair_*/final_corrected_observation_table.csv
-- do not hand-edit that CSV.

Reads:
  - outputs/calibration_prep/calibrated_predictions.csv (obs_id -> case_study,
    design_option, component, edca_field, material_class, ref_mass_t,
    manifest_run, floor_variant/beam_variant/secondary_beam_variant/
    column_variant, normalization_num_floors, calibration_status,
    signed_error_pct as "before")
  - outputs/final_runs/<manifest_run>/summary_assemblies_ranked_mass.csv
    for each manifest_run referenced above
  - figures/validation_comparison/extracted_component_rows_used_for_charts.csv
    for Zeitz mass observations, because Zeitz is a validation/reference
    extraction case and is not represented in calibrated_predictions.csv.

Writes:
  - <out>/final_corrected_observation_table.csv
  - prints the full metrics breakdown to stdout
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY_MIN_ERROR_PCT = -20.0
PRIMARY_MAX_ERROR_PCT = 10.0

# Confirmed, source-evidenced corrections (see final_repair README for evidence).
STEEL_COLUMN_MAPPING_OBS = {"W20", "W23", "W48", "W51", "W68", "W71"}
TIMBER_COLUMN_CATALOGUE_GAP_OBS = {"W27", "W75"}
SECONDARY_BEAM_UNEXPLAINED_OBS = {"W19", "W22", "W26", "W47", "W50", "W67", "W70", "W74"}
REFERENCE_AGGREGATION_MISMATCH_OBS = {"MK05", "KU01"}
ZEITZ_REFERENCE_SOURCE = Path("figures/validation_comparison/extracted_component_rows_used_for_charts.csv")
ZEITZ_MANIFEST_RUN = "zeitz"
EXPLICIT_ZERO_OBSERVATION_REASONS: dict[str, str] = {}
# Rows whose winning assembly changed after the primary-beam self-weight fix
# (CLT floor systems); must be re-matched by floor_variant + beam material
# family rather than the stale exact beam_variant recorded pre-fix.
SELFWEIGHT_REMATCH_GROUPS = [
    ("warneford_6.6", "uk_ub", {"W21", "W22", "W23", "W24"}),
    ("warneford_6.6", "hasslacher|stora_enso", {"W25", "W26", "W27", "W28"}),
    ("warneford_9.0", "hasslacher|stora_enso", {"W73", "W74", "W75", "W76"}),
]


def norm(v) -> str:
    return "" if pd.isna(v) else str(v).strip()


def mass_column_for(row: pd.Series) -> str | None:
    """Return the corrected mass_column_used, applying confirmed mapping fixes."""
    obs_id = row["obs_id"]
    if obs_id in STEEL_COLUMN_MAPPING_OBS:
        return "column_steel_mass_kg"
    if row["component"] == "pt_tendon":
        return "floor_pt_mass_kg"
    mass_col = row.get("mass_column_used")
    return None if pd.isna(mass_col) else str(mass_col)


def load_summary_cache(manifest_dir: Path):
    cache: dict[str, pd.DataFrame] = {}

    def _load(run: str) -> pd.DataFrame | None:
        if run not in cache:
            path = manifest_dir / run / "summary_assemblies_ranked_mass.csv"
            cache[run] = pd.read_csv(path, low_memory=False) if path.exists() else None
        return cache[run]

    return _load


def match_assembly(df: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    mask = (
        df["floor_variant"].map(norm).eq(norm(row["floor_variant"]))
        & df["beam_variant"].map(norm).eq(norm(row["beam_variant"]))
        & df["secondary_beam_variant"].map(norm).eq(norm(row["secondary_beam_variant"]))
        & df["column_variant"].map(norm).eq(norm(row["column_variant"]))
    )
    sub = df[mask]
    if not sub.empty:
        return sub
    mask2 = (
        df["floor_variant"].map(norm).eq(norm(row["floor_variant"]))
        & df["beam_variant"].map(norm).eq(norm(row["beam_variant"]))
        & df["secondary_beam_variant"].map(norm).eq(norm(row["secondary_beam_variant"]))
    )
    return df[mask2]


def classify(row: pd.Series) -> str:
    obs_id = row["obs_id"]
    if obs_id in REFERENCE_AGGREGATION_MISMATCH_OBS:
        return "reference_aggregation_mismatch"
    if row["match_status"] == "model_output_missing":
        return "model_output_missing"
    if obs_id in STEEL_COLUMN_MAPPING_OBS:
        return "corrected_mapping_fixed"
    if obs_id in TIMBER_COLUMN_CATALOGUE_GAP_OBS:
        return "catalogue_gap_open"
    if obs_id in SECONDARY_BEAM_UNEXPLAINED_OBS:
        return "unexplained_open"
    if row["calibration_status"] == "holdout":
        return "holdout_untouched"
    if pd.notna(row["after_abs_error_pct"]):
        within = PRIMARY_MIN_ERROR_PCT <= row["after_signed_error_pct"] <= PRIMARY_MAX_ERROR_PCT
        return "in_band" if within else "out_of_band_open"
    return "other"


def zeitz_material_class(component_category: str) -> str:
    mapped = {
        "concrete": "concrete",
        "steel": "steel",
        "post tensioning": "post_tensioned_concrete",
        "wood": "timber",
    }
    return mapped.get(norm(component_category).lower(), norm(component_category).lower())


def zeitz_observation_rows(zeitz_reference_path: Path, manifest_dir: Path) -> list[dict]:
    """Recover source-backed Zeitz validation mass observations.

    Zeitz has a successful manifest but its comparable mass rows originate in
    the validation-comparison extraction workbook rather than in
    calibrated_predictions.csv. Treat those mapped rows as generated
    observations so the case cannot disappear from final metrics.
    """
    manifest_path = manifest_dir / ZEITZ_MANIFEST_RUN / "summary_assemblies_ranked_mass.csv"
    if not manifest_path.exists() or not zeitz_reference_path.exists():
        return []

    src = pd.read_csv(zeitz_reference_path, low_memory=False)
    zeitz = src[
        src["case_study"].map(norm).str.contains("Zeitz", case=False, na=False)
        & src["has_weight_pair"].fillna(False).astype(bool)
        & src["use_in_component_charts"].fillna(False).astype(bool)
    ].copy()
    if zeitz.empty:
        return []

    zeitz = zeitz.sort_values(["ref_option_group", "component_category"]).reset_index(drop=True)
    records = []
    for idx, row in zeitz.iterrows():
        pred_t = row["tool_weight_t"]
        ref_t = row["ref_weight_t"]
        signed = np.nan if pd.isna(ref_t) or ref_t == 0 else (pred_t - ref_t) / ref_t * 100.0
        records.append({
            "obs_id": f"Z{idx + 1:02d}",
            "case_study": "Zeitz",
            "design_option": row["ref_option_group"],
            "component": "typology_total",
            "edca_field": "total_material_mass",
            "material_class": zeitz_material_class(row["component_category"]),
            "ref_mass_t": ref_t,
            "before_signed_error_pct": row.get("raw_pct_error_weight_t", signed),
            "after_prediction_t": pred_t,
            "after_signed_error_pct": signed,
            "after_abs_error_pct": abs(signed) if pd.notna(signed) else np.nan,
            "match_status": "ok(zeitz_validation_reference_extraction)",
            "calibration_status": "validation_only",
            "manifest_run": ZEITZ_MANIFEST_RUN,
        })
    return records


def assert_no_silent_mapped_case_drop(
    out: pd.DataFrame,
    manifest_dir: Path,
    zeitz_reference_path: Path,
) -> None:
    """Guard against successful mapped validation cases producing no rows."""
    manifest_path = manifest_dir / ZEITZ_MANIFEST_RUN / "summary_assemblies_ranked_mass.csv"
    if not manifest_path.exists() or not zeitz_reference_path.exists():
        return

    src = pd.read_csv(zeitz_reference_path, low_memory=False)
    has_mapped_zeitz = (
        src["case_study"].map(norm).str.contains("Zeitz", case=False, na=False)
        & src["has_weight_pair"].fillna(False).astype(bool)
        & src["use_in_component_charts"].fillna(False).astype(bool)
    ).any()
    has_output_rows = out["case_study"].map(norm).eq("Zeitz").any()
    if has_mapped_zeitz and not has_output_rows and "Zeitz" not in EXPLICIT_ZERO_OBSERVATION_REASONS:
        raise RuntimeError(
            "Zeitz has a successful manifest and mapped reference mass rows, "
            "but the final observation table contains zero Zeitz observations."
        )


def build(
    predictions_path: Path,
    manifest_dir: Path,
    zeitz_reference_path: Path = ZEITZ_REFERENCE_SOURCE,
) -> pd.DataFrame:
    obs = pd.read_csv(predictions_path, low_memory=False)
    get_summary = load_summary_cache(manifest_dir)

    # Pre-resolve the self-weight rematch winners once per group.
    rematch_rows: dict[str, pd.Series] = {}
    for run, beam_pattern, obs_ids in SELFWEIGHT_REMATCH_GROUPS:
        df = get_summary(run)
        if df is None:
            continue
        sub = df[
            (df["floor_variant"] == "klh_floor_5s_120mm_tl_9")
            & df["beam_variant"].map(norm).str.contains(beam_pattern, na=False, regex=True)
        ]
        if sub.empty:
            continue
        winner = sub.sort_values("rank_carbon").iloc[0]
        for oid in obs_ids:
            rematch_rows[oid] = winner

    records = []
    for _, row in obs.iterrows():
        obs_id = row["obs_id"]
        run = row["manifest_run"]
        mass_col = mass_column_for(row)
        rec = {
            "obs_id": obs_id,
            "case_study": row["case_study"],
            "design_option": row["design_option"],
            "component": row["component"],
            "edca_field": "column_steel_mass" if obs_id in STEEL_COLUMN_MAPPING_OBS else row["edca_field"],
            "material_class": "steel" if obs_id in STEEL_COLUMN_MAPPING_OBS else row["material_class"],
            "ref_mass_t": row["ref_mass_t"],
            "before_signed_error_pct": row["signed_error_pct"],
            "calibration_status": row["calibration_status"],
            "manifest_run": run,
        }

        if mass_col is None:
            rec.update(after_prediction_t=np.nan, after_signed_error_pct=np.nan,
                       after_abs_error_pct=np.nan, match_status="model_output_missing")
            records.append(rec)
            continue

        if obs_id in REFERENCE_AGGREGATION_MISMATCH_OBS:
            rec.update(after_prediction_t=np.nan, after_signed_error_pct=np.nan,
                       after_abs_error_pct=np.nan, match_status="excluded_reference_aggregation_mismatch")
            records.append(rec)
            continue

        if obs_id in rematch_rows:
            sub_row = rematch_rows[obs_id]
            match_status_label = "ok(rematched_after_selfweight_fix)"
        else:
            df = get_summary(run)
            if df is None:
                rec.update(after_prediction_t=np.nan, after_signed_error_pct=np.nan,
                           after_abs_error_pct=np.nan, match_status="MANIFEST_MISSING")
                records.append(rec)
                continue
            sub = match_assembly(df, row)
            if sub.empty or mass_col not in sub.columns:
                rec.update(after_prediction_t=np.nan, after_signed_error_pct=np.nan,
                           after_abs_error_pct=np.nan, match_status="NO_ASSEMBLY_MATCH")
                records.append(rec)
                continue
            sub_row = sub.iloc[0]
            match_status_label = f"ok(n={len(sub)})"

        val_kg = sub_row[mass_col]
        n_floors = row.get("normalization_num_floors")
        n_floors = float(n_floors) if pd.notna(n_floors) and float(n_floors) > 0 else 1.0
        pred_t = (val_kg / n_floors) / 1000.0
        ref_t = row["ref_mass_t"]
        if pd.isna(ref_t) or ref_t == 0:
            signed = np.nan
            absp = np.nan
        else:
            signed = (pred_t - ref_t) / ref_t * 100.0
            absp = abs(signed)
        rec.update(after_prediction_t=pred_t, after_signed_error_pct=signed,
                   after_abs_error_pct=absp, match_status=match_status_label)
        records.append(rec)

    out = pd.DataFrame(records)
    zeitz_rows = zeitz_observation_rows(zeitz_reference_path, manifest_dir)
    if zeitz_rows:
        out = pd.concat([out, pd.DataFrame(zeitz_rows)], ignore_index=True)
    out["corrected_status_category"] = out.apply(classify, axis=1)
    assert_no_silent_mapped_case_drop(out, manifest_dir, zeitz_reference_path)
    return out


def print_metrics(out: pd.DataFrame) -> None:
    n_total = len(out)
    comparable = out[out["after_abs_error_pct"].notna()].copy()
    comparable["within_band"] = (
        (comparable["after_signed_error_pct"] >= PRIMARY_MIN_ERROR_PCT)
        & (comparable["after_signed_error_pct"] <= PRIMARY_MAX_ERROR_PCT)
    )
    comparable["within_10"] = comparable["after_abs_error_pct"] <= 10.0

    n_calib = (out["calibration_status"] == "calibration") & out["after_abs_error_pct"].notna()
    n_valid = (out["calibration_status"] == "validation_only") & out["after_abs_error_pct"].notna()
    n_hold = (out["calibration_status"] == "holdout") & out["after_abs_error_pct"].notna()

    print(f"Total observations: {n_total}")
    print(f"Numerically comparable: {len(comparable)}")
    print(f"  calibration comparable: {int(n_calib.sum())}")
    print(f"  validation comparable:  {int(n_valid.sum())}")
    print(f"  holdout comparable:     {int(n_hold.sum())}")
    print(f"model_output_missing: {(out['match_status']=='model_output_missing').sum()}")
    print(f"reference_aggregation_mismatch (non-comparable): {(out['match_status']=='excluded_reference_aggregation_mismatch').sum()}")
    print(f"MAE: {comparable['after_abs_error_pct'].mean():.2f}%")
    print(f"Median abs error: {comparable['after_abs_error_pct'].median():.2f}%")
    print(f"Numerically within -20/+10: {int(comparable['within_band'].sum())} ({comparable['within_band'].mean()*100:.1f}%)")
    print(f"Explicitly classified in_band: {int((out['corrected_status_category']=='in_band').sum())}")
    print(f"Within +/-10% (secondary): {int(comparable['within_10'].sum())} ({comparable['within_10'].mean()*100:.1f}%)")

    numeric_in_band_ids = set(comparable.loc[comparable["within_band"], "obs_id"])
    classified_in_band_ids = set(out.loc[out["corrected_status_category"] == "in_band", "obs_id"])
    delta = numeric_in_band_ids - classified_in_band_ids
    if delta:
        print(f"Numerically in-band but not classified in_band (held out or reclassified): {sorted(delta)}")
        for oid in sorted(delta):
            r = out[out.obs_id == oid].iloc[0]
            print(f"  {oid}: category={r['corrected_status_category']}, "
                  f"after_signed_error_pct={r['after_signed_error_pct']:.2f}%, "
                  f"calibration_status={r['calibration_status']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", default="outputs/calibration_prep/calibrated_predictions.csv")
    ap.add_argument("--manifest-dir", default="outputs/final_runs")
    ap.add_argument("--zeitz-reference", default=str(ZEITZ_REFERENCE_SOURCE))
    ap.add_argument("--out", default="outputs/calibration_prep/final_repair_2026_07_12/final_corrected_observation_table.csv")
    args = ap.parse_args()

    out_df = build(Path(args.predictions), Path(args.manifest_dir), Path(args.zeitz_reference))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # match_status column ordering expected by the audit tool
    cols = [
        "obs_id", "case_study", "design_option", "component", "edca_field", "material_class",
        "ref_mass_t", "before_signed_error_pct", "after_prediction_t", "after_signed_error_pct",
        "after_abs_error_pct", "corrected_status_category", "match_status", "calibration_status",
        "manifest_run",
    ]
    out_df = out_df[cols]
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows -> {out_path}")
    print_metrics(out_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
