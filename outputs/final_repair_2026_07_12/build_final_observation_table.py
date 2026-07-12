"""Production extraction pipeline for the EDCA calibration final observation table.

Reads the observation-to-model mapping (case_study/design_option/component -> which
catalogue variants + which mass column represent that reference line item) from the
committed calibrated_predictions.csv, applies the two evidence-based mapping
corrections established in this repair cycle (steel-column material-category fix,
PT-tendon mass-column fix), and extracts fresh predictions from the authoritative
manifest reruns in outputs/final_runs/. Does not hand-edit any prediction value.

Usage:
    PYTHONPATH=. python3 outputs/final_repair_2026_07_12/build_final_observation_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = REPO_ROOT / "outputs" / "final_runs"
MAPPING_SOURCE = REPO_ROOT / "outputs" / "calibration_prep" / "calibrated_predictions.csv"
OUT_PATH = Path(__file__).resolve().parent / "final_corrected_observation_table.csv"

# --- Evidence-based mapping corrections (see audit report for source evidence) ---
# Steel-frame "Columns" observations were tagged column_concrete_mass/concrete in the
# source calibration table; the source reconciliation workbook categorizes them under
# Steel. See outputs/calibration_prep/final_repair_2026_07_12/README.md item 1.
STEEL_COLUMN_MAPPING_FIX = {"W20", "W23", "W48", "W51", "W68", "W71"}

# PT tendon observations: pt_tendon_mass is computed and reaches
# summary_assemblies_ranked_mass.csv as floor_pt_mass_kg / pt_mass_kg, but the
# calibrated_predictions.csv mapping table (produced before that fix existed)
# still records mass_column_used=NaN for these rows. Correct the mapping only —
# no prediction value is hand-set here, it is pulled fresh from the manifest.
PT_TENDON_MAPPING_FIX = {"W13", "W41", "W61", "MK04"}

# Reference-aggregation mismatches: these rows are compared against a duplicated /
# wrong model prediction in the source mapping (same model row mapped to two
# different, non-comparable reference quantities). Documented, not tuned.
NONCOMPARABLE_REFERENCE_AGGREGATION = {"MK05", "KU01"}

# Observations for which the assembly winner shifted after the primary-beam
# self-weight fix (CLT floor self-weight now reaches primary-beam sizing), so the
# exact variant combination recorded in the mapping table no longer exists in the
# fresh manifest. Re-matched by floor_variant + beam-family pattern instead.
CLT_REMATCH_GROUPS = [
    ("warneford_6.6", "klh_floor_5s_120mm_tl_9", "uk_ub", ["W21", "W22", "W23", "W24"]),
    ("warneford_6.6", "klh_floor_5s_120mm_tl_9", "hasslacher|stora_enso", ["W25", "W26", "W27", "W28"]),
    ("warneford_9.0", "klh_floor_5s_120mm_tl_9", "hasslacher|stora_enso", ["W73", "W74", "W75", "W76"]),
]


def _norm(v) -> str:
    return "" if pd.isna(v) else str(v).strip()


def _load_summary(run: str) -> pd.DataFrame:
    path = MANIFEST_DIR / run / "summary_assemblies_ranked_mass.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest output: {path}")
    return pd.read_csv(path)


def build() -> pd.DataFrame:
    mapping = pd.read_csv(MAPPING_SOURCE)
    _cache: dict[str, pd.DataFrame] = {}

    def summary(run: str) -> pd.DataFrame:
        if run not in _cache:
            _cache[run] = _load_summary(run)
        return _cache[run]

    rows = []
    rematch_lookup: dict[str, pd.Series] = {}
    for run, fv, beam_pattern, obs_ids in CLT_REMATCH_GROUPS:
        df = summary(run)
        sub = df[(df["floor_variant"] == fv) & df["beam_variant"].str.contains(beam_pattern, na=False, regex=True)]
        if sub.empty:
            continue
        winner = sub.sort_values("rank_carbon").iloc[0]
        for oid in obs_ids:
            rematch_lookup[oid] = winner

    for _, row in mapping.iterrows():
        obs_id = row["obs_id"]
        rec = dict(row)
        mass_col = row["mass_column_used"]

        if obs_id in STEEL_COLUMN_MAPPING_FIX:
            mass_col = "column_steel_mass_kg"
            rec["edca_field"] = "column_steel_mass"
            rec["material_class"] = "steel"
        elif obs_id in PT_TENDON_MAPPING_FIX:
            mass_col = "floor_pt_mass_kg"

        if obs_id in NONCOMPARABLE_REFERENCE_AGGREGATION:
            rec.update(
                final_prediction_t=np.nan,
                final_signed_error_pct=np.nan,
                final_abs_error_pct=np.nan,
                extraction_status="excluded_reference_aggregation_mismatch",
            )
            rows.append(rec)
            continue

        if pd.isna(mass_col):
            rec.update(
                final_prediction_t=np.nan,
                final_signed_error_pct=np.nan,
                final_abs_error_pct=np.nan,
                extraction_status="model_output_missing",
            )
            rows.append(rec)
            continue

        manifest_run = row["manifest_run"]
        if obs_id in rematch_lookup:
            match = rematch_lookup[obs_id]
        else:
            df = summary(manifest_run)
            mask = (
                df["floor_variant"].map(_norm).eq(_norm(row["floor_variant"]))
                & df["beam_variant"].map(_norm).eq(_norm(row["beam_variant"]))
                & df["secondary_beam_variant"].map(_norm).eq(_norm(row["secondary_beam_variant"]))
                & df["column_variant"].map(_norm).eq(_norm(row["column_variant"]))
            )
            sub = df[mask]
            if sub.empty:
                mask2 = (
                    df["floor_variant"].map(_norm).eq(_norm(row["floor_variant"]))
                    & df["beam_variant"].map(_norm).eq(_norm(row["beam_variant"]))
                    & df["secondary_beam_variant"].map(_norm).eq(_norm(row["secondary_beam_variant"]))
                )
                sub = df[mask2]
            if sub.empty:
                rec.update(
                    final_prediction_t=np.nan,
                    final_signed_error_pct=np.nan,
                    final_abs_error_pct=np.nan,
                    extraction_status="NO_ASSEMBLY_MATCH",
                )
                rows.append(rec)
                continue
            match = sub.iloc[0]

        if mass_col not in match.index:
            rec.update(
                final_prediction_t=np.nan,
                final_signed_error_pct=np.nan,
                final_abs_error_pct=np.nan,
                extraction_status="MASS_COLUMN_NOT_IN_MANIFEST",
            )
            rows.append(rec)
            continue

        val_kg = match[mass_col]
        n_floors = row.get("normalization_num_floors")
        n_floors = float(n_floors) if pd.notna(n_floors) and float(n_floors) > 0 else 1.0
        pred_t = (val_kg / n_floors) / 1000.0
        ref_t = row["ref_mass_t"]
        if pd.isna(ref_t) or ref_t == 0 or pd.isna(pred_t):
            signed, absp = np.nan, np.nan
        else:
            signed = (pred_t - ref_t) / ref_t * 100.0
            absp = abs(signed)
        rec.update(
            final_prediction_t=pred_t,
            final_signed_error_pct=signed,
            final_abs_error_pct=absp,
            extraction_status="ok",
        )
        rows.append(rec)

    out = pd.DataFrame(rows)

    def classify(r: pd.Series) -> str:
        oid = r["obs_id"]
        if r["extraction_status"] == "excluded_reference_aggregation_mismatch":
            return "reference_aggregation_mismatch"
        if r["extraction_status"] in ("model_output_missing",):
            return "model_output_missing"
        if r["extraction_status"] in ("NO_ASSEMBLY_MATCH", "MASS_COLUMN_NOT_IN_MANIFEST"):
            return "extraction_error"
        if oid in STEEL_COLUMN_MAPPING_FIX:
            return "corrected_mapping_fixed"
        if oid in {"W27", "W75"}:
            return "catalogue_gap_open"
        if oid in {"W19", "W22", "W26", "W47", "W50", "W67", "W70", "W74"}:
            return "unexplained_open"
        if r["calibration_status"] == "holdout":
            return "holdout_untouched"
        if pd.notna(r["final_abs_error_pct"]):
            within = -20 <= r["final_signed_error_pct"] <= 10
            return "in_band" if within else "out_of_band_open"
        return "other"

    out["corrected_status_category"] = out.apply(classify, axis=1)
    out["numerically_in_band"] = (
        out["final_signed_error_pct"].notna()
        & (out["final_signed_error_pct"] >= -20)
        & (out["final_signed_error_pct"] <= 10)
    )
    return out


def main() -> int:
    if not MANIFEST_DIR.exists():
        print(f"ERROR: manifest directory not found: {MANIFEST_DIR}", file=sys.stderr)
        return 1
    out = build()
    keep = [
        "obs_id", "case_study", "design_option", "component", "edca_field", "material_class",
        "ref_mass_t", "signed_error_pct", "final_prediction_t", "final_signed_error_pct",
        "final_abs_error_pct", "corrected_status_category", "numerically_in_band",
        "extraction_status", "calibration_status", "manifest_run",
    ]
    out = out.rename(columns={"signed_error_pct": "before_signed_error_pct"})
    out[[c if c != "signed_error_pct" else "before_signed_error_pct" for c in keep]].to_csv(OUT_PATH, index=False)

    n = len(out)
    comparable = out[out["final_abs_error_pct"].notna()]
    classified_in_band = (out["corrected_status_category"] == "in_band").sum()
    numeric_in_band = out["numerically_in_band"].sum()

    print(f"Total observations: {n}")
    print(f"Comparable: {len(comparable)}")
    print(out["corrected_status_category"].value_counts().to_string())
    print(f"\nClassified in_band (category): {classified_in_band}")
    print(f"Numerically within -20/+10 (any status): {numeric_in_band}")
    diff = set(out.loc[out["numerically_in_band"], "obs_id"]) - set(
        out.loc[out["corrected_status_category"] == "in_band", "obs_id"]
    )
    print(f"Numerically in-band but not classified in_band: {sorted(diff)}")
    if len(comparable):
        print(f"\nMAE: {comparable['final_abs_error_pct'].mean():.2f}%")
        print(f"Median abs error: {comparable['final_abs_error_pct'].median():.2f}%")
    print(f"\nWrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
