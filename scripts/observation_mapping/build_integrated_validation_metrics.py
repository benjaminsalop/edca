#!/usr/bin/env python3
"""Aggregates every per-case component-reconciliation CSV in a run root into
integrated_validation_metrics.csv: in-band count/%, MAE, median absolute
error, and signed bias, overall and broken out by case study.

Only rows with a real signed_error_pct (i.e. acceptance_status in
{in_band, out_of_band}) are included in the numeric metrics -- unknown-
boundary and no-reference-value rows are excluded from MAE/bias (they have
no error value at all), but their COUNT is reported separately so the
denominator used for in-band % is transparent.

Usage:
    python scripts/observation_mapping/build_integrated_validation_metrics.py \
        outputs/final_runs_integrated_20260722
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def _case_family(case_id: str) -> str:
    base = case_id.split("/")[0].split("_")[0]
    return {
        "Warneford": "Warneford", "UCSB": "UCSB", "MKA": "MKA",
        "Hawkins": "Hawkins", "Kumar": "Kumar", "Zeitz": "Zeitz",
    }.get(base, base)


def _metrics_row(label: str, df: pd.DataFrame) -> dict:
    scored = df[df["acceptance_status"].isin(["in_band", "out_of_band"])].copy()
    n_scored = len(scored)
    n_in_band = int((scored["acceptance_status"] == "in_band").sum())
    n_unknown_or_no_ref = int((~df["acceptance_status"].isin(["in_band", "out_of_band"])).sum())
    errs = scored["signed_error_pct"].astype(float)
    return {
        "group": label,
        "n_scored_components": n_scored,
        "n_in_band": n_in_band,
        "in_band_pct": round(100.0 * n_in_band / n_scored, 1) if n_scored else None,
        "n_unknown_boundary_or_no_reference": n_unknown_or_no_ref,
        "mae_pct": round(errs.abs().mean(), 2) if n_scored else None,
        "median_abs_error_pct": round(errs.abs().median(), 2) if n_scored else None,
        "signed_bias_pct": round(errs.mean(), 2) if n_scored else None,
    }


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <run root containing *_component_reconciliation.csv files>", file=sys.stderr)
        sys.exit(1)
    out_root = Path(sys.argv[1])
    recon_files = sorted(
        p for p in out_root.glob("**/*component_reconciliation.csv")
        if not p.name.startswith("integrated_")  # exclude this script's own aggregate outputs
    )
    if not recon_files:
        print("FAIL: no *_component_reconciliation.csv files found", file=sys.stderr)
        sys.exit(1)

    frames = [pd.read_csv(f) for f in recon_files]
    combined = pd.concat(frames, ignore_index=True)
    combined["case_family"] = combined["case_id"].astype(str).apply(_case_family)

    rows = [_metrics_row("OVERALL", combined)]
    for fam, sub in combined.groupby("case_family"):
        rows.append(_metrics_row(fam, sub))
    for cid, sub in combined.groupby("case_id"):
        rows.append(_metrics_row(f"case:{cid}", sub))

    out_df = pd.DataFrame(rows)
    out_path = out_root / "integrated_validation_metrics.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows (from {len(recon_files)} reconciliation files, "
          f"{len(combined)} total component comparisons) to {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
