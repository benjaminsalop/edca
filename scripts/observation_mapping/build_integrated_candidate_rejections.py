#!/usr/bin/env python3
"""Builds integrated_candidate_rejections.csv: for every completed case, the
distribution of diag_rejection_reason (and pass_overall) across every
candidate row in each component's candidates_<component>.csv, so that
"why was X rejected" is a queryable table rather than requiring a fresh
read of each case's raw component CSVs.

Usage:
    python scripts/observation_mapping/build_integrated_candidate_rejections.py \
        outputs/final_runs_integrated_20260722
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_COMPONENTS = ["floor", "beam", "column", "lateral"]


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <run_final_manifests out-root>", file=sys.stderr)
        sys.exit(1)
    out_root = Path(sys.argv[1])
    rows = []
    for case_dir in sorted(out_root.iterdir()):
        if not case_dir.is_dir():
            continue
        for component in _COMPONENTS:
            candidates_path = case_dir / "components" / component / f"candidates_{component}.csv"
            if not candidates_path.exists():
                continue
            df = pd.read_csv(candidates_path, low_memory=False)
            if "diag_rejection_reason" not in df.columns:
                continue
            reason_col = df["diag_rejection_reason"].fillna("").astype(str)
            reason_col = reason_col.where(reason_col != "", "selected_or_passed")
            counts = reason_col.value_counts()
            total = len(df)
            for reason, count in counts.items():
                rows.append({
                    "case_id": case_dir.name, "component": component,
                    "rejection_reason": reason, "row_count": int(count),
                    "pct_of_component_candidates": round(100.0 * count / total, 2) if total else None,
                    "total_candidates_this_component": total,
                })

    if not rows:
        print("FAIL: no candidates_<component>.csv files with diag_rejection_reason found", file=sys.stderr)
        sys.exit(1)

    out_df = pd.DataFrame(rows)
    out_path = out_root / "integrated_candidate_rejections.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows (from {out_df['case_id'].nunique()} cases) to {out_path}")


if __name__ == "__main__":
    main()
