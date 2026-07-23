#!/usr/bin/env python3
"""Builds integrated_selected_assemblies.csv: one row per (case, structural_class)
across all completed cases in a run_final_manifests.py output root, listing the
selected floor/beam/column/lateral family+variant and total embodied carbon.

This is a plain extraction of summary_assemblies_ranked_mass.csv's own PER_ROW
output (one row per structural_class already) -- no new selection logic, just
concatenation across cases with a case_id column added, restricted to columns
useful for a manifest-style review.

Usage:
    python scripts/observation_mapping/build_integrated_selected_assemblies.py \
        outputs/final_runs_integrated_20260722
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_COLUMNS = [
    "case_id", "assembly_id", "structural_class", "assembly_family",
    "floor_family", "floor_variant", "beam_family", "beam_variant",
    "secondary_beam_family", "secondary_beam_variant",
    "column_family", "column_variant", "lateral_family", "lateral_variant",
    "total_embodied_carbon_per_m2",
]


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <run_final_manifests out-root>", file=sys.stderr)
        sys.exit(1)
    out_root = Path(sys.argv[1])
    frames = []
    for case_dir in sorted(out_root.iterdir()):
        summary = case_dir / "summary_assemblies_ranked_mass.csv"
        if not case_dir.is_dir() or not summary.exists():
            continue
        df = pd.read_csv(summary, low_memory=False)
        df = df.copy()
        df["case_id"] = case_dir.name
        cols = [c for c in _COLUMNS if c in df.columns]
        frames.append(df[cols])

    if not frames:
        print("FAIL: no completed cases found (no summary_assemblies_ranked_mass.csv under any subdirectory)", file=sys.stderr)
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)
    out_path = out_root / "integrated_selected_assemblies.csv"
    combined.to_csv(out_path, index=False)
    print(f"Wrote {len(combined)} rows from {len(frames)} completed cases to {out_path}")


if __name__ == "__main__":
    main()
