#!/usr/bin/env python3
"""Concatenates every per-case *_component_reconciliation.csv into the two
master tables requested for the integrated release package:
  - integrated_component_reconciliation.csv (component-level, disaggregated)
  - integrated_observation_results.csv (identical content -- the
    "observation" in this codebase's own terminology IS one reconciled
    component comparison; kept as two file names because both were
    requested as distinct deliverables, not because they differ)

Usage:
    python scripts/observation_mapping/build_integrated_observation_results.py \
        outputs/final_runs_integrated_20260722
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <run root>", file=sys.stderr)
        sys.exit(1)
    out_root = Path(sys.argv[1])
    recon_files = sorted(
        p for p in out_root.glob("**/*component_reconciliation.csv")
        if not p.name.startswith("integrated_")  # exclude this script's own aggregate outputs
    )
    if not recon_files:
        print("FAIL: no *_component_reconciliation.csv files found", file=sys.stderr)
        sys.exit(1)
    combined = pd.concat([pd.read_csv(f) for f in recon_files], ignore_index=True)
    for name in ("integrated_component_reconciliation.csv", "integrated_observation_results.csv"):
        combined.to_csv(out_root / name, index=False)
    print(f"Wrote {len(combined)} rows (from {len(recon_files)} files, "
          f"{combined['case_id'].nunique()} cases) to both integrated_component_reconciliation.csv "
          f"and integrated_observation_results.csv")


if __name__ == "__main__":
    main()
