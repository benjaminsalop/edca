#!/usr/bin/env python3
"""Deterministically consolidate per-control verified validation outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED = {"observation_id", "reference_quantity", "prediction_quantity", "mapping_status", "emission_status"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.runs_root.glob("*/industry_calibration.csv"))
    if not files:
        raise ValueError(f"No per-control industry_calibration.csv files beneath {args.runs_root}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        missing = REQUIRED - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if not frame["mapping_status"].eq("Verified").all() or not frame["emission_status"].eq("emitted_verified").all():
            raise ValueError(f"{path}: contains non-verified validation rows")
        frame["source_prediction_file"] = str(path)
        frames.append(frame)
    if not frames:
        raise ValueError("No verified observations to consolidate; manual crosswalk review is still required")
    result = pd.concat(frames, ignore_index=True)
    if result["observation_id"].duplicated().any():
        duplicates = result.loc[result["observation_id"].duplicated(keep=False), "observation_id"].tolist()
        raise ValueError(f"Duplicate observation IDs across controls: {duplicates}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"Wrote {len(result)} verified observations to {args.out}")


if __name__ == "__main__":
    main()
