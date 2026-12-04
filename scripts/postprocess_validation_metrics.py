#!/usr/bin/env python3
"""Compute preregistered validation coverage and A/B accuracy metrics."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def metric_frame(data: pd.DataFrame) -> dict[str, float]:
    error = data["prediction_quantity"] - data["reference_quantity"]
    ape = error.abs() / data["reference_quantity"].abs() * 100.0
    return {
        "n": len(data), "mae": error.abs().mean(), "median_ape_pct": ape.median(),
        "signed_bias": error.mean(),
        "within_10_pct": (ape <= 10).mean(), "within_20_pct": (ape <= 20).mean(),
        "within_30_pct": (ape <= 30).mean(), "within_50_pct": (ape <= 50).mean(),
    }


def balanced(data: pd.DataFrame, cluster: str) -> dict[str, float]:
    # Equal cluster weight: first calculate each cluster's metric, then mean.
    rows = [metric_frame(group) for _, group in data.groupby(cluster, dropna=False)]
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict() if rows else {"n": 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    register = pd.read_csv(args.register, dtype=str, keep_default_na=False)
    predictions = pd.read_csv(args.predictions, dtype=str, keep_default_na=False)
    if predictions.observation_id.duplicated().any():
        raise ValueError("prediction observation_id values must be unique")
    joined = register.merge(predictions, on="observation_id", how="left", suffixes=("", "_prediction"), validate="one_to_one")
    coverage = joined.comparability_grade.value_counts().reindex(["A", "B", "C", "D"], fill_value=0).to_dict()
    comparable = joined.comparability_grade.isin(["A", "B"])
    attempted = joined.prediction_quantity.notna()
    accuracy = joined[comparable & attempted].copy()
    if accuracy.empty:
        raise ValueError("No deterministic A/B prediction rows; metrics intentionally not calculated")
    for name in ("reference_quantity", "prediction_quantity"):
        accuracy[name] = pd.to_numeric(accuracy[name], errors="raise")
    output = {
        "coverage": {"reference_observations": len(joined), "grade_counts": coverage,
                     "comparable_counterpart_fraction": float((comparable & attempted).mean())},
        "accuracy_m1_observation_weighted": metric_frame(accuracy),
        "accuracy_m2_design_case_balanced": balanced(accuracy, "design_case_cluster_id"),
        "accuracy_m3_source_balanced": balanced(accuracy, "source_cluster_id"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(output).to_json(args.out, indent=2)
    print(f"Wrote preregistered metrics: {args.out}")


if __name__ == "__main__":
    main()
