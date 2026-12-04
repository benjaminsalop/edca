#!/usr/bin/env python3
"""Post-process a definitive EDCA validation population without fitting it.

The input must contain observations, reference quantities and analytical EDCA
quantities. Historical mappings may be supplied as the previous baseline, but
are never silently treated as the corrected population.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CANONICAL_ALIASES = {
    "observation_id": ["observation_id", "obs_id", "id"],
    "source": ["author_group", "author", "reference_source", "source", "paper_id"],
    "project_case": ["case_id", "case", "case_study", "project_name", "project"],
    "system_family": ["system_family", "system_typology", "structural_system", "design"],
    "component": ["component", "component_scope"],
    "material": ["material", "material_category", "material_family"],
    "reference_quantity": ["reference_quantity", "raw_reference_mass", "reference_mass"],
    "edca_analytical_quantity": [
        "edca_analytical_quantity", "unadjusted_edca_quantity", "mapped_comparison_mass", "edca_quantity"
    ],
    "included_in_metrics": ["include_in_metrics", "included_in_metrics", "inclusion_status"],
    "exclusion_reason": ["exclusion_reason", "comparison_boundary_note", "unresolved_uncertainty"],
    "code_family": ["code_family", "code_standard", "jurisdiction"],
    "span_m": ["span_m", "span", "bay_span_m", "design_span_m"],
    "storey_count": ["storey_count", "level_count", "num_floors", "building_height_storeys"],
    "units": ["units", "unit"],
}


def _first_column(frame: pd.DataFrame, aliases: list[str]) -> str | None:
    lookup = {str(column).strip().casefold(): column for column in frame.columns}
    for alias in aliases:
        if alias.casefold() in lookup:
            return lookup[alias.casefold()]
    return None


def canonicalize(frame: pd.DataFrame, *, require_reference: bool = True) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for canonical, aliases in CANONICAL_ALIASES.items():
        source = _first_column(frame, aliases)
        out[canonical] = frame[source] if source is not None else pd.NA
    for column in frame.columns:
        if column not in out.columns:
            out[column] = frame[column]
    required = ["observation_id", "edca_analytical_quantity"]
    if require_reference:
        required.append("reference_quantity")
    missing = [column for column in required if out[column].isna().all()]
    if missing:
        raise ValueError(f"Input lacks required canonical fields: {missing}. Available columns: {list(frame.columns)}")
    out["reference_quantity"] = pd.to_numeric(out["reference_quantity"], errors="coerce")
    out["edca_analytical_quantity"] = pd.to_numeric(out["edca_analytical_quantity"], errors="coerce")
    return out


def _as_bool(value: object) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes", "y", "included", "primary"}


def classify_boundary(row: pd.Series) -> tuple[str, str]:
    reference = row["reference_quantity"]
    prediction = row["edca_analytical_quantity"]
    text = " | ".join(
        str(row.get(column, "")) for column in (
            "exclusion_reason", "required_mapping", "known_inclusions", "known_exclusions",
            "unresolved_uncertainty", "total_scope", "reference_scope", "tool_scope",
            "acceptance_status", "observation_status",
        )
    ).casefold()
    if not np.isfinite(reference) or not np.isfinite(prediction) or reference <= 0:
        return "Not comparable", "missing, non-numeric, or non-positive reference/prediction quantity"
    if any(token in text for token in ("not comparable", "incompatible", "not reported", "outside scope")):
        return "Not comparable", "recorded scope/method incompatibility"
    if any(token in text for token in ("derived total", "derived_consistency", "diagnostic", "out_of_band", "consistency check")):
        return "Diagnostic only", "derived, diagnostic, or out-of-band comparison"
    include = _as_bool(row.get("included_in_metrics", False))
    scope_flags = ("below-grade", "secondary", "connection", "topping", "screed", "gross", "net", "storey", "scope")
    if include and not any(flag in text for flag in scope_flags):
        return "Primary validation", "included record with no recorded scope adjustment"
    if include:
        return "Valid with stated scope adjustment", "included record retains a documented boundary adjustment"
    return "Diagnostic only", "not included in headline metrics; retained for traceability"


def add_errors(frame: pd.DataFrame, min_reference_for_percent: float) -> pd.DataFrame:
    out = frame.copy()
    out["signed_error_quantity"] = out["edca_analytical_quantity"] - out["reference_quantity"]
    out["absolute_error_quantity"] = out["signed_error_quantity"].abs()
    out["percent_metric_eligible"] = out["reference_quantity"].abs() >= min_reference_for_percent
    out["signed_error_pct"] = np.where(
        out["percent_metric_eligible"],
        100.0 * out["signed_error_quantity"] / out["reference_quantity"],
        np.nan,
    )
    out["absolute_percentage_error"] = out["signed_error_pct"].abs()
    out["boundary_classification"], out["boundary_explanation"] = zip(
        *(classify_boundary(row) for _, row in out.iterrows())
    )
    out["headline_included"] = out["boundary_classification"].eq("Primary validation")
    return out


def _metric_row(label: str, frame: pd.DataFrame) -> dict[str, object]:
    usable = frame.dropna(subset=["reference_quantity", "edca_analytical_quantity"])
    pct = usable[usable["percent_metric_eligible"]]
    if usable.empty:
        return {"group": label, "n": 0}
    total_reference = usable["reference_quantity"].abs().sum()
    return {
        "group": label,
        "n": len(usable),
        "n_percent_metric": len(pct),
        "mae_absolute_quantity": usable["absolute_error_quantity"].mean(),
        "median_absolute_quantity": usable["absolute_error_quantity"].median(),
        "signed_mean_error_quantity": usable["signed_error_quantity"].mean(),
        "signed_median_error_quantity": usable["signed_error_quantity"].median(),
        "rmse_quantity": float(np.sqrt(np.mean(np.square(usable["signed_error_quantity"])))),
        "weighted_absolute_error_quantity": usable["absolute_error_quantity"].sum(),
        "weighted_absolute_percentage_error": (
            100.0 * usable["absolute_error_quantity"].sum() / total_reference if total_reference > 0 else np.nan
        ),
        "mae_percentage_error": pct["absolute_percentage_error"].mean() if not pct.empty else np.nan,
        "median_absolute_percentage_error": pct["absolute_percentage_error"].median() if not pct.empty else np.nan,
        "signed_mean_error_pct": pct["signed_error_pct"].mean() if not pct.empty else np.nan,
        "signed_median_error_pct": pct["signed_error_pct"].median() if not pct.empty else np.nan,
        **{f"within_{threshold}_pct": (pct["absolute_percentage_error"] <= threshold).mean() if not pct.empty else np.nan
           for threshold in (10, 20, 30, 50)},
    }


def metrics_by(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        for value, group in frame.groupby(column, dropna=False):
            row = _metric_row(str(value), group)
            row["dimension"] = column
            rows.append(row)
    return pd.DataFrame(rows)


POPULATION_FILTERS = {
    "A_primary_validation": lambda frame: frame["boundary_classification"].eq("Primary validation"),
    "B_primary_plus_valid_scope_adjustment": lambda frame: frame["boundary_classification"].isin(
        ["Primary validation", "Valid with stated scope adjustment"]
    ),
    "C_diagnostic_only": lambda frame: frame["boundary_classification"].eq("Diagnostic only"),
    "D_all_technically_mapped": lambda frame: frame["boundary_classification"].isin(
        ["Primary validation", "Valid with stated scope adjustment", "Diagnostic only"]
    ),
}


def metrics_by_population(frame: pd.DataFrame, columns: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return overall and subgroup metrics without mixing comparison boundaries.

    The four requested reporting populations are deliberately emitted side by
    side.  This is reporting-only: it neither changes an observation's
    classification nor fits any numerical correction.
    """
    overall_rows: list[dict[str, object]] = []
    subgroup_rows: list[pd.DataFrame] = []
    for population, selector in POPULATION_FILTERS.items():
        selected = frame[selector(frame)].copy()
        overall_rows.append({"population": population, **_metric_row("overall", selected)})
        groups = metrics_by(selected, columns)
        if not groups.empty:
            groups.insert(0, "population", population)
            groups["small_n_flag"] = groups["n"].lt(5)
            subgroup_rows.append(groups)
    return pd.DataFrame(overall_rows), (
        pd.concat(subgroup_rows, ignore_index=True) if subgroup_rows else pd.DataFrame()
    )


def add_bands(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["span_band_m"] = pd.cut(
        pd.to_numeric(out["span_m"], errors="coerce"),
        bins=[-np.inf, 4, 6, 8, 10, 12, np.inf],
        labels=["≤4", "4–6", "6–8", "8–10", "10–12", ">12"],
    ).astype("string")
    out["storey_band"] = pd.cut(
        pd.to_numeric(out["storey_count"], errors="coerce"),
        bins=[-np.inf, 3, 6, 12, 20, np.inf],
        labels=["≤3", "4–6", "7–12", "13–20", ">20"],
    ).astype("string")
    return out


def diagnostics(frame: pd.DataFrame, out: Path) -> None:
    scored = frame[frame["headline_included"]].copy()
    scored.nlargest(50, "absolute_error_quantity").to_csv(out / "largest_absolute_errors.csv", index=False)
    scored.nlargest(50, "absolute_percentage_error").to_csv(out / "largest_percentage_errors.csv", index=False)
    metrics_by(scored, ["component"]).to_csv(out / "systematic_signed_bias_by_component.csv", index=False)
    metrics_by(scored, ["system_family"]).to_csv(out / "systematic_signed_bias_by_system.csv", index=False)
    metrics_by(scored, ["source"]).to_csv(out / "cross_source_consistency.csv", index=False)
    agreement_keys = ["component", "material", "system_family"]
    rows = []
    for keys, group in scored.groupby(agreement_keys, dropna=False):
        signs = set(np.sign(group["signed_error_quantity"]).astype(int)) - {0}
        rows.append({
            **dict(zip(agreement_keys, keys)),
            "n_observations": len(group),
            "n_independent_sources": group["source"].nunique(dropna=True),
            "signs": ",".join(map(str, sorted(signs))),
            "mean_signed_error_quantity": group["signed_error_quantity"].mean(),
            "classification": (
                "cross-source directional agreement" if len(signs) == 1 and group["source"].nunique() >= 2
                else "cross-source sign disagreement" if len(signs) > 1 and group["source"].nunique() >= 2
                else "insufficient independent-source coverage"
            ),
        })
    table = pd.DataFrame(rows)
    table[table["classification"].eq("cross-source directional agreement")].to_csv(
        out / "cross_source_directional_agreement.csv", index=False
    )
    table[table["classification"].eq("cross-source sign disagreement")].to_csv(
        out / "cross_source_sign_disagreement.csv", index=False
    )


def prepost(previous: pd.DataFrame, current: pd.DataFrame, out: Path, threshold: float) -> None:
    old = add_errors(canonicalize(previous), threshold).rename(columns={
        "edca_analytical_quantity": "old_prediction",
        "signed_error_quantity": "old_signed_error_quantity",
        "absolute_error_quantity": "old_absolute_error_quantity",
    })
    new = current.rename(columns={
        "edca_analytical_quantity": "new_prediction",
        "signed_error_quantity": "new_signed_error_quantity",
        "absolute_error_quantity": "new_absolute_error_quantity",
    })
    columns = ["observation_id", "old_prediction", "old_signed_error_quantity", "old_absolute_error_quantity"]
    merged = new.merge(old[columns], on="observation_id", how="inner", validate="one_to_one")
    merged["prediction_delta"] = merged["new_prediction"] - merged["old_prediction"]
    merged["change_in_absolute_error"] = merged["new_absolute_error_quantity"] - merged["old_absolute_error_quantity"]
    if "correction_tags" not in merged.columns:
        merged["correction_tags"] = "unattributed: inspect model trace; no residual-based attribution"
    merged.to_csv(out / "prepost_observation_comparison.csv", index=False)
    metrics_by(merged, ["correction_tags", "component", "system_family"]).to_csv(
        out / "prepost_change_by_traceable_correction.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--current", type=Path, help="Definitive combined corrected validation CSV.")
    input_group.add_argument("--reference", type=Path,
                             help="Definitive reference/mapping CSV; requires --predictions with observation_id.")
    parser.add_argument("--predictions", type=Path, default=None,
                        help="Corrected EDCA prediction CSV joined to --reference by observation_id.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=None, help="Frozen earlier analytical baseline, optional.")
    parser.add_argument("--boundary-only", action="store_true",
                        help="Write immutable register and comparison-boundary audit only; do not calculate metrics.")
    parser.add_argument("--min-reference-for-percent", type=float, default=1.0,
                        help="Reference-quantity threshold below which percentage metrics are suppressed (input units).")
    args = parser.parse_args()
    if args.min_reference_for_percent <= 0:
        raise ValueError("--min-reference-for-percent must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.reference is not None:
        if args.predictions is None:
            raise ValueError("--reference requires --predictions; both files must contain stable observation_id values")
        reference = canonicalize(pd.read_csv(args.reference))
        predictions = canonicalize(pd.read_csv(args.predictions), require_reference=False)
        if reference["observation_id"].duplicated().any() or predictions["observation_id"].duplicated().any():
            raise ValueError("Separate reference/prediction inputs require unique observation_id values on both sides")
        raw = reference.drop(columns=["edca_analytical_quantity"], errors="ignore").merge(
            predictions[["observation_id", "edca_analytical_quantity"]],
            on="observation_id", how="left", validate="one_to_one",
        )
        current_input = f"reference={args.reference.resolve()}; predictions={args.predictions.resolve()}"
    else:
        if args.predictions is not None:
            raise ValueError("--predictions is only valid with --reference")
        raw = pd.read_csv(args.current)
        current_input = str(args.current.resolve())
    current = add_bands(add_errors(canonicalize(raw), args.min_reference_for_percent))
    current.to_csv(out / "immutable_observation_register.csv", index=False)
    boundary_columns = [
        "observation_id", "source", "project_case", "system_family", "component", "material",
        "reference_quantity", "edca_analytical_quantity", "units", "boundary_classification",
        "boundary_explanation", "headline_included", "exclusion_reason", "required_mapping",
        "known_inclusions", "known_exclusions", "unresolved_uncertainty", "total_scope",
        "reference_scope", "tool_scope", "acceptance_status", "observation_status",
    ]
    current[[column for column in boundary_columns if column in current.columns]].to_csv(
        out / "validation_boundary_audit.csv", index=False
    )
    if args.boundary_only:
        (out / "run_manifest.json").write_text(json.dumps({
            "current_input": current_input,
            "mode": "boundary_only",
            "calibration": "No fitting, correction factors, optimisation, or headline metrics performed.",
        }, indent=2) + "\n")
        return
    headline = current[current["headline_included"]].copy()
    pd.DataFrame([_metric_row("overall_primary_validation", headline)]).to_csv(out / "metrics_overall.csv", index=False)
    metric_dimensions = [
        "source", "project_case", "system_family", "component", "material", "code_family", "span_band_m", "storey_band"
    ]
    metrics_by(headline, metric_dimensions).to_csv(out / "metrics_by_dimension.csv", index=False)
    population_overall, population_dimensions = metrics_by_population(current, metric_dimensions)
    population_overall.to_csv(out / "metrics_by_population.csv", index=False)
    population_dimensions.to_csv(out / "metrics_by_population_dimension.csv", index=False)
    diagnostics(current, out)
    if args.previous is not None:
        prepost(pd.read_csv(args.previous), current, out, args.min_reference_for_percent)
    (out / "run_manifest.json").write_text(json.dumps({
        "current_input": current_input,
        "previous_input": str(args.previous.resolve()) if args.previous else None,
        "min_reference_for_percent": args.min_reference_for_percent,
        "headline_policy": "Primary validation only; A-D population metrics are emitted separately and questionable records remain in validation_boundary_audit.csv.",
        "calibration": "No fitting, correction factors, or optimisation performed.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
