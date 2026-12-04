#!/usr/bin/env python3
"""
Generate thesis-oriented EDCA visualizations from a full per-span output folder.

Expected repository layout, when run from the EDCA project root:

    outputs/edca_run/2m/systems_Office_EC/summary_ranked_all_2.csv
    outputs/edca_run/2m/systems_Office_EC/summary_lowest_per_type_2.csv
    outputs/edca_run/2m/case_Office_EC/components/floor/takeoff_floor_per_variant_2.csv
    outputs/edca_run/2m/case_Office_EC/components/beam/candidates_beam_2.csv
    outputs/edca_run/2m/case_Office_EC/components/column/candidates_column_2.csv
    ...
    outputs/edca_run/20m/systems_Office_EC/summary_ranked_all_20.csv

The loader is intentionally forgiving. For each span it searches both `2m/` and `2/`,
prefers the newer nested `systems_Office_EC` and `case_Office_EC/components/...`
locations, and accepts either suffixed filenames like `summary_ranked_all_2.csv` or
unsuffixed filenames like `summary_ranked_all.csv`.

Run:
    python edca_thesis_extra_plots_nested_paths_v2.py

Or specify paths:
    python edca_thesis_extra_plots_nested_paths_v2.py \
        --root outputs/edca_run \
        --out figures/thesis_extra_plots

Dependencies:
    pip install pandas numpy matplotlib

What this script creates:
    01_floor_type_frontier.png
    02_feasibility_envelope.png
    02b_feasible_types_heatmap.png
    03_carbon_penalty_by_family.png
    03b_carbon_penalty_heatmap.png
    04_material_substitution_spread.png
    04b_material_variant_count_by_span.png
    05_a1a5_winner_stage_breakdown.png
    05b_winner_component_breakdown_from_takeoffs.png
    06_mass_vs_carbon_by_span.png
    07_cost_carbon_pareto_selected_spans.png
    07b_cost_carbon_pareto_all_spans.png
    08_dominated_options_by_span.png
    09_winner_material_recipe_selected_spans.png

It also writes combined CSVs used to make the plots, which are often useful for checking
numbers before putting a figure in a report or presentation.
"""

from __future__ import annotations

import argparse
import math
import re
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Pandas may warn that DataFrames are fragmented after many derived columns are added.
# That warning is harmless for these one-off plotting scripts, so silence it.
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)


SPAN_RANGE = range(2, 21)
DEFAULT_ROOT = Path("outputs/edca_run")
DEFAULT_OUT = Path("figures/thesis_extra_plots")

CSV_STEMS = [
    "summary_ranked_all",
    "summary_lowest_overall",
    "summary_lowest_per_type",
    "candidates_beam",
    "candidates_column",
    "span_sweep_audit",
    "takeoff_floor_per_variant",
    "takeoff_beam_per_variant",
    "takeoff_column_per_variant",
]

# Preferred subfolders for each CSV type, relative to each span folder.
# This reflects the newer EDCA output structure shown in VS Code:
#   outputs/edca_run/3m/systems_Office_EC/summary_ranked_all_3.csv
#   outputs/edca_run/3m/case_Office_EC/components/beam/candidates_beam_3.csv
#   outputs/edca_run/3m/case_Office_EC/components/beam/takeoff_beam_per_variant_3.csv
# The loader also supports the older flat layout.
STEM_SUBDIRS = {
    "summary_ranked_all": ["systems_Office_EC", "", "case_Office_EC/systems_Office_EC"],
    "summary_lowest_overall": ["systems_Office_EC", "", "case_Office_EC/systems_Office_EC"],
    "summary_lowest_per_type": ["systems_Office_EC", "", "case_Office_EC/systems_Office_EC"],
    "span_sweep_audit": ["", "systems_Office_EC", "case_Office_EC"],
    "candidates_beam": ["case_Office_EC/components/beam", "components/beam", "", "systems_Office_EC"],
    "candidates_column": ["case_Office_EC/components/column", "components/column", "", "systems_Office_EC"],
    "takeoff_beam_per_variant": ["case_Office_EC/components/beam", "components/beam", "", "systems_Office_EC"],
    "takeoff_column_per_variant": ["case_Office_EC/components/column", "components/column", "", "systems_Office_EC"],
    "takeoff_floor_per_variant": ["case_Office_EC/components/floor", "components/floor", "", "systems_Office_EC"],
}

MATERIAL_VOLUME_COLS = [
    "concrete_volume", "screed_volume", "steel_volume", "structural_steel_volume",
    "rebar_volume", "pt_volume", "timber_volume", "fireproofing_volume",
    "concrete_volume_per_m2", "screed_volume_per_m2", "structural_steel_volume_per_m2",
    "rebar_volume_per_m2", "pt_volume_per_m2", "timber_volume_per_m2",
]

# In a geometry-sweep assembly summary the ``total_*`` fields are already the
# total contribution of every component.  Use those first; summing individual
# floor/beam/column fields as well would double-count the system mass.
TOTAL_MASS_COLS = [
    "total_concrete_mass_per_m2", "total_structural_steel_mass_per_m2",
    "total_rebar_mass_per_m2", "total_pt_mass_per_m2",
    "total_timber_mass_per_m2", "total_screed_mass_per_m2",
]
MATERIAL_MASS_COLS = [
    "structural_steel_mass_per_m2", "rebar_mass_per_m2", "pt_mass_per_m2", "timber_mass_per_m2",
]

CARBON_CANDIDATES = [
    "carbon_total_per_m2", "carbon_per_m2", "carbon_total_kgCO2", "total_embodied_carbon_per_m2",
    "carbon_total_per_m2__Office_EC", "carbon_total_kgCO2__Office_EC",
]

FAMILY_KEYWORDS = [
    "CLT", "Composite", "Hollowcore", "PT", "Post", "Two", "Waffle", "Flat", "Precast", "Timber", "Steel", "Concrete",
]

SELECTED_SPANS = [6, 8, 10, 12, 16, 20]


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def slugify(text: str) -> str:
    text = str(text).strip().lower().replace("+", " plus ")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:100] or "untitled"


def savefig(path: Path, dpi: int = 240) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def setup_axes(title: str, xlabel: str, ylabel: str, grid_axis: str = "y") -> None:
    ax = plt.gca()
    ax.set_title(title, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis=grid_axis, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def first_existing_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "pass", "passed"])


def strip_case_suffixes(df: pd.DataFrame) -> pd.DataFrame:
    """Simplify columns like carbon_total_per_m2__Office_EC -> carbon_total_per_m2."""
    rename = {}
    for col in df.columns:
        new = re.sub(r"__[^_]+(?:_[^_]+)*$", "", col) if "__" in col else col
        # Keep source columns unique if a stripped version already exists.
        if new != col and new not in df.columns and new not in rename.values():
            rename[col] = new
    if rename:
        df = df.rename(columns=rename)
    return df


def get_span_dirs(root: Path, span: int) -> list[Path]:
    """Return possible span folders. Supports both `3m/` and `3/`."""
    # Keep the explicit span folders first. Do not include `root` as a normal
    # span directory because recursive fallback below could accidentally grab
    # the wrong span's file from the whole run tree.
    return [root / f"{span}m", root / str(span)]


def filename_patterns(stem: str, span: int) -> list[str]:
    """Likely filenames for a CSV stem at a given span."""
    patterns = [
        f"{stem}_{span}.csv",          # summary_ranked_all_3.csv
        f"{stem}_{span}m.csv",         # summary_ranked_all_3m.csv
        f"{stem}_{span:.0f}.csv",      # summary_ranked_all_3.csv, explicit format
        f"{stem}_{span:.2f}m.csv",     # rare: summary_ranked_all_3.00m.csv
        f"{stem}.csv",                 # summary_ranked_all.csv
    ]
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(patterns))


def find_span_file(root: Path, span: int, stem: str) -> Path | None:
    """Find one CSV for one stem/span, preferring the intended subfolder.

    Handles all of these layouts:
      outputs/edca_run/3m/systems_Office_EC/summary_ranked_all_3.csv
      outputs/edca_run/3m/systems_Office_EC/summary_ranked_all.csv
      outputs/edca_run/3m/case_Office_EC/components/beam/candidates_beam_3.csv
      outputs/edca_run/3m/components/beam/candidates_beam.csv
      outputs/edca_run/3/summary_ranked_all_3.csv

    If none of the preferred locations work, it falls back to a recursive search
    inside the span folder only.
    """
    patterns = filename_patterns(stem, span)
    subdirs = STEM_SUBDIRS.get(stem, [""])

    for span_folder in get_span_dirs(root, span):
        if not span_folder.exists():
            continue

        # 1) Preferred locations.
        for subdir in subdirs:
            folder = span_folder / subdir if subdir else span_folder
            for pattern in patterns:
                path = folder / pattern
                if path.exists():
                    return path

        # 2) Recursive fallback within this specific span folder.
        # Sort by path length so the closest match usually wins, but keep
        # preferred semantic paths above through step 1.
        for pattern in patterns:
            matches = sorted(span_folder.rglob(pattern), key=lambda p: (len(p.parts), str(p)))
            if matches:
                return matches[0]

        # 3) Special system-candidate file names, e.g.
        # candidates_Office_EC_span_3.00m_3.csv or candidates_Office_EC_span_3.00m.csv.
        if stem == "summary_ranked_all":
            matches = sorted(span_folder.rglob(f"candidates_*span_{span:.2f}m*.csv"), key=lambda p: (len(p.parts), str(p)))
            if matches:
                return matches[0]

    return None


def load_span_series(root: Path, stem: str, spans: Iterable[int], height: float | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    seen_paths: set[Path] = set()
    requested = list(spans)
    # Modern geometry sweeps are point folders, not legacy ``4m/`` folders.
    modern_points: dict[int, list[tuple[float, Path]]] = {}
    for point in root.glob("span_*__height_*"):
        match = re.fullmatch(r"span_(\d+(?:\.\d+)?)m__height_(\d+(?:\.\d+)?)m", point.name)
        if match and float(match.group(1)).is_integer():
            modern_points.setdefault(int(float(match.group(1))), []).append((float(match.group(2)), point))
    available_heights = sorted({h for values in modern_points.values() for h, _point in values})
    selected_height = None
    if available_heights:
        selected_height = float(np.median(available_heights)) if height is None else min(available_heights, key=lambda h: abs(h - height))

    for span in requested:
        modern_path = None
        if selected_height is not None:
            point = next((p for h, p in modern_points.get(span, []) if np.isclose(h, selected_height)), None)
            if point:
                modern_locations = {
                    # The compact assembly summary has the same span-level
                    # ranking metrics as summary_ranked_all without loading
                    # the large raw variant export for every sweep point.
                    "summary_ranked_all": point / "summary_assemblies_ranked.csv",
                    # ``systems_Assembly_EC/summary_lowest_*`` is a floor
                    # component catalogue, not an assembled-building result.
                    # It produced misleading "thesis" charts (and zero-carbon
                    # winners) when used beside the geometry sweep.  Derive
                    # all assembly comparisons from the compact ranked
                    # assembly table instead.
                    "summary_lowest_overall": point / "summary_assemblies_ranked.csv",
                    "summary_lowest_per_type": point / "summary_assemblies_ranked.csv",
                }
                modern_path = modern_locations.get(stem)
                if modern_path is not None and not modern_path.exists():
                    modern_path = None
        path = modern_path or find_span_file(root, span, stem)
        if path is None or path in seen_paths:
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"[warn] Could not read {path}: {exc}")
            continue
        df = strip_case_suffixes(df)
        df["span_m"] = span
        df["source_file"] = str(path)
        if selected_height is not None:
            df["height_m"] = selected_height
        frames.append(df)
        seen_paths.add(path)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def add_standard_metrics(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    carbon_col = first_existing_col(df, CARBON_CANDIDATES)
    if carbon_col:
        df["plot_carbon"] = pd.to_numeric(df[carbon_col], errors="coerce")
    else:
        df["plot_carbon"] = np.nan

    # Prefer per-m2 mass columns when available; otherwise use quantity columns as a relative proxy.
    mass_cols = [c for c in TOTAL_MASS_COLS if c in df.columns]
    if not mass_cols:
        mass_cols = [c for c in MATERIAL_MASS_COLS if c in df.columns]
    if mass_cols:
        df["plot_mass"] = df[mass_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    else:
        vol_cols = [c for c in MATERIAL_VOLUME_COLS if c in df.columns]
        df["plot_mass"] = df[vol_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) if vol_cols else np.nan

    if "system_family" not in df.columns:
        fam_col = first_existing_col(df, ["system_family", "assembly_family", "floor_type", "typology", "type"])
        if fam_col:
            df["system_family"] = df[fam_col]
        else:
            df["system_family"] = "Unknown"

    if "system_variant" not in df.columns:
        variant_col = first_existing_col(df, ["floor_variant_id", "beam_variant_id", "column_variant_id", "assembly_family"])
        df["system_variant"] = df[variant_col] if variant_col else "Unknown"

    return df


def choose_label_col(df: pd.DataFrame, candidates: Sequence[str]) -> str:
    col = first_existing_col(df, candidates)
    return col if col else "system_family"


def top_categories_by_coverage(df: pd.DataFrame, category_col: str, n: int = 8) -> list[str]:
    if df.empty or category_col not in df.columns:
        return []
    counts = df.dropna(subset=[category_col]).groupby(category_col)["span_m"].nunique().sort_values(ascending=False)
    return list(counts.head(n).index)


def plot_lines_by_category(
    df: pd.DataFrame,
    category_col: str,
    y_col: str,
    path: Path,
    title: str,
    ylabel: str,
    max_categories: int = 8,
    agg: str = "min",
) -> None:
    if df.empty or category_col not in df.columns or y_col not in df.columns:
        print(f"[skip] {path.name}: missing {category_col} or {y_col}")
        return
    data = df.dropna(subset=["span_m", category_col, y_col]).copy()
    if data.empty:
        print(f"[skip] {path.name}: no data")
        return
    if agg == "median":
        grouped = data.groupby(["span_m", category_col], as_index=False)[y_col].median()
    else:
        grouped = data.groupby(["span_m", category_col], as_index=False)[y_col].min()
    cats = top_categories_by_coverage(grouped, category_col, max_categories)
    if not cats:
        print(f"[skip] {path.name}: no categories")
        return

    plt.figure(figsize=(10, 6))
    for cat in cats:
        sub = grouped[grouped[category_col] == cat].sort_values("span_m")
        plt.plot(sub["span_m"], sub[y_col], marker="o", linewidth=2, label=str(cat))
    setup_axes(title, "Span (m)", ylabel)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(fontsize=8, frameon=False, ncol=1, loc="best")
    savefig(path)


def plot_heatmap(pivot: pd.DataFrame, path: Path, title: str, cbar_label: str, fmt: str = ".0f") -> None:
    if pivot.empty:
        print(f"[skip] {path.name}: no data")
        return
    plt.figure(figsize=(max(8, 0.55 * pivot.shape[1] + 3), max(4, 0.38 * pivot.shape[0] + 2)))
    arr = pivot.to_numpy(dtype=float)
    im = plt.imshow(arr, aspect="auto")
    plt.colorbar(im, label=cbar_label)
    plt.title(title, pad=12)
    plt.xlabel("Span (m)")
    plt.ylabel("")
    plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns], rotation=0)
    plt.yticks(range(len(pivot.index)), [str(i) for i in pivot.index], fontsize=8)
    # Annotate only reasonably small heatmaps.
    if pivot.size <= 240:
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = arr[i, j]
                if np.isfinite(val):
                    plt.text(j, i, format(val, fmt), ha="center", va="center", fontsize=7)
    savefig(path)


def pareto_mask(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """True for non-dominated rows, minimizing all cols."""
    data = df[list(cols)].to_numpy(dtype=float)
    n = len(df)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not np.all(np.isfinite(data[i])):
            keep[i] = False
            continue
        # Dominated if another row is <= in all cols and < in at least one.
        dominates_i = np.all(data <= data[i], axis=1) & np.any(data < data[i], axis=1)
        if np.any(dominates_i):
            keep[i] = False
    return pd.Series(keep, index=df.index)


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------

def load_all(root: Path, spans: Iterable[int], height: float | None = None) -> dict[str, pd.DataFrame]:
    loaded = {}
    for stem in CSV_STEMS:
        df = load_span_series(root, stem, spans, height=height)
        df = add_standard_metrics(df)
        loaded[stem] = df
        if df.empty:
            print(f"[warn] No files loaded for {stem}")
        else:
            print(f"[load] {stem}: {len(df):,} rows from {df['source_file'].nunique()} file(s)")
    return loaded


def combine_takeoffs(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for stem, comp in [
        ("takeoff_floor_per_variant", "floor"),
        ("takeoff_beam_per_variant", "beam"),
        ("takeoff_column_per_variant", "column"),
    ]:
        df = data.get(stem, pd.DataFrame())
        if df.empty:
            continue
        df = df.copy()
        if "component_group" not in df.columns:
            df["component_group"] = comp
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    take = pd.concat(frames, ignore_index=True, sort=False)
    for col in ["qty_m3", "qty_kg", "a1a3", "a4", "a5", "total", "cost"]:
        if col in take.columns:
            take[col] = pd.to_numeric(take[col], errors="coerce").fillna(0)
    return take


def aggregate_takeoffs(take: pd.DataFrame) -> pd.DataFrame:
    if take.empty:
        return take
    keys = ["span_m", "system_variant"]
    if "system_family" in take.columns:
        keys.append("system_family")
    agg_cols = {c: "sum" for c in ["qty_m3", "qty_kg", "a1a3", "a4", "a5", "total", "cost"] if c in take.columns}
    out = take.groupby(keys, dropna=False, as_index=False).agg(agg_cols)
    return out


# -----------------------------------------------------------------------------
# Plot functions
# -----------------------------------------------------------------------------

def plot_01_floor_type_frontier(lowest_per_type: pd.DataFrame, out: Path) -> None:
    df = lowest_per_type.copy()
    if df.empty:
        return
    if "pass_overall" in df.columns:
        df = df[coerce_bool(df["pass_overall"])]
    cat = choose_label_col(df, ["floor_type", "typology", "type", "system_family"])
    plot_lines_by_category(
        df, cat, "plot_carbon", out / "01_floor_type_frontier.png",
        "Lowest-carbon assembled option within each floor type", "Embodied carbon (kgCO₂e/m² GFA)",
        max_categories=10, agg="min",
    )
    if not df.empty:
        summary = df.groupby(["span_m", cat], as_index=False)["plot_carbon"].min()
        summary.to_csv(out / "01_floor_type_frontier_data.csv", index=False)


def plot_02_feasibility(lowest_per_type: pd.DataFrame, candidates_beam: pd.DataFrame, candidates_column: pd.DataFrame, out: Path) -> None:
    rows = []
    for label, df in [("Floor systems", lowest_per_type), ("Beams", candidates_beam), ("Columns", candidates_column)]:
        if df.empty:
            continue
        total = df.groupby("span_m").size().rename("total")
        if "pass_overall" in df.columns:
            passed = df[coerce_bool(df["pass_overall"])].groupby("span_m").size().rename("passed")
        else:
            passed = total.rename("passed")
        tmp = pd.concat([total, passed], axis=1).fillna(0).reset_index()
        tmp["component"] = label
        tmp["percent_feasible"] = np.where(tmp["total"] > 0, 100 * tmp["passed"] / tmp["total"], np.nan)
        rows.append(tmp)
    if not rows:
        return
    env = pd.concat(rows, ignore_index=True)
    env.to_csv(out / "02_feasibility_envelope_data.csv", index=False)

    plt.figure(figsize=(10, 6))
    for comp in env["component"].unique():
        sub = env[env["component"] == comp].sort_values("span_m")
        plt.plot(sub["span_m"], sub["percent_feasible"], marker="o", linewidth=2, label=comp)
    title = "Feasible assembly options as span increases" if set(env["component"]) == {"Floor systems"} else "Feasibility envelope as span increases"
    setup_axes(title, "Span (m)", "Feasible candidates (%)")
    plt.ylim(bottom=0)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False)
    savefig(out / "02_feasibility_envelope.png")

    # Heatmap of feasible floor types by span.
    df = lowest_per_type.copy()
    if not df.empty:
        if "pass_overall" in df.columns:
            df = df[coerce_bool(df["pass_overall"])]
        cat = choose_label_col(df, ["floor_type", "typology", "type", "system_family"])
        if cat in df.columns:
            counts = df.groupby([cat, "span_m"]).size().reset_index(name="n_feasible")
            cats = top_categories_by_coverage(counts, cat, n=14)
            counts = counts[counts[cat].isin(cats)]
            pivot = counts.pivot_table(index=cat, columns="span_m", values="n_feasible", fill_value=0, aggfunc="sum")
            plot_heatmap(pivot, out / "02b_feasible_types_heatmap.png", "Feasible floor-type variants by span", "Number of feasible variants", fmt=".0f")


def plot_03_carbon_penalty(summary_ranked_all: pd.DataFrame, out: Path) -> None:
    df = summary_ranked_all.copy()
    if df.empty or "plot_carbon" not in df.columns:
        return
    df = df.dropna(subset=["span_m", "plot_carbon"])
    if df.empty:
        return
    fam_col = choose_label_col(df, ["system_family", "typology", "type"])
    # Best per family per span.
    fam = df.groupby(["span_m", fam_col], as_index=False)["plot_carbon"].min()
    best = fam.groupby("span_m")["plot_carbon"].min().rename("best_carbon")
    fam = fam.merge(best, on="span_m", how="left")
    fam["penalty_pct"] = np.where(fam["best_carbon"] != 0, 100 * (fam["plot_carbon"] - fam["best_carbon"]) / fam["best_carbon"], np.nan)
    fam.to_csv(out / "03_carbon_penalty_by_family_data.csv", index=False)

    cats = top_categories_by_coverage(fam, fam_col, n=10)
    plt.figure(figsize=(10, 6))
    for cat in cats:
        sub = fam[fam[fam_col] == cat].sort_values("span_m")
        plt.plot(sub["span_m"], sub["penalty_pct"], marker="o", linewidth=2, label=str(cat))
    setup_axes("Carbon penalty relative to the best option at each span", "Span (m)", "Penalty above span optimum (%)")
    plt.axhline(0, linewidth=1, alpha=0.5)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(fontsize=8, frameon=False)
    savefig(out / "03_carbon_penalty_by_family.png")

    heat = fam[fam[fam_col].isin(cats)].pivot_table(index=fam_col, columns="span_m", values="penalty_pct", aggfunc="min")
    plot_heatmap(heat, out / "03b_carbon_penalty_heatmap.png", "Carbon penalty by family and span", "Penalty above optimum (%)", fmt=".0f")


def plot_04_material_substitution(lowest_per_type: pd.DataFrame, out: Path) -> None:
    df = lowest_per_type.copy()
    if df.empty:
        return
    if "pass_overall" in df.columns:
        df = df[coerce_bool(df["pass_overall"])]
    cat = choose_label_col(df, ["floor_type", "typology", "type", "system_family"])
    if cat not in df.columns or "plot_carbon" not in df.columns:
        return
    df = df.dropna(subset=["span_m", cat, "plot_carbon"])
    if df.empty:
        return

    # Carbon spread within a type at each span, intended as material/system-variant variation.
    spread = df.groupby(["span_m", cat]).agg(
        min_carbon=("plot_carbon", "min"),
        median_carbon=("plot_carbon", "median"),
        max_carbon=("plot_carbon", "max"),
        n_variants=("plot_carbon", "count"),
    ).reset_index()
    spread["spread_abs"] = spread["max_carbon"] - spread["min_carbon"]
    spread["spread_pct"] = np.where(spread["min_carbon"] != 0, 100 * spread["spread_abs"] / spread["min_carbon"], np.nan)
    spread.to_csv(out / "04_material_substitution_spread_data.csv", index=False)

    cats = top_categories_by_coverage(spread, cat, n=8)
    plt.figure(figsize=(10, 6))
    for c in cats:
        sub = spread[spread[cat] == c].sort_values("span_m")
        plt.plot(sub["span_m"], sub["spread_pct"], marker="o", linewidth=2, label=str(c))
    setup_axes("Within-type carbon variation across material/system variants", "Span (m)", "Carbon spread within type (%)")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(fontsize=8, frameon=False)
    savefig(out / "04_material_substitution_spread.png")

    pivot = spread[spread[cat].isin(cats)].pivot_table(index=cat, columns="span_m", values="n_variants", aggfunc="sum", fill_value=0)
    plot_heatmap(pivot, out / "04b_material_variant_count_by_span.png", "Variant count within each floor type", "Number of variants", fmt=".0f")


def get_winner_variants(summary_lowest_overall: pd.DataFrame, summary_ranked_all: pd.DataFrame) -> pd.DataFrame:
    if not summary_lowest_overall.empty and "system_variant" in summary_lowest_overall.columns:
        win = summary_lowest_overall.copy()
        if "plot_carbon" in win.columns:
            win = win.sort_values(["span_m", "plot_carbon"]).groupby("span_m", as_index=False).first()
        else:
            win = win.groupby("span_m", as_index=False).first()
        return win[[c for c in ["span_m", "system_variant", "system_family", "plot_carbon"] if c in win.columns]]
    if not summary_ranked_all.empty:
        df = summary_ranked_all.dropna(subset=["plot_carbon"]).copy()
        if not df.empty:
            win = df.sort_values(["span_m", "plot_carbon"]).groupby("span_m", as_index=False).first()
            return win[[c for c in ["span_m", "system_variant", "system_family", "plot_carbon"] if c in win.columns]]
    return pd.DataFrame()


def plot_05_takeoff_breakdowns(take: pd.DataFrame, winners: pd.DataFrame, out: Path) -> None:
    if take.empty or winners.empty or "system_variant" not in take.columns:
        return
    key = winners[["span_m", "system_variant"]].drop_duplicates()
    win_take = take.merge(key, on=["span_m", "system_variant"], how="inner")
    if win_take.empty:
        print("[skip] takeoff breakdowns: no takeoff rows matched winner variants")
        return
    stage_cols = [c for c in ["a1a3", "a4", "a5"] if c in win_take.columns]
    if stage_cols:
        stage = win_take.groupby("span_m", as_index=False)[stage_cols].sum().sort_values("span_m")
        stage.to_csv(out / "05_a1a5_winner_stage_breakdown_data.csv", index=False)
        plt.figure(figsize=(10, 6))
        bottom_pos = np.zeros(len(stage))
        bottom_neg = np.zeros(len(stage))
        x = np.arange(len(stage))
        for col in stage_cols:
            vals = stage[col].to_numpy(dtype=float)
            pos = np.where(vals > 0, vals, 0)
            neg = np.where(vals < 0, vals, 0)
            if np.any(pos):
                plt.bar(x, pos, bottom=bottom_pos, label=col.upper())
                bottom_pos += pos
            if np.any(neg):
                plt.bar(x, neg, bottom=bottom_neg, label=f"{col.upper()} negative")
                bottom_neg += neg
        plt.xticks(x, [str(int(s)) for s in stage["span_m"]])
        setup_axes("A1–A5 stage breakdown for the winning option", "Span (m)", "Embodied carbon / impact units")
        plt.legend(frameon=False)
        savefig(out / "05_a1a5_winner_stage_breakdown.png")

    if "component_group" in win_take.columns and "total" in win_take.columns:
        comp = win_take.groupby(["span_m", "component_group"], as_index=False)["total"].sum()
        comp.to_csv(out / "05b_winner_component_breakdown_from_takeoffs_data.csv", index=False)
        pivot = comp.pivot_table(index="span_m", columns="component_group", values="total", aggfunc="sum", fill_value=0).sort_index()
        plt.figure(figsize=(10, 6))
        x = np.arange(len(pivot.index))
        bottom_pos = np.zeros(len(pivot.index))
        bottom_neg = np.zeros(len(pivot.index))
        for col in pivot.columns:
            vals = pivot[col].to_numpy(dtype=float)
            pos = np.where(vals > 0, vals, 0)
            neg = np.where(vals < 0, vals, 0)
            if np.any(pos):
                plt.bar(x, pos, bottom=bottom_pos, label=str(col))
                bottom_pos += pos
            if np.any(neg):
                plt.bar(x, neg, bottom=bottom_neg, label=f"{col} negative")
                bottom_neg += neg
        plt.xticks(x, [str(int(s)) for s in pivot.index])
        setup_axes("Component takeoff breakdown for the winning option", "Span (m)", "Embodied carbon / impact units")
        plt.legend(frameon=False)
        savefig(out / "05b_winner_component_breakdown_from_takeoffs.png")


def plot_05_summary_component_breakdown(ranked_all: pd.DataFrame, out: Path) -> None:
    """Component-carbon stack for each span's best complete assembly.

    Modern geometry sweeps deliberately keep this information in the compact
    assembly summary rather than emitting legacy per-component takeoff files.
    This produces the same analytical figure without pretending those takeoff
    exports exist.
    """
    if ranked_all.empty or "plot_carbon" not in ranked_all.columns:
        return
    components = {
        "Floor": "floor_carbon_per_m2",
        "Primary beams": "beam_carbon_per_m2",
        "Secondary beams": "secondary_beam_carbon_per_m2",
        "Columns": "column_carbon_per_m2",
        "Lateral": "lateral_carbon_per_m2",
    }
    available = {label: col for label, col in components.items() if col in ranked_all.columns}
    if not available:
        return
    winners = ranked_all.dropna(subset=["span_m", "plot_carbon"]).sort_values(["span_m", "plot_carbon"])
    winners = winners.groupby("span_m", as_index=False).first().sort_values("span_m")
    if winners.empty:
        return
    comp = winners[["span_m", "assembly_family", "plot_carbon", *available.values()]].copy()
    comp = comp.rename(columns={col: label for label, col in available.items()})
    comp.to_csv(out / "05b_winner_component_breakdown_from_summary_data.csv", index=False)
    plt.figure(figsize=(10, 6))
    x = np.arange(len(comp))
    bottom = np.zeros(len(comp))
    for label in available:
        vals = pd.to_numeric(comp[label], errors="coerce").fillna(0).to_numpy()
        plt.bar(x, vals, bottom=bottom, label=label)
        bottom += vals
    plt.xticks(x, [str(int(s)) for s in comp["span_m"]], rotation=45, ha="right")
    setup_axes("Component-carbon breakdown of the lowest-carbon assembly", "Span (m)", "Embodied carbon (kgCO₂e/m² GFA)")
    plt.legend(frameon=False, ncol=2)
    savefig(out / "05b_winner_component_breakdown_from_summary.png")


def plot_06_mass_vs_carbon(summary_ranked_all: pd.DataFrame, take_agg: pd.DataFrame, out: Path) -> None:
    # Prefer takeoff aggregate because it has qty_kg and total/cost in one place.
    df = take_agg.copy()
    if not df.empty and {"qty_kg", "total"}.issubset(df.columns):
        df = df.rename(columns={"qty_kg": "mass", "total": "carbon"})
        fam_col = "system_family" if "system_family" in df.columns else None
    else:
        df = summary_ranked_all.copy()
        if df.empty:
            return
        df["mass"] = df.get("plot_mass", np.nan)
        df["carbon"] = df.get("plot_carbon", np.nan)
        fam_col = "system_family" if "system_family" in df.columns else None
    df = df.dropna(subset=["span_m", "mass", "carbon"])
    if df.empty:
        return
    # Reduce overplotting by keeping best carbon per variant/span.
    if "system_variant" in df.columns:
        df = df.sort_values("carbon").groupby(["span_m", "system_variant"], as_index=False).first()
    df.to_csv(out / "06_mass_vs_carbon_data.csv", index=False)

    plt.figure(figsize=(9, 6))
    spans = sorted(df["span_m"].dropna().unique())
    scatter = plt.scatter(df["mass"], df["carbon"], c=df["span_m"], cmap="viridis", s=28, alpha=0.55)
    cbar = plt.colorbar(scatter)
    cbar.set_label("Span (m)")
    setup_axes("Total structural material mass versus embodied carbon", "Total material mass (kg/m² GFA)", "Embodied carbon (kgCO₂e/m² GFA)", grid_axis="both")
    savefig(out / "06_mass_vs_carbon_by_span.png")


def plot_07_cost_carbon_pareto(take_agg: pd.DataFrame, out: Path) -> None:
    if take_agg.empty or not {"cost", "total"}.issubset(take_agg.columns):
        return
    df = take_agg.dropna(subset=["span_m", "cost", "total"]).copy()
    if df.empty:
        return
    df["is_pareto_cost_carbon"] = False
    parts = []
    for span, sub in df.groupby("span_m"):
        sub = sub.copy()
        sub["is_pareto_cost_carbon"] = pareto_mask(sub, ["cost", "total"])
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "07_cost_carbon_pareto_data.csv", index=False)

    selected = [s for s in SELECTED_SPANS if s in set(df["span_m"])]
    if not selected:
        selected = sorted(df["span_m"].unique())[-min(4, df["span_m"].nunique()):]
    plt.figure(figsize=(10, 6))
    for span in selected:
        sub = df[df["span_m"] == span]
        plt.scatter(sub["cost"], sub["total"], s=22, alpha=0.25)
        p = sub[sub["is_pareto_cost_carbon"]].sort_values("cost")
        if not p.empty:
            plt.plot(p["cost"], p["total"], marker="o", linewidth=2, label=f"{int(span)} m Pareto")
    setup_axes("Cost–carbon Pareto frontier at selected spans", "Cost", "Embodied carbon / impact units", grid_axis="both")
    plt.legend(frameon=False, fontsize=8)
    savefig(out / "07_cost_carbon_pareto_selected_spans.png")

    # All Pareto points only, for a cleaner cross-span view.
    p = df[df["is_pareto_cost_carbon"]].copy()
    if not p.empty:
        plt.figure(figsize=(9, 6))
        plt.scatter(p["cost"], p["total"], c=p["span_m"], s=36, alpha=0.8)
        cbar = plt.colorbar()
        cbar.set_label("Span (m)")
        setup_axes("All cost–carbon Pareto-optimal options", "Cost", "Embodied carbon / impact units", grid_axis="both")
        savefig(out / "07b_cost_carbon_pareto_all_spans.png")


def plot_08_dominated_options(take_agg: pd.DataFrame, summary_ranked_all: pd.DataFrame, out: Path) -> None:
    df = take_agg.copy()
    if not df.empty and {"cost", "total", "qty_kg"}.issubset(df.columns):
        criteria = ["cost", "total", "qty_kg"]
    else:
        df = summary_ranked_all.copy()
        if df.empty or not {"plot_carbon", "plot_mass"}.issubset(df.columns):
            return
        df = df.rename(columns={"plot_carbon": "total", "plot_mass": "qty_kg"})
        criteria = ["total", "qty_kg"]
    df = df.dropna(subset=["span_m"] + criteria)
    if df.empty:
        return
    rows = []
    for span, sub in df.groupby("span_m"):
        sub = sub.copy()
        nondom = pareto_mask(sub, criteria)
        rows.append({
            "span_m": span,
            "n_options": len(sub),
            "n_nondominated": int(nondom.sum()),
            "n_dominated": int((~nondom).sum()),
            "percent_dominated": 100 * float((~nondom).sum()) / len(sub) if len(sub) else np.nan,
        })
    dom = pd.DataFrame(rows).sort_values("span_m")
    dom.to_csv(out / "08_dominated_options_by_span_data.csv", index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(dom["span_m"], dom["percent_dominated"], marker="o", linewidth=2)
    setup_axes("Share of options dominated by lower-impact alternatives", "Span (m)", "Dominated options (%)")
    plt.ylim(0, 100)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    savefig(out / "08_dominated_options_by_span.png")


def plot_09_material_recipe(take: pd.DataFrame, winners: pd.DataFrame, out: Path) -> None:
    if take.empty or winners.empty or "material_id" not in take.columns or "total" not in take.columns:
        return
    selected = [s for s in SELECTED_SPANS if s in set(winners["span_m"])]
    if not selected:
        selected = sorted(winners["span_m"].unique())[-min(4, winners["span_m"].nunique()):]
    key = winners[winners["span_m"].isin(selected)][["span_m", "system_variant"]].drop_duplicates()
    wt = take.merge(key, on=["span_m", "system_variant"], how="inner")
    if wt.empty:
        return
    label_col = "category_base" if "category_base" in wt.columns else "category" if "category" in wt.columns else "material_id"
    recipe = wt.groupby(["span_m", label_col], as_index=False)["total"].sum()
    # Keep top material groups by absolute contribution.
    top = recipe.groupby(label_col)["total"].apply(lambda s: s.abs().sum()).sort_values(ascending=False).head(8).index
    recipe[label_col] = np.where(recipe[label_col].isin(top), recipe[label_col], "Other")
    recipe = recipe.groupby(["span_m", label_col], as_index=False)["total"].sum()
    recipe.to_csv(out / "09_winner_material_recipe_selected_spans_data.csv", index=False)

    pivot = recipe.pivot_table(index="span_m", columns=label_col, values="total", aggfunc="sum", fill_value=0).sort_index()
    plt.figure(figsize=(10, 6))
    x = np.arange(len(pivot.index))
    bottom_pos = np.zeros(len(pivot.index))
    bottom_neg = np.zeros(len(pivot.index))
    for col in pivot.columns:
        vals = pivot[col].to_numpy(dtype=float)
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        if np.any(pos):
            plt.bar(x, pos, bottom=bottom_pos, label=str(col))
            bottom_pos += pos
        if np.any(neg):
            plt.bar(x, neg, bottom=bottom_neg, label=f"{col} negative")
            bottom_neg += neg
    plt.xticks(x, [str(int(s)) for s in pivot.index])
    setup_axes("Material recipe for selected winning options", "Span (m)", "Embodied carbon / impact units")
    plt.legend(frameon=False, fontsize=8, ncol=2)
    savefig(out / "09_winner_material_recipe_selected_spans.png")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def write_readme(out: Path) -> None:
    readme = """# EDCA thesis extra plots

This folder was generated by `edca_thesis_extra_plots.py`.

## Figure guide

1. `01_floor_type_frontier.png` — lowest-carbon feasible option within each floor type across span. Useful for typology comparisons.
2. `02_feasibility_envelope.png` — percent of feasible floor/beam/column candidates by span. Useful for the geometry/design-space collapse argument.
3. `02b_feasible_types_heatmap.png` — number of feasible floor variants by floor type and span.
4. `03_carbon_penalty_by_family.png` — carbon penalty of each system family relative to the best option at that span.
5. `03b_carbon_penalty_heatmap.png` — heatmap version of the same penalty metric.
6. `04_material_substitution_spread.png` — within-type carbon spread, a proxy for material/system-variant sensitivity.
7. `04b_material_variant_count_by_span.png` — how many variants were feasible within each type.
8. `05_a1a5_winner_stage_breakdown.png` — A1-A3/A4/A5 breakdown for the winning option at each span, based on takeoff files.
9. `05b_winner_component_breakdown_from_takeoffs.png` — floor/beam/column contribution for the winning option.
10. `06_mass_vs_carbon_by_span.png` — mass or quantity intensity versus carbon.
11. `07_cost_carbon_pareto_selected_spans.png` — cost-carbon Pareto frontiers for selected spans.
12. `07b_cost_carbon_pareto_all_spans.png` — all Pareto-optimal options across spans.
13. `08_dominated_options_by_span.png` — share of options that are dominated on carbon/cost/mass or available criteria.
14. `09_winner_material_recipe_selected_spans.png` — material contribution stack for selected winning options.

The script also writes the combined CSVs and the data behind each figure so you can inspect and cite exact values.

## Notes

- The script uses the `plot_carbon` field, selected from the first available carbon column in each file.
- Takeoff-based charts use the `total`, `a1a3`, `a4`, `a5`, `qty_kg`, and `cost` fields directly. Confirm whether those are per m², per component, or per project before presenting the axis label in a thesis figure.
- Negative bars are preserved rather than hidden, which is important for biogenic timber accounting or other negative contribution conventions.
"""
    (out / "README.md").write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis-oriented EDCA plots from per-span CSV outputs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Root folder containing span subfolders, default outputs/edca_run")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output folder for figures and combined CSVs")
    parser.add_argument("--span-min", type=int, default=2)
    parser.add_argument("--span-max", type=int, default=20)
    parser.add_argument("--height", type=float, help="Geometry-sweep height to plot; defaults to the median sampled height")
    args = parser.parse_args()

    spans = range(args.span_min, args.span_max + 1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    data = load_all(args.root, spans, height=args.height)
    take = combine_takeoffs(data)
    take_agg = aggregate_takeoffs(take)

    # Save combined datasets for checking.
    for name, df in data.items():
        if not df.empty:
            df.to_csv(out / f"combined_{name}.csv", index=False)
    if not take.empty:
        take.to_csv(out / "combined_takeoffs_all_components.csv", index=False)
    if not take_agg.empty:
        take_agg.to_csv(out / "combined_takeoffs_aggregated_by_variant.csv", index=False)

    lowest_per_type = data["summary_lowest_per_type"]
    lowest_overall = data["summary_lowest_overall"]
    ranked_all = data["summary_ranked_all"]
    candidates_beam = data["candidates_beam"]
    candidates_column = data["candidates_column"]
    winners = get_winner_variants(lowest_overall, ranked_all)
    if not winners.empty:
        winners.to_csv(out / "winner_variants_by_span.csv", index=False)

    plot_01_floor_type_frontier(lowest_per_type, out)
    plot_02_feasibility(lowest_per_type, candidates_beam, candidates_column, out)
    plot_03_carbon_penalty(ranked_all, out)
    plot_04_material_substitution(lowest_per_type, out)
    plot_05_takeoff_breakdowns(take, winners, out)
    plot_05_summary_component_breakdown(ranked_all, out)
    plot_06_mass_vs_carbon(ranked_all, take_agg, out)
    plot_07_cost_carbon_pareto(take_agg, out)
    plot_08_dominated_options(take_agg, ranked_all, out)
    plot_09_material_recipe(take, winners, out)
    write_readme(out)

    print(f"\nDone. Wrote thesis extra plots to: {out.resolve()}")


if __name__ == "__main__":
    main()
