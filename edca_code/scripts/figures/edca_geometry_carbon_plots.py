#!/usr/bin/env python3
"""
Generate embodied-carbon / geometry visualizations from EDCA summary_assemblies_ranked CSVs.

Expected layout when run from the EDCA repository root:
    outputs/edca_run/2m/systems_Office_EC/summary_assemblies_ranked_2.csv
    outputs/edca_run/3m/systems_Office_EC/summary_assemblies_ranked_3.csv
    ...
    outputs/edca_run/20m/systems_Office_EC/summary_assemblies_ranked_20.csv

Run from the edca folder:
    python edca_geometry_carbon_plots_plus_six.py

Or specify paths:
    python edca_geometry_carbon_plots_plus_six.py \
        --root outputs/edca_run \
        --out figures/geometry_carbon

Dependencies:
    pip install pandas numpy matplotlib

Core carbon metric:
    gravity_carbon_per_m2 = floor + primary beam + secondary beam + column

This intentionally excludes lateral carbon, so the plots isolate the gravity system.
"""

from __future__ import annotations

import argparse
import warnings
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# -----------------------------------------------------------------------------
# User-facing configuration
# -----------------------------------------------------------------------------

SPAN_RANGE = range(2, 21)

# Baseline typologies. For beamless systems, set beam_material=None.
# Matching is done on floor_type + optional beam_material + optional column_material.
BASELINE_TYPOLOGIES = [
    {
        "label": "CLT + glulam beams/columns",
        "short": "CLT + glulam",
        "floor_type": "clt_floor",
        "beam_material": "timber",
        "column_material": "timber",
    },
    {
        "label": "CLT + steel beams/columns",
        "short": "CLT + steel",
        "floor_type": "clt_floor",
        "beam_material": "steel",
        "column_material": "steel",
    },
    {
        "label": "Composite deck + steel beams/columns",
        "short": "Composite + steel",
        "floor_type": "composite_deck",
        "beam_material": "steel",
        "column_material": "steel",
    },
    {
        "label": "Hollowcore + steel beams/columns",
        "short": "Hollowcore + steel",
        "floor_type": "hollowcore",
        "beam_material": "steel",
        "column_material": "steel",
    },
    {
        "label": "PT flat slab + steel columns",
        "short": "PT flat + steel cols",
        "floor_type": "pt_slab",
        "beam_material": None,
        "column_material": "steel",
    },
    {
        "label": "Two-way slab + RC beams/columns",
        "short": "Two-way + RC",
        "floor_type": "two_way_slab",
        "beam_material": "concrete",
        "column_material": "concrete",
    },
    {
        "label": "Waffle slab + RC columns",
        "short": "Waffle + RC cols",
        "floor_type": "waffle_slab",
        "beam_material": None,
        "column_material": "concrete",
    },
    {
        "label": "RC flat slab + RC columns",
        "short": "RC flat + RC cols",
        "floor_type": "flat_slab",
        "beam_material": None,
        "column_material": "concrete",
    },
]

# Families to emphasize in all-family / rank-volatility plots.
# These are case-insensitive substring matches against assembly_family.
RANK_FAMILY_KEYWORDS = [
    "Clt Floor + Timber Frame",
    "Clt Floor + Steel Frame",
    "Composite Deck + Steel Frame",
    "Hollowcore + Steel Frame",
    "Pt Slab + Steel Columns",
    "Two Way Slab + Concrete Frame",
    "Waffle Slab + Concrete Columns",
    "Flat Slab + Concrete Columns",
]

MATERIALS = [
    ("concrete", "Concrete"),
    ("structural_steel", "Structural steel"),
    ("rebar", "Rebar"),
    ("pt", "PT"),
    ("timber", "Timber"),
    ("screed", "Screed"),
]

COMPONENTS = [
    ("floor", "Floor"),
    ("beam", "Primary beams"),
    ("sec_beam", "Secondary beams"),
    ("column", "Columns"),
]


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------

def slugify(text: str) -> str:
    text = str(text).lower().replace("+", " plus ")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:100] or "untitled"


def require_columns(df: pd.DataFrame, cols: Iterable[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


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


def sum_available(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    available = [c for c in cols if c in df.columns]
    if not available:
        return pd.Series(np.nan, index=df.index)
    return df[available].fillna(0).sum(axis=1)


def material_carbon_columns_for_component(component: str, material: str) -> list[str]:
    return [f"{component}_carbon_{material}_per_m2"]


def material_mass_columns_for_component(component: str, material: str) -> list[str]:
    return [f"{component}_{material}_mass_per_m2"]



def span_summary_candidates(root: Path, span: int) -> list[Path]:
    """Return possible locations for summary_assemblies_ranked for one span.

    Supports both old and new EDCA layouts:
        outputs/edca_run/3/summary_assemblies_ranked_3.csv
        outputs/edca_run/3m/summary_assemblies_ranked_3.csv
        outputs/edca_run/3m/systems_Office_EC/summary_assemblies_ranked_3.csv

    Also supports unsuffixed fallbacks, e.g. summary_assemblies_ranked.csv.
    """
    span_dirs = [root / f"{span}m", root / str(span)]
    file_names = [f"summary_assemblies_ranked_{span}.csv", "summary_assemblies_ranked.csv"]
    subdirs = [Path("systems_Office_EC"), Path(""), Path("case_Office_EC") / "systems_Office_EC"]

    candidates: list[Path] = []
    for span_dir in span_dirs:
        for subdir in subdirs:
            for fname in file_names:
                candidates.append(span_dir / subdir / fname)

    # Legacy flat-root fallback.
    for fname in file_names:
        candidates.append(root / fname)

    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def load_edca_summaries(root: Path, spans: Iterable[int], height: float | None = None) -> pd.DataFrame:
    """Load legacy span folders or a modern geometry sweep at one height.

    Modern sweeps use folders such as ``span_8m__height_4m``.  A span-only
    chart must choose one height rather than silently combine all heights; if
    none is specified, the median sampled height is used.
    """
    frames = []
    searched = []
    requested_spans = list(spans)
    wanted = {float(span) for span in requested_spans}
    modern = []
    for folder in root.glob("span_*__height_*"):
        match = re.fullmatch(r"span_(\d+(?:\.\d+)?)m__height_(\d+(?:\.\d+)?)m", folder.name)
        csv = folder / "summary_assemblies_ranked.csv"
        if match and csv.exists() and float(match.group(1)) in wanted:
            modern.append((float(match.group(1)), float(match.group(2)), csv))

    # Prefer the modern layout whenever it is present, instead of printing a
    # warning for every absent legacy ``4m/``-style folder.
    if modern:
        available_heights = sorted({h for _span, h, _csv in modern})
        selected_height = float(np.median(available_heights)) if height is None else min(available_heights, key=lambda h: abs(h - height))
        if height is not None and not np.isclose(selected_height, height):
            print(f"[warn] Requested height {height:g} m is unavailable; using {selected_height:g} m.")
        for span, point_height, csv in modern:
            if not np.isclose(point_height, selected_height):
                continue
            point = pd.read_csv(csv)
            point["source_file"] = str(csv)
            point["source_span_m"] = span
            point["source_height_m"] = point_height
            frames.append(point)
        print(f"Loaded modern geometry sweep at h={selected_height:g} m.")

    for span in ([] if modern else requested_spans):
        candidates = span_summary_candidates(root, span)
        path = next((p for p in candidates if p.exists()), None)
        searched.extend(str(p) for p in candidates)
        if path is None:
            print(f"[warn] No summary_assemblies_ranked CSV found for span {span} m")
            continue

        df = pd.read_csv(path)
        df["source_file"] = str(path)
        df["source_span_m"] = span
        frames.append(df)

    if not frames:
        example = "\n".join(searched[:12])
        raise FileNotFoundError(
            "No summary_assemblies_ranked CSV files found. First searched paths include:\n"
            + example
        )

    df = pd.concat(frames, ignore_index=True)
    require_columns(
        df,
        [
            "floor_type",
            "column_material",
            "assembly_family",
            "rank_carbon",
            "total_embodied_carbon_per_m2",
            "floor_carbon_per_m2",
            "beam_carbon_per_m2",
            "secondary_beam_carbon_per_m2",
            "column_carbon_per_m2",
            "lateral_carbon_per_m2",
        ],
    )

    if "demand_span_m" not in df.columns:
        df["demand_span_m"] = df["source_span_m"]

    # Main metric: gravity system only, excluding lateral.
    df["gravity_carbon_per_m2"] = (
        df["floor_carbon_per_m2"].fillna(0)
        + df["beam_carbon_per_m2"].fillna(0)
        + df["secondary_beam_carbon_per_m2"].fillna(0)
        + df["column_carbon_per_m2"].fillna(0)
    )
    df["beam_total_carbon_per_m2"] = (
        df["beam_carbon_per_m2"].fillna(0)
        + df["secondary_beam_carbon_per_m2"].fillna(0)
    )

    # Gravity material carbon, excluding lateral.
    for material, _label in MATERIALS:
        df[f"gravity_{material}_carbon_per_m2"] = sum_available(
            df,
            [
                f"floor_carbon_{material}_per_m2",
                f"beam_carbon_{material}_per_m2",
                f"sec_beam_carbon_{material}_per_m2",
                f"column_carbon_{material}_per_m2",
            ],
        )

    # Component mass, excluding lateral.
    for component, _label in COMPONENTS:
        mass_cols = []
        for material, _mat_label in MATERIALS:
            mass_cols += material_mass_columns_for_component(component, material)
        df[f"{component}_mass_per_m2"] = sum_available(df, mass_cols)

    df["beam_total_mass_per_m2"] = df[["beam_mass_per_m2", "sec_beam_mass_per_m2"]].fillna(0).sum(axis=1)
    df["gravity_mass_kg_per_m2"] = df[
        ["floor_mass_per_m2", "beam_mass_per_m2", "sec_beam_mass_per_m2", "column_mass_per_m2"]
    ].fillna(0).sum(axis=1)

    # Readable typology/family labels.
    beam_material = df["beam_material"] if "beam_material" in df.columns else pd.Series(index=df.index, dtype=object)
    df["typology_key"] = (
        df["floor_type"].fillna("unknown")
        + " | beam="
        + beam_material.fillna("none")
        + " | col="
        + df["column_material"].fillna("unknown")
    )

    return df


def best_per_span(df: pd.DataFrame, metric: str = "gravity_carbon_per_m2") -> pd.DataFrame:
    if df.empty:
        return df.copy()
    sort_cols = ["demand_span_m", metric, "rank_carbon"]
    return (
        df.sort_values(sort_cols, na_position="last")
        .groupby("demand_span_m", as_index=False)
        .first()
        .sort_values("demand_span_m")
    )


CONFIGURATION_COLUMNS = [
    "floor_variant",
    "beam_variant",
    "secondary_beam_variant",
    "column_variant",
    "n_secondary_beams",
    "beam_bays_x",
    "beam_bays_y",
]
# Mark only system/topology changes.  Section sizing and bay counts may change
# at every span and are retained in the CSV, but would make visual markers noisy.
CONFIGURATION_SWITCH_COLUMNS = ["floor_type", "beam_material", "column_material"]


def add_configuration_signature(df: pd.DataFrame) -> pd.DataFrame:
    """Expose when a per-span optimum changes physical configuration."""
    out = df.copy()
    columns = [column for column in CONFIGURATION_COLUMNS if column in out.columns]
    if not columns:
        out["configuration_signature"] = "configuration unavailable"
        return out
    out["configuration_signature"] = (
        out[columns]
        .fillna("—")
        .astype(str)
        .apply(lambda row: " | ".join(f"{column}={row[column]}" for column in columns), axis=1)
    )
    switch_columns = [column for column in CONFIGURATION_SWITCH_COLUMNS if column in out.columns]
    if "n_secondary_beams" in out.columns:
        out["has_secondary_beams"] = pd.to_numeric(out["n_secondary_beams"], errors="coerce").fillna(0).gt(0)
        switch_columns.append("has_secondary_beams")
    out["configuration_switch_signature"] = (
        out[switch_columns]
        .fillna("—")
        .astype(str)
        .apply(lambda row: " | ".join(f"{column}={row[column]}" for column in switch_columns), axis=1)
        if switch_columns
        else out["configuration_signature"]
    )
    return out


def mark_configuration_switches(ax, data: pd.DataFrame) -> None:
    """Outline points whose selected optimal configuration differs from prior span."""
    if "configuration_switch_signature" not in data or len(data) < 2:
        return
    changed = data["configuration_switch_signature"].ne(data["configuration_switch_signature"].shift())
    changed.iloc[0] = False
    positions = np.flatnonzero(changed.to_numpy())
    if len(positions) == 0:
        return
    y_column = ax.get_lines()[-1].get_ydata()
    ax.scatter(
        data["demand_span_m"].iloc[positions],
        y_column[positions],
        marker="s",
        s=58,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.1,
        zorder=5,
        label="topology / system switch",
    )


def best_per_family_span(df: pd.DataFrame, family_col: str = "assembly_family", metric: str = "gravity_carbon_per_m2") -> pd.DataFrame:
    if df.empty:
        return df.copy()
    return (
        df.sort_values([family_col, "demand_span_m", metric, "rank_carbon"], na_position="last")
        .groupby([family_col, "demand_span_m"], as_index=False)
        .first()
        .sort_values([family_col, "demand_span_m"])
    )


def match_typology(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    mask = df["floor_type"].eq(spec["floor_type"])
    if spec.get("beam_material") is not None:
        if "beam_material" not in df.columns:
            return df.iloc[0:0].copy()
        mask &= df["beam_material"].eq(spec["beam_material"])
    if spec.get("column_material") is not None:
        mask &= df["column_material"].eq(spec["column_material"])
    return df.loc[mask].copy()


def get_baseline_series(df: pd.DataFrame, metric: str = "gravity_carbon_per_m2") -> dict[str, pd.DataFrame]:
    series = {}
    for spec in BASELINE_TYPOLOGIES:
        matched = match_typology(df, spec)
        if matched.empty:
            print(f"[warn] No rows matched baseline: {spec['label']}")
            continue
        series[spec["label"]] = add_configuration_signature(best_per_span(matched, metric=metric))
    return series


def get_short_baseline_label(label: str) -> str:
    return next((s["short"] for s in BASELINE_TYPOLOGIES if s["label"] == label), label)


def selected_families(df: pd.DataFrame) -> list[str]:
    families = df["assembly_family"].dropna().astype(str).unique().tolist()
    out = []
    for keyword in RANK_FAMILY_KEYWORDS:
        match = next((f for f in families if keyword.lower() in f.lower()), None)
        if match and match not in out:
            out.append(match)
    return out


# -----------------------------------------------------------------------------
# Your requested baseline typology plots
# -----------------------------------------------------------------------------

def plot_baseline_carbon_overlay(df: pd.DataFrame, out_dir: Path) -> None:
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    plt.figure(figsize=(11, 6.5))
    for label, data in series.items():
        plt.plot(data["demand_span_m"], data["gravity_carbon_per_m2"], marker="o", linewidth=2, label=get_short_baseline_label(label))
    setup_axes(
        title="Embodied carbon vs span for baseline structural typologies",
        xlabel="Span (m)",
        ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=9, ncol=2)
    savefig(out_dir / "baseline_typologies_carbon_vs_span_overlay.png")


def plot_individual_baseline_carbon(df: pd.DataFrame, out_dir: Path) -> None:
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    for label, data in series.items():
        plt.figure(figsize=(8.5, 5.5))
        plt.plot(data["demand_span_m"], data["gravity_carbon_per_m2"], marker="o", linewidth=2.5)
        mark_configuration_switches(plt.gca(), data)
        setup_axes(
            title=label,
            xlabel="Span (m)",
            ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
        )
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        if data["configuration_switch_signature"].nunique() > 1:
            plt.legend(frameon=False, fontsize=8)
        savefig(out_dir / "individual_baselines" / f"{slugify(label)}_carbon_vs_span.png")


def plot_baseline_component_overlays(df: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        ("floor_carbon_per_m2", "Floor", "Floor embodied carbon (kgCO₂e/m²)"),
        ("beam_total_carbon_per_m2", "Beam", "Primary + secondary beam embodied carbon (kgCO₂e/m²)"),
        ("column_carbon_per_m2", "Column", "Column embodied carbon (kgCO₂e/m²)"),
    ]
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    for metric, title, ylabel in metrics:
        plt.figure(figsize=(11, 6.5))
        for label, data in series.items():
            plt.plot(data["demand_span_m"], data[metric], marker="o", linewidth=2, label=get_short_baseline_label(label))
        setup_axes(title=f"{title} carbon vs span for baseline typologies", xlabel="Span (m)", ylabel=ylabel)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.legend(frameon=False, fontsize=9, ncol=2)
        savefig(out_dir / f"baseline_component_{slugify(title)}_carbon_vs_span.png")


def plot_baseline_mass_overlay(df: pd.DataFrame, out_dir: Path) -> None:
    if df["gravity_mass_kg_per_m2"].isna().all():
        print("[warn] No usable mass columns found; skipping mass overlay.")
        return
    series = get_baseline_series(df, metric="gravity_mass_kg_per_m2")
    plt.figure(figsize=(11, 6.5))
    for label, data in series.items():
        plt.plot(data["demand_span_m"], data["gravity_mass_kg_per_m2"], marker="o", linewidth=2, label=get_short_baseline_label(label))
    setup_axes(
        title="Mass vs span for baseline structural typologies",
        xlabel="Span (m)",
        ylabel="Gravity system mass (kg/m², lateral excluded)",
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=9, ncol=2)
    savefig(out_dir / "baseline_typologies_mass_vs_span_overlay.png")


def plot_individual_baseline_mass(df: pd.DataFrame, out_dir: Path) -> None:
    if df["gravity_mass_kg_per_m2"].isna().all():
        return
    series = get_baseline_series(df, metric="gravity_mass_kg_per_m2")
    for label, data in series.items():
        plt.figure(figsize=(8.5, 5.5))
        plt.plot(data["demand_span_m"], data["gravity_mass_kg_per_m2"], marker="o", linewidth=2.5)
        mark_configuration_switches(plt.gca(), data)
        setup_axes(
            title=f"{label}: mass vs span",
            xlabel="Span (m)",
            ylabel="Gravity system mass (kg/m², lateral excluded)",
        )
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        if data["configuration_switch_signature"].nunique() > 1:
            plt.legend(frameon=False, fontsize=8)
        savefig(out_dir / "individual_baselines" / f"{slugify(label)}_mass_vs_span.png")


def export_baseline_configurations(df: pd.DataFrame, out_dir: Path) -> None:
    """Write the exact selected row per baseline and span behind the line plots."""
    rows = []
    for label, data in get_baseline_series(df).items():
        keep = ["demand_span_m", "configuration_signature", "configuration_switch_signature", "gravity_carbon_per_m2", "gravity_mass_kg_per_m2"]
        keep += [column for column in CONFIGURATION_COLUMNS if column in data.columns]
        selection = data[keep].copy()
        selection.insert(0, "baseline", label)
        rows.append(selection)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out_dir / "baseline_selected_configurations.csv", index=False)


# -----------------------------------------------------------------------------
# Six powerful plot types
# -----------------------------------------------------------------------------

# 1. Optimal typology frontier

def plot_01_optimal_typology_frontier(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    winners = best_per_span(df, metric="gravity_carbon_per_m2")
    plt.figure(figsize=(11, 6.5))
    plt.plot(winners["demand_span_m"], winners["gravity_carbon_per_m2"], marker="o", linewidth=2.5)
    for _, r in winners.iterrows():
        label = str(r["assembly_family"]).replace(" + ", "\n+ ")
        plt.annotate(
            label,
            (r["demand_span_m"], r["gravity_carbon_per_m2"]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=7,
            alpha=0.82,
        )
    setup_axes(
        title="1. Low-carbon typology frontier across span",
        xlabel="Span (m)",
        ylabel="Lowest gravity embodied carbon (kgCO₂e/m², lateral excluded)",
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    savefig(out_dir / "01_optimal_typology_frontier.png")
    winners.to_csv(out_dir / "01_optimal_typology_frontier_rows.csv", index=False)
    return winners


# 2. Carbon vs span by assembly family

def plot_02_carbon_vs_span_by_family(df: pd.DataFrame, out_dir: Path, max_families: int = 12) -> pd.DataFrame:
    """Plot best design in each assembly_family at each span."""
    family_span = best_per_family_span(df, family_col="assembly_family", metric="gravity_carbon_per_m2")

    # Keep readable by prioritizing families that are often near the top.
    family_scores = (
        family_span.groupby("assembly_family")
        .agg(
            median_carbon=("gravity_carbon_per_m2", "median"),
            min_rank=("rank_carbon", "min"),
            n_spans=("demand_span_m", "nunique"),
        )
        .sort_values(["min_rank", "median_carbon"])
    )
    selected = family_scores.head(max_families).index.tolist()

    # Force baseline families into the plot where present.
    for fam in selected_families(df):
        if fam not in selected:
            selected.append(fam)
    selected = selected[:max_families]

    plot_df = family_span[family_span["assembly_family"].isin(selected)].copy()
    plt.figure(figsize=(12, 7))
    for family, data in plot_df.groupby("assembly_family"):
        plt.plot(data["demand_span_m"], data["gravity_carbon_per_m2"], marker="o", linewidth=2, label=str(family))
    setup_axes(
        title="2. Embodied carbon vs span by assembly family",
        xlabel="Span (m)",
        ylabel="Best gravity embodied carbon in family (kgCO₂e/m², lateral excluded)",
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=8, ncol=2)
    savefig(out_dir / "02_carbon_vs_span_by_assembly_family.png")

    family_span.to_csv(out_dir / "02_best_design_by_family_and_span.csv", index=False)
    family_scores.to_csv(out_dir / "02_family_scores.csv")
    return family_span


def plot_02b_carbon_vs_span_by_floor_category(df: pd.DataFrame, out_dir: Path) -> None:
    if "floor_category" not in df.columns:
        return
    cat_span = best_per_family_span(df, family_col="floor_category", metric="gravity_carbon_per_m2")
    plt.figure(figsize=(10.5, 6.2))
    for category, data in cat_span.groupby("floor_category"):
        plt.plot(data["demand_span_m"], data["gravity_carbon_per_m2"], marker="o", linewidth=2, label=str(category))
    setup_axes(
        title="2b. Embodied carbon vs span by floor category",
        xlabel="Span (m)",
        ylabel="Best gravity embodied carbon in category (kgCO₂e/m², lateral excluded)",
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=9, ncol=2)
    savefig(out_dir / "02b_carbon_vs_span_by_floor_category.png")


# 3. Stacked component breakdown for winner at each span

def stacked_bar_with_negatives(data: pd.DataFrame, x: np.ndarray, columns: list[str], labels: list[str]) -> None:
    pos_bottom = np.zeros(len(data))
    neg_bottom = np.zeros(len(data))
    for col, label in zip(columns, labels):
        vals = data[col].fillna(0).to_numpy(dtype=float)
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        plt.bar(x, pos, bottom=pos_bottom, label=label)
        plt.bar(x, neg, bottom=neg_bottom)
        pos_bottom += pos
        neg_bottom += neg


def plot_03_winner_component_breakdown(winners: pd.DataFrame, out_dir: Path) -> None:
    cols = ["floor_carbon_per_m2", "beam_carbon_per_m2", "secondary_beam_carbon_per_m2", "column_carbon_per_m2"]
    labels = ["Floor", "Primary beams", "Secondary beams", "Columns"]
    x = winners["demand_span_m"].to_numpy()
    plt.figure(figsize=(11, 6.5))
    stacked_bar_with_negatives(winners, x, cols, labels)
    setup_axes(
        title="3. Component breakdown of the low-carbon design at each span",
        xlabel="Span (m)",
        ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
    )
    plt.axhline(0, linewidth=0.8)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, ncol=4, fontsize=9)
    savefig(out_dir / "03_winner_component_breakdown_stacked.png")


def plot_03b_baseline_component_shares(df: pd.DataFrame, out_dir: Path) -> None:
    """One stacked component breakdown per baseline typology."""
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    cols = ["floor_carbon_per_m2", "beam_carbon_per_m2", "secondary_beam_carbon_per_m2", "column_carbon_per_m2"]
    labels = ["Floor", "Primary beams", "Secondary beams", "Columns"]
    for label, data in series.items():
        x = data["demand_span_m"].to_numpy()
        plt.figure(figsize=(10.5, 6.2))
        stacked_bar_with_negatives(data, x, cols, labels)
        setup_axes(
            title=f"3b. Component breakdown: {label}",
            xlabel="Span (m)",
            ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
        )
        plt.axhline(0, linewidth=0.8)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.legend(frameon=False, ncol=4, fontsize=9)
        savefig(out_dir / "03b_baseline_component_breakdowns" / f"{slugify(label)}_component_breakdown.png")


# 4. Material composition heatmap

def plot_04_winner_material_heatmap(winners: pd.DataFrame, out_dir: Path) -> None:
    available = [(f"gravity_{m}_carbon_per_m2", label) for m, label in MATERIALS if f"gravity_{m}_carbon_per_m2" in winners.columns]
    if not available:
        print("[warn] No material carbon columns found; skipping winner material heatmap.")
        return

    matrix = winners[[c for c, _ in available]].fillna(0).T.to_numpy()
    labels = [lab for _, lab in available]
    spans = winners["demand_span_m"].astype(int).astype(str).tolist()

    plt.figure(figsize=(11, 4.8))
    im = plt.imshow(matrix, aspect="auto")
    plt.colorbar(im, label="kgCO₂e/m²")
    plt.yticks(range(len(labels)), labels)
    plt.xticks(range(len(spans)), spans)
    plt.xlabel("Span (m)")
    plt.title("4. Material contribution in the low-carbon design at each span")
    savefig(out_dir / "04_winner_material_carbon_heatmap.png")


def plot_04b_material_heatmap_for_baselines(df: pd.DataFrame, out_dir: Path) -> None:
    """One material heatmap per baseline typology."""
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    mat_cols = [(f"gravity_{m}_carbon_per_m2", label) for m, label in MATERIALS if f"gravity_{m}_carbon_per_m2" in df.columns]
    if not mat_cols:
        return
    for label, data in series.items():
        matrix = data[[c for c, _ in mat_cols]].fillna(0).T.to_numpy()
        mat_labels = [lab for _, lab in mat_cols]
        spans = data["demand_span_m"].astype(int).astype(str).tolist()
        plt.figure(figsize=(10.5, 4.8))
        im = plt.imshow(matrix, aspect="auto")
        plt.colorbar(im, label="kgCO₂e/m²")
        plt.yticks(range(len(mat_labels)), mat_labels)
        plt.xticks(range(len(spans)), spans)
        plt.xlabel("Span (m)")
        plt.title(f"4b. Material contribution: {label}")
        savefig(out_dir / "04b_baseline_material_heatmaps" / f"{slugify(label)}_material_heatmap.png")


# 5. Geometry/depth vs carbon scatter

def plot_05_geometry_depth_vs_carbon(df: pd.DataFrame, out_dir: Path) -> None:
    # Use the best row for each assembly family at each span to avoid visual clutter.
    reduced = (
        df.sort_values(["demand_span_m", "assembly_family", "gravity_carbon_per_m2"], na_position="last")
        .groupby(["demand_span_m", "assembly_family"], as_index=False)
        .first()
    )

    scatter_specs = [
        ("floor_overall_depth", "Floor overall depth", "05a_floor_depth_vs_gravity_carbon_scatter.png", "floor_category", "Floor category"),
        ("beam_depth", "Beam depth", "05b_beam_depth_vs_gravity_carbon_scatter.png", "beam_material", "Beam material"),
        ("column_depth", "Column depth", "05c_column_depth_vs_gravity_carbon_scatter.png", "column_material", "Column material"),
        ("demand_trib_width_m", "Tributary width (m)", "05d_tributary_width_vs_gravity_carbon_scatter.png", "floor_category", "Floor category"),
        ("column_density_per_m2", "Column density (columns/m²)", "05e_column_density_vs_gravity_carbon_scatter.png", "column_material", "Column material"),
    ]

    for xcol, xlabel, filename, group_col, legend_title in scatter_specs:
        if xcol not in reduced.columns:
            continue
        plot_data = reduced[reduced[xcol].notna() & reduced["gravity_carbon_per_m2"].notna()].copy()
        if plot_data.empty:
            continue
        plt.figure(figsize=(9, 6))
        if group_col in plot_data.columns:
            for group, data in plot_data.groupby(group_col):
                plt.scatter(data[xcol], data["gravity_carbon_per_m2"], s=32, alpha=0.72, label=str(group))
            plt.legend(frameon=False, fontsize=9, title=legend_title)
        else:
            plt.scatter(plot_data[xcol], plot_data["gravity_carbon_per_m2"], s=32, alpha=0.72)
        setup_axes(
            title=f"5. {xlabel} vs embodied carbon",
            xlabel=xlabel,
            ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
        )
        savefig(out_dir / filename)


def plot_05f_span_depth_relationships(df: pd.DataFrame, out_dir: Path) -> None:
    """Span vs depth for winner/frontier designs."""
    winners = best_per_span(df, metric="gravity_carbon_per_m2")
    for col, label in [("floor_overall_depth", "Floor overall depth"), ("beam_depth", "Beam depth"), ("column_depth", "Column depth")]:
        if col not in winners.columns:
            continue
        data = winners[winners[col].notna()].copy()
        if data.empty:
            continue
        plt.figure(figsize=(8.5, 5.5))
        plt.plot(data["demand_span_m"], data[col], marker="o", linewidth=2.5)
        setup_axes(
            title=f"5f. Low-carbon frontier: {label.lower()} vs span",
            xlabel="Span (m)",
            ylabel=label,
        )
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        savefig(out_dir / f"05f_frontier_{slugify(label)}_vs_span.png")


# 6. Rank volatility

def plot_06_rank_volatility(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for keyword in RANK_FAMILY_KEYWORDS:
        matched = df[df["assembly_family"].astype(str).str.contains(keyword, case=False, regex=False, na=False)].copy()
        if matched.empty:
            print(f"[warn] No rank-volatility rows matched: {keyword}")
            continue
        best = best_per_span(matched, metric="rank_carbon")
        best["tracked_family"] = keyword
        rows.append(best)

    if not rows:
        return pd.DataFrame()

    tracked = pd.concat(rows, ignore_index=True)
    plt.figure(figsize=(11, 6.5))
    for family, data in tracked.groupby("tracked_family"):
        plt.plot(data["demand_span_m"], data["rank_carbon"], marker="o", linewidth=2, label=family)
    setup_axes(title="6. Rank volatility across span", xlabel="Span (m)", ylabel="Carbon rank; lower is better")
    plt.gca().invert_yaxis()
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=8, ncol=2)
    savefig(out_dir / "06_rank_volatility_selected_families.png")
    tracked.to_csv(out_dir / "06_rank_volatility_selected_families.csv", index=False)
    return tracked


def plot_06b_rank_heatmap(df: pd.DataFrame, out_dir: Path, max_families: int = 12) -> None:
    family_span = best_per_family_span(df, family_col="assembly_family", metric="gravity_carbon_per_m2")
    if family_span.empty:
        return

    # Rank families within each span by gravity carbon, then heatmap the rank.
    family_span["gravity_rank_within_span"] = family_span.groupby("demand_span_m")["gravity_carbon_per_m2"].rank(method="min")
    family_scores = (
        family_span.groupby("assembly_family")
        .agg(best_rank=("gravity_rank_within_span", "min"), median_rank=("gravity_rank_within_span", "median"))
        .sort_values(["best_rank", "median_rank"])
    )
    selected = family_scores.head(max_families).index.tolist()
    heat = family_span[family_span["assembly_family"].isin(selected)].pivot_table(
        index="assembly_family",
        columns="demand_span_m",
        values="gravity_rank_within_span",
        aggfunc="min",
    )
    if heat.empty:
        return

    plt.figure(figsize=(11.5, max(4.8, 0.35 * len(heat))))
    im = plt.imshow(heat.to_numpy(), aspect="auto")
    plt.colorbar(im, label="Rank within span; lower is better")
    plt.yticks(range(len(heat.index)), heat.index)
    plt.xticks(range(len(heat.columns)), [str(int(c)) for c in heat.columns])
    plt.xlabel("Span (m)")
    plt.title("6b. Rank heatmap for selected assembly families")
    savefig(out_dir / "06b_rank_heatmap_selected_families.png")


# -----------------------------------------------------------------------------
# Additional useful exports / exploratory plots
# -----------------------------------------------------------------------------

def plot_top_n_per_span(df: pd.DataFrame, out_dir: Path, n: int = 8) -> None:
    cols = [
        "demand_span_m",
        "rank_carbon",
        "gravity_carbon_per_m2",
        "total_embodied_carbon_per_m2",
        "assembly_family",
        "floor_type",
        "beam_material",
        "column_material",
        "floor_overall_depth",
        "beam_depth",
        "column_depth",
    ]
    available = [c for c in cols if c in df.columns]
    top = df.sort_values(["demand_span_m", "gravity_carbon_per_m2"]).groupby("demand_span_m").head(n)[available]
    top.to_csv(out_dir / f"top_{n}_gravity_carbon_by_span.csv", index=False)


def write_readme(out_dir: Path) -> None:
    readme = """# EDCA geometry/carbon figures

Generated figures use `gravity_carbon_per_m2 = floor + primary beam + secondary beam + column`, excluding lateral carbon, unless the filename explicitly says otherwise.

## Baseline typology plots

- `baseline_typologies_carbon_vs_span_overlay.png`
- `individual_baselines/*_carbon_vs_span.png`
- `baseline_component_floor_carbon_vs_span.png`
- `baseline_component_beam_carbon_vs_span.png`
- `baseline_component_column_carbon_vs_span.png`
- `baseline_typologies_mass_vs_span_overlay.png`
- `individual_baselines/*_mass_vs_span.png`

## The six larger plot types

1. `01_optimal_typology_frontier.png`  
   Lowest-gravity-carbon design at each span; useful for showing when the optimal typology switches.

2. `02_carbon_vs_span_by_assembly_family.png` and `02b_carbon_vs_span_by_floor_category.png`  
   Best design in each family/category at each span; useful for comparing scaling behavior.

3. `03_winner_component_breakdown_stacked.png` and `03b_baseline_component_breakdowns/*.png`  
   Floor/beam/secondary beam/column carbon breakdowns.

4. `04_winner_material_carbon_heatmap.png` and `04b_baseline_material_heatmaps/*.png`  
   Material contribution heatmaps across span.

5. `05*_scatter.png` and `05f_frontier_*_vs_span.png`  
   Geometry/depth/tributary-width/column-density relationships with carbon.

6. `06_rank_volatility_selected_families.png` and `06b_rank_heatmap_selected_families.png`  
   How selected families move up/down the carbon ranking as span changes.

## CSV exports

- `combined_summary_assemblies_ranked.csv`
- `01_optimal_typology_frontier_rows.csv`
- `02_best_design_by_family_and_span.csv`
- `02_family_scores.csv`
- `06_rank_volatility_selected_families.csv`
- `top_8_gravity_carbon_by_span.csv`
"""
    (out_dir / "README.md").write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDCA embodied-carbon geometry plots.")
    parser.add_argument("--root", type=Path, default=Path("outputs/edca_run"), help="Root containing span subfolders or CSVs")
    parser.add_argument("--out", type=Path, default=Path("figures/geometry_carbon"), help="Output figure directory")
    parser.add_argument("--spans", nargs="*", type=int, default=list(SPAN_RANGE), help="Spans to load, e.g. --spans 2 3 4 5")
    parser.add_argument("--max-families", type=int, default=12, help="Maximum families to show in all-family plots")
    parser.add_argument("--height", type=float, help="Geometry-sweep height to plot; default is the median sampled height")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_edca_summaries(args.root, args.spans, height=args.height)
    df.to_csv(args.out / "combined_summary_assemblies_ranked.csv", index=False)

    print(f"Loaded {len(df):,} rows across {df['demand_span_m'].nunique()} spans.")
    print(f"Writing figures to: {args.out.resolve()}")

    # Your specific baseline plots.
    plot_baseline_carbon_overlay(df, args.out)
    plot_individual_baseline_carbon(df, args.out)
    plot_baseline_component_overlays(df, args.out)
    plot_baseline_mass_overlay(df, args.out)
    plot_individual_baseline_mass(df, args.out)
    export_baseline_configurations(df, args.out)

    # The six broader plot types.
    winners = plot_01_optimal_typology_frontier(df, args.out)
    plot_02_carbon_vs_span_by_family(df, args.out, max_families=args.max_families)
    plot_02b_carbon_vs_span_by_floor_category(df, args.out)
    plot_03_winner_component_breakdown(winners, args.out)
    plot_03b_baseline_component_shares(df, args.out)
    plot_04_winner_material_heatmap(winners, args.out)
    plot_04b_material_heatmap_for_baselines(df, args.out)
    plot_05_geometry_depth_vs_carbon(df, args.out)
    plot_05f_span_depth_relationships(df, args.out)
    plot_06_rank_volatility(df, args.out)
    plot_06b_rank_heatmap(df, args.out, max_families=args.max_families)

    # Extra CSV outputs for thesis/presentation picking.
    plot_top_n_per_span(df, args.out, n=8)
    write_readme(args.out)

    print("Done.")


if __name__ == "__main__":
    main()
