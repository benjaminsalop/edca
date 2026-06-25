#!/usr/bin/env python3
"""
Generate embodied-carbon / geometry visualizations from EDCA summary_assemblies_ranked CSVs.

Expected layout when run from the edca repository root:
    outputs/edca_run/2m/systems_Office_EC/summary_assemblies_ranked_2.csv
    outputs/edca_run/3m/systems_Office_EC/summary_assemblies_ranked_3.csv
    ...
    outputs/edca_run/20m/systems_Office_EC/summary_assemblies_ranked_20.csv

Run:
    python scripts/edca_geometry_carbon_plots.py
or:
    python edca_geometry_carbon_plots.py --root outputs/edca_run --out figures/geometry_carbon

Dependencies:
    pip install pandas numpy matplotlib
"""

from __future__ import annotations

import argparse
import warnings
import math
import re
from pathlib import Path
from typing import Iterable, Optional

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
        "short": "PT flat slab + steel cols",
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
        "short": "RC flat slab + RC cols",
        "floor_type": "flat_slab",
        "beam_material": None,
        "column_material": "concrete",
    },
]

# Additional families to track in rank volatility. These are substring matches
# against assembly_family; edit freely.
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


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------

def slugify(text: str) -> str:
    text = text.lower().replace("+", " plus ")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:90]


def first_existing(row: pd.Series, cols: Iterable[str], default: float = 0.0) -> float:
    for col in cols:
        if col in row and pd.notna(row[col]):
            return float(row[col])
    return default


def require_columns(df: pd.DataFrame, cols: Iterable[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def savefig(path: Path, dpi: int = 240) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def setup_axes(title: str, xlabel: str, ylabel: str) -> None:
    ax = plt.gca()
    ax.set_title(title, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)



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


def load_edca_summaries(root: Path, spans: Iterable[int]) -> pd.DataFrame:
    frames = []
    searched = []
    for span in spans:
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
        example = "\n".join(searched[:8])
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

    # Define the main metric requested by Ben: floors + beams + columns, excluding lateral.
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

    # Mass excluding lateral: sum known floor/beam/sec_beam/column material masses.
    mass_cols = []
    for element in ["floor", "beam", "sec_beam", "column"]:
        for material in ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]:
            c = f"{element}_{material}_mass_per_m2"
            if c in df.columns:
                mass_cols.append(c)
    df["gravity_mass_kg_per_m2"] = df[mass_cols].fillna(0).sum(axis=1) if mass_cols else np.nan

    # A readable system identifier for labels.
    df["typology_key"] = (
        df["floor_type"].fillna("unknown")
        + " | beam="
        + df.get("beam_material", pd.Series(index=df.index, dtype=object)).fillna("none")
        + " | col="
        + df["column_material"].fillna("unknown")
    )

    # De-fragment after adding many derived columns.
    df = df.copy()
    return df


def match_typology(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    mask = df["floor_type"].eq(spec["floor_type"])
    if spec.get("beam_material") is not None:
        mask &= df.get("beam_material", pd.Series(index=df.index, dtype=object)).eq(spec["beam_material"])
    if spec.get("column_material") is not None:
        mask &= df["column_material"].eq(spec["column_material"])
    out = df.loc[mask].copy()
    return out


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


def get_baseline_series(df: pd.DataFrame, metric: str = "gravity_carbon_per_m2") -> dict[str, pd.DataFrame]:
    series = {}
    for spec in BASELINE_TYPOLOGIES:
        matched = match_typology(df, spec)
        if matched.empty:
            print(f"[warn] No rows matched baseline: {spec['label']}")
            continue
        series[spec["label"]] = best_per_span(matched, metric=metric)
    return series


# -----------------------------------------------------------------------------
# Plot groups
# -----------------------------------------------------------------------------

def plot_baseline_overlay(df: pd.DataFrame, out_dir: Path, metric: str, ylabel: str, filename: str) -> None:
    series = get_baseline_series(df, metric=metric)
    plt.figure(figsize=(11, 6.5))
    for label, data in series.items():
        short = next((s["short"] for s in BASELINE_TYPOLOGIES if s["label"] == label), label)
        plt.plot(data["demand_span_m"], data[metric], marker="o", linewidth=2, label=short)
    setup_axes(
        title="Embodied carbon vs span for baseline structural typologies",
        xlabel="Span (m)",
        ylabel=ylabel,
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=9, ncol=2)
    savefig(out_dir / filename)


def plot_individual_baselines(df: pd.DataFrame, out_dir: Path) -> None:
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    for label, data in series.items():
        plt.figure(figsize=(8, 5.5))
        plt.plot(data["demand_span_m"], data["gravity_carbon_per_m2"], marker="o", linewidth=2.5)
        setup_axes(
            title=label,
            xlabel="Span (m)",
            ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
        )
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        savefig(out_dir / "individual_baselines" / f"{slugify(label)}_carbon_vs_span.png")


def plot_component_overlays(df: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        ("floor_carbon_per_m2", "Floor carbon", "Floor embodied carbon (kgCO₂e/m²)"),
        ("beam_total_carbon_per_m2", "Beam carbon", "Primary + secondary beam embodied carbon (kgCO₂e/m²)"),
        ("column_carbon_per_m2", "Column carbon", "Column embodied carbon (kgCO₂e/m²)"),
    ]
    series = get_baseline_series(df, metric="gravity_carbon_per_m2")
    for metric, title, ylabel in metrics:
        plt.figure(figsize=(11, 6.5))
        for label, data in series.items():
            short = next((s["short"] for s in BASELINE_TYPOLOGIES if s["label"] == label), label)
            plt.plot(data["demand_span_m"], data[metric], marker="o", linewidth=2, label=short)
        setup_axes(title=f"{title} vs span for baseline typologies", xlabel="Span (m)", ylabel=ylabel)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.legend(frameon=False, fontsize=9, ncol=2)
        savefig(out_dir / f"component_{slugify(title)}_vs_span.png")


def plot_mass_overlay(df: pd.DataFrame, out_dir: Path) -> None:
    if "gravity_mass_kg_per_m2" not in df.columns or df["gravity_mass_kg_per_m2"].isna().all():
        print("[warn] No component mass columns found; skipping mass overlay.")
        return
    plot_baseline_overlay(
        df,
        out_dir,
        metric="gravity_mass_kg_per_m2",
        ylabel="Gravity mass (kg/m², lateral excluded)",
        filename="baseline_typologies_mass_vs_span.png",
    )


def plot_optimal_frontier(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    winners = best_per_span(df, metric="gravity_carbon_per_m2")
    plt.figure(figsize=(10, 6))
    plt.plot(winners["demand_span_m"], winners["gravity_carbon_per_m2"], marker="o", linewidth=2.5)
    for _, r in winners.iterrows():
        label = str(r["assembly_family"]).replace(" + ", "\n+")
        plt.annotate(
            label,
            (r["demand_span_m"], r["gravity_carbon_per_m2"]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=7,
            alpha=0.8,
        )
    setup_axes(
        title="Low-carbon frontier across span",
        xlabel="Span (m)",
        ylabel="Lowest gravity embodied carbon (kgCO₂e/m², lateral excluded)",
    )
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    savefig(out_dir / "optimal_frontier_gravity_carbon_vs_span.png")
    winners.to_csv(out_dir / "optimal_frontier_rows.csv", index=False)
    return winners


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


def plot_winner_component_breakdown(winners: pd.DataFrame, out_dir: Path) -> None:
    cols = [
        "floor_carbon_per_m2",
        "beam_carbon_per_m2",
        "secondary_beam_carbon_per_m2",
        "column_carbon_per_m2",
    ]
    labels = ["Floor", "Primary beams", "Secondary beams", "Columns"]
    x = winners["demand_span_m"].to_numpy()
    plt.figure(figsize=(11, 6.5))
    stacked_bar_with_negatives(winners, x, cols, labels)
    setup_axes(
        title="Component breakdown of the low-carbon design at each span",
        xlabel="Span (m)",
        ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
    )
    plt.axhline(0, linewidth=0.8)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, ncol=4, fontsize=9)
    savefig(out_dir / "winner_component_breakdown_stacked.png")


def plot_material_heatmap(winners: pd.DataFrame, out_dir: Path) -> None:
    mat_cols = [
        ("mat_concrete_per_m2", "Concrete"),
        ("mat_structural_steel_per_m2", "Steel"),
        ("mat_rebar_per_m2", "Rebar"),
        ("mat_pt_per_m2", "PT"),
        ("mat_timber_per_m2", "Timber"),
        ("mat_screed_per_m2", "Screed"),
    ]
    available = [(c, lab) for c, lab in mat_cols if c in winners.columns]
    if not available:
        print("[warn] No material carbon columns found; skipping heatmap.")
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
    plt.title("Material contribution in the low-carbon design at each span")
    savefig(out_dir / "winner_material_carbon_heatmap.png")


def plot_depth_vs_carbon(df: pd.DataFrame, out_dir: Path) -> None:
    depth_cols = [c for c in ["floor_overall_depth", "beam_depth", "column_depth"] if c in df.columns]
    if not depth_cols:
        print("[warn] No depth columns found; skipping depth scatter.")
        return

    # Use the best row for each assembly family at each span to avoid overplotting every variant.
    reduced = (
        df.sort_values(["demand_span_m", "assembly_family", "gravity_carbon_per_m2"])
        .groupby(["demand_span_m", "assembly_family"], as_index=False)
        .first()
    )
    if "floor_overall_depth" in reduced.columns:
        plt.figure(figsize=(9, 6))
        for family, data in reduced.groupby("floor_category"):
            plt.scatter(data["floor_overall_depth"], data["gravity_carbon_per_m2"], s=28, alpha=0.7, label=str(family))
        setup_axes(
            title="Floor depth vs embodied carbon",
            xlabel="Floor overall depth",
            ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
        )
        plt.legend(frameon=False, fontsize=9, title="Floor category")
        savefig(out_dir / "floor_depth_vs_gravity_carbon_scatter.png")

    if "beam_depth" in reduced.columns:
        beam_data = reduced[reduced["beam_depth"].notna()].copy()
        if not beam_data.empty:
            plt.figure(figsize=(9, 6))
            for mat, data in beam_data.groupby("beam_material"):
                plt.scatter(data["beam_depth"], data["gravity_carbon_per_m2"], s=28, alpha=0.7, label=str(mat))
            setup_axes(
                title="Beam depth vs embodied carbon",
                xlabel="Beam depth",
                ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
            )
            plt.legend(frameon=False, fontsize=9, title="Beam material")
            savefig(out_dir / "beam_depth_vs_gravity_carbon_scatter.png")


def plot_rank_volatility(df: pd.DataFrame, out_dir: Path) -> None:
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
        return
    tracked = pd.concat(rows, ignore_index=True)
    plt.figure(figsize=(11, 6.5))
    for family, data in tracked.groupby("tracked_family"):
        plt.plot(data["demand_span_m"], data["rank_carbon"], marker="o", linewidth=2, label=family)
    setup_axes(title="Rank volatility across span", xlabel="Span (m)", ylabel="Carbon rank; lower is better")
    plt.gca().invert_yaxis()
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(frameon=False, fontsize=8, ncol=2)
    savefig(out_dir / "rank_volatility_selected_families.png")
    tracked.to_csv(out_dir / "rank_volatility_selected_families.csv", index=False)


def plot_top_n_per_span(df: pd.DataFrame, out_dir: Path, n: int = 8) -> None:
    # Optional exploratory figure: top-N assembly families at each span as a faceted-ish series of CSV output.
    top = (
        df.sort_values(["demand_span_m", "gravity_carbon_per_m2"])
        .groupby("demand_span_m")
        .head(n)
        .loc[:, ["demand_span_m", "rank_carbon", "gravity_carbon_per_m2", "assembly_family", "floor_type", "beam_material", "column_material"]]
    )
    top.to_csv(out_dir / f"top_{n}_gravity_carbon_by_span.csv", index=False)


def write_readme(out_dir: Path) -> None:
    readme = """# EDCA geometry/carbon figures

Generated figures use `gravity_carbon_per_m2 = floor + primary beam + secondary beam + column`, excluding lateral carbon, unless the filename explicitly says otherwise.

Key outputs:

- `baseline_typologies_carbon_vs_span_overlay.png`: the main comparison plot for baseline systems.
- `individual_baselines/*.png`: one carbon-vs-span plot per baseline typology.
- `component_floor_carbon_vs_span.png`, `component_beam_carbon_vs_span.png`, `component_column_carbon_vs_span.png`: component-only trends.
- `baseline_typologies_mass_vs_span.png`: gravity mass vs span for the same baseline systems.
- `optimal_frontier_gravity_carbon_vs_span.png`: lowest-carbon design at each span.
- `winner_component_breakdown_stacked.png`: component breakdown for the winning design at each span.
- `winner_material_carbon_heatmap.png`: material carbon contribution for the winning design at each span.
- `floor_depth_vs_gravity_carbon_scatter.png` and `beam_depth_vs_gravity_carbon_scatter.png`: geometry/carbon scatter plots.
- `rank_volatility_selected_families.png`: how selected baseline families move up/down the carbon ranking as span changes.

Also generated:

- `optimal_frontier_rows.csv`
- `rank_volatility_selected_families.csv`
- `top_8_gravity_carbon_by_span.csv`
"""
    (out_dir / "README.md").write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDCA embodied-carbon geometry plots.")
    parser.add_argument("--root", type=Path, default=Path("outputs/edca_run"), help="Root containing span subfolders or CSVs")
    parser.add_argument("--out", type=Path, default=Path("figures/geometry_carbon"), help="Output figure directory")
    parser.add_argument("--spans", nargs="*", type=int, default=list(SPAN_RANGE), help="Spans to load, e.g. --spans 2 3 4 5")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_edca_summaries(args.root, args.spans)
    df.to_csv(args.out / "combined_summary_assemblies_ranked.csv", index=False)

    print(f"Loaded {len(df):,} rows across {df['demand_span_m'].nunique()} spans.")
    print(f"Writing figures to: {args.out.resolve()}")

    plot_baseline_overlay(
        df,
        args.out,
        metric="gravity_carbon_per_m2",
        ylabel="Gravity embodied carbon (kgCO₂e/m², lateral excluded)",
        filename="baseline_typologies_carbon_vs_span_overlay.png",
    )
    plot_individual_baselines(df, args.out)
    plot_component_overlays(df, args.out)
    plot_mass_overlay(df, args.out)

    winners = plot_optimal_frontier(df, args.out)
    plot_winner_component_breakdown(winners, args.out)
    plot_material_heatmap(winners, args.out)
    plot_depth_vs_carbon(df, args.out)
    plot_rank_volatility(df, args.out)
    plot_top_n_per_span(df, args.out, n=8)
    write_readme(args.out)

    print("Done.")


if __name__ == "__main__":
    main()
