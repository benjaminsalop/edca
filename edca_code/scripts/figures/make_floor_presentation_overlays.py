#!/usr/bin/env python3
"""Create slide-aligned floor-system carbon scatterplot variants.

The three PNGs deliberately share an identical plotting frame.  They can
therefore be stacked in a presentation without a visual jump in the axes,
legend, or point positions:

* ``01_floor_options_coloured.png``: all passing options, coloured by type;
* ``02_floor_options_coloured_with_pareto.png``: the same plot plus the
  span--carbon Pareto frontier; and
* ``03_floor_options_typology_winners_with_pareto.png``: the same plot with
  non-winning options greyed out and the lowest-carbon option in each type
  retained in colour and labelled with its selected system family; significant
  typology changes along the Pareto frontier are labelled too.
* ``04_lowest_carbon_feasible_typology_across_span.png``: a clean, labelled
  version of that frontier for use as a standalone summary slide.

The default input is the current floor component candidate catalogue produced
by the pipeline run in outputs/edca_run.  It can be overridden with ``--input`` for a historical
or alternative run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "outputs/edca_run/components/floor/candidates_floor.csv"
DEFAULT_OUTPUT = ROOT / "figures/load_span_curves/floor_presentation_overlays"

FIGSIZE = (10.5, 6.2)
DPI = 150
POINT_SIZE = 34
POINT_ALPHA = 0.72
PARETO_COLOUR = "#00B985"
GREY = "#D6D6D6"


def coerce_bool(values: pd.Series) -> pd.Series:
    """Return a robust boolean representation of a result-status column."""
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def pretty_label(value: object) -> str:
    return str(value).replace("_", " ").replace("-", " ").title()


def category_palette(values: pd.Series) -> dict[str, str]:
    """Use a stable palette based on sorted labels, not input row order."""
    labels = sorted(values.dropna().astype(str).unique())
    colours: list[str] = []
    for name in ("tab20", "Set2", "Dark2"):
        cmap = plt.get_cmap(name)
        colours.extend(cmap(i) for i in range(cmap.N))
    return {label: colours[index % len(colours)] for index, label in enumerate(labels)}


def prepare_data(path: Path) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path, low_memory=False)
    span_col = "max_span" if "max_span" in df.columns else "span"
    carbon_col = "carbon_per_m2" if "carbon_per_m2" in df.columns else "carbon_total_per_m2"
    type_col = "type" if "type" in df.columns else "typology"
    required = {span_col, carbon_col, type_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required column(s): {', '.join(sorted(missing))}")

    df = df.copy()
    if "pass_overall" in df.columns:
        df = df.loc[coerce_bool(df["pass_overall"])].copy()
    df["_span"] = pd.to_numeric(df[span_col], errors="coerce")
    df["_carbon"] = pd.to_numeric(df[carbon_col], errors="coerce")
    df["_type"] = df[type_col].fillna("Unknown").astype(str)
    df = df.dropna(subset=["_span", "_carbon"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No passing rows with numeric span and carbon values were found.")
    return df, type_col


def pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Return non-dominated options (larger span and lower carbon are better)."""
    # For equal spans retain only the lower-carbon point.  Scanning high-to-low
    # then selects each strict improvement in carbon as span capacity decreases.
    candidates = (
        df.sort_values(["_span", "_carbon"], ascending=[False, True])
        .drop_duplicates("_span", keep="first")
        .reset_index(drop=True)
    )
    keep = candidates["_carbon"].lt(candidates["_carbon"].cummin().shift(fill_value=np.inf))
    return candidates.loc[keep].sort_values("_span").reset_index(drop=True)


def axis_limits(df: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    """Provide a shared, lightly padded frame for every presentation export."""
    def padded_limits(values: pd.Series) -> tuple[float, float]:
        low, high = float(values.min()), float(values.max())
        pad = (high - low) * 0.04 or max(abs(high) * 0.04, 1.0)
        return low - pad, high + pad

    return padded_limits(df["_span"]), padded_limits(df["_carbon"])


def style_axes(ax: plt.Axes, *, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_title("Floor Systems — Passing Options", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Span (m)", fontsize=9)
    ax.set_ylabel("Embodied Carbon (kgCO₂e / m2 GFA)", fontsize=9)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def winner_label(row: pd.Series) -> str:
    """Identify a highlighted point by both its typology and catalogue family."""
    family = str(row.get("system_family", "")).strip()
    if family and family.lower() != "nan":
        return f"{pretty_label(row['_type'])}\n{family.replace('_', ' ')}"
    return pretty_label(row["_type"])


def frontier_label(row: pd.Series) -> str:
    """Use the typology and catalogue family for a named frontier transition."""
    family = str(row.get("system_family", "")).strip().replace("_", " ")
    return f"{pretty_label(row['_type'])}\n{family}" if family and family.lower() != "nan" else pretty_label(row["_type"])


def plot_variant(
    df: pd.DataFrame,
    *,
    palette: dict[str, str],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: Path,
    show_pareto: bool,
    grey_non_winners: bool,
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE, facecolor="white")

    winners = pd.DataFrame()
    frontier = pareto_frontier(df) if show_pareto else pd.DataFrame()
    frontier_types = set(frontier["_type"]) if not frontier.empty else set()
    if grey_non_winners:
        # Lowest-carbon row per displayed floor typology/type.  Ties retain the
        # first input row, giving one unambiguous highlighted point per legend entry.
        winner_index = df.groupby("_type", sort=False)["_carbon"].idxmin()
        winners = df.loc[winner_index].copy()
        ax.scatter(df["_span"], df["_carbon"], s=POINT_SIZE, alpha=0.70,
                   color=GREY, edgecolor="white", linewidth=0.35, zorder=1)
        groups = winners.groupby("_type", sort=True)
    else:
        groups = df.groupby("_type", sort=True)

    for label, group in groups:
        ax.scatter(group["_span"], group["_carbon"], s=POINT_SIZE, alpha=POINT_ALPHA,
                   color=palette[label], edgecolor="white", linewidth=0.35,
                   label=pretty_label(label), zorder=2)

    if grey_non_winners:
        # Offsets are in display points, so annotations do not affect the fixed
        # data limits shared with the other slide layers.  Cycling placements
        # gives the closely clustered short-span winners room to remain legible.
        offsets = ((7, 12), (7, -22), (7, 24), (7, -34), (7, 35),
                   (7, -45), (7, 45), (7, -55), (7, 55), (7, -65))
        # Types named by the frontier receive that label at the frontier point
        # below, avoiding two competing labels for the same structural choice.
        non_frontier_winners = winners.loc[~winners["_type"].isin(frontier_types)]
        for index, (_, row) in enumerate(non_frontier_winners.sort_values(["_span", "_carbon"]).iterrows()):
            ax.annotate(
                winner_label(row),
                xy=(row["_span"], row["_carbon"]),
                xytext=offsets[index % len(offsets)],
                textcoords="offset points",
                fontsize=6.2,
                ha="left",
                va="center",
                zorder=4,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
                arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.45, "alpha": 0.75},
            )

    if show_pareto:
        ax.plot(frontier["_span"], frontier["_carbon"], color=PARETO_COLOUR,
                linewidth=2.25, marker="o", markersize=4.2, zorder=3)
        if grey_non_winners:
            # A label at every incremental span point would obscure the dense
            # low-span portion of the line.  Instead, name its initial option
            # and each change in floor typology: these are the meaningful
            # structural choices the frontier follows, as in the reference.
            transitions = frontier.loc[
                frontier["_type"].ne(frontier["_type"].shift())
            ].reset_index(drop=True)
            frontier_offsets = ((7, 43), (8, -33), (8, 36), (-14, 20))
            for index, (_, row) in enumerate(transitions.iterrows()):
                ax.annotate(
                    frontier_label(row),
                    xy=(row["_span"], row["_carbon"]),
                    xytext=frontier_offsets[index % len(frontier_offsets)],
                    textcoords="offset points",
                    fontsize=6.4,
                    ha="left" if index != len(transitions) - 1 else "right",
                    va="center",
                    zorder=5,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
                    arrowprops={"arrowstyle": "-", "color": PARETO_COLOUR, "linewidth": 0.65, "alpha": 0.85},
                )

    style_axes(ax, xlim=xlim, ylim=ylim)
    # Deliberately omit the frontier from this legend: keeping the type legend
    # byte-for-byte equivalent in all layers is what makes the slides overlay.
    # The green line itself is visually distinct and filenames identify variants.
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.94, edgecolor="#CCCCCC")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def plot_frontier_summary(
    df: pd.DataFrame,
    *,
    palette: dict[str, str],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: Path,
) -> None:
    """Draw the named lowest-carbon feasible typology frontier on its own."""
    frontier = pareto_frontier(df)
    fig, ax = plt.subplots(figsize=FIGSIZE, facecolor="white")

    ax.plot(frontier["_span"], frontier["_carbon"], color="#444444", linewidth=1.55, zorder=1)
    # Every point carries its typology colour, not just the transition points.
    # The legend therefore identifies the full chain of feasible choices.
    for label, group in frontier.groupby("_type", sort=True):
        ax.scatter(group["_span"], group["_carbon"], s=POINT_SIZE + 8,
                   color=palette[label], edgecolor="white", linewidth=0.45,
                   label=pretty_label(label), zorder=2)

    # Colour and name the points where the structural typology changes.  This
    # keeps the line readable while making the design choices explicit.
    transitions = frontier.loc[frontier["_type"].ne(frontier["_type"].shift())].reset_index(drop=True)
    ax.scatter(transitions["_span"], transitions["_carbon"], s=POINT_SIZE + 14,
               facecolor="none", edgecolor="#333333", linewidth=0.75, zorder=3)

    offsets = ((7, 22), (8, -29), (8, 25), (-13, 17))
    for index, (_, row) in enumerate(transitions.iterrows()):
        ax.annotate(
            frontier_label(row),
            xy=(row["_span"], row["_carbon"]),
            xytext=offsets[index % len(offsets)],
            textcoords="offset points",
            fontsize=6.7,
            ha="left" if index != len(transitions) - 1 else "right",
            va="center",
            zorder=4,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.55, "alpha": 0.85},
        )

    style_axes(ax, xlim=xlim, ylim=ylim)
    ax.set_title("Lowest-carbon feasible structural typology across span", fontsize=11,
                 fontweight="bold", loc="left", pad=10)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.94, edgecolor="#CCCCCC")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)


def markdown_table(table: pd.DataFrame) -> str:
    """GitHub-style markdown table without needing the optional tabulate package."""
    cells = table.astype(str).values.tolist()
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "|".join("---" for _ in table.columns) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join(lines) + "\n"


def lowest_carbon_table(df: pd.DataFrame, raw_path: Path, frontier: pd.DataFrame) -> pd.DataFrame:
    """Lowest-carbon passing option per typology: the highlighted point of chart 03, with counts."""
    winners = df.loc[df.groupby("_type", sort=True)["_carbon"].idxmin()].copy()
    raw = pd.read_csv(raw_path, low_memory=False)
    type_col = "type" if "type" in raw.columns else "typology"
    candidates = raw.groupby(type_col).size()
    passing = df.groupby("_type").size()
    table = pd.DataFrame({
        "typology": [pretty_label(t) for t in winners["_type"]],
        "catalogue family": winners.get("system_family", pd.Series("", index=winners.index)).astype(str).str.replace("_", " ").values,
        "variant": winners.get("system_variant", pd.Series("", index=winners.index)).astype(str).values,
        "manufacturer": winners.get("manufacturer", pd.Series("", index=winners.index)).fillna("").astype(str).values,
        "span capacity (m)": winners["_span"].round(2).values,
        "carbon (kgCO2e/m2)": winners["_carbon"].round(1).values,
        "passing options": [int(passing[t]) for t in winners["_type"]],
        "candidates": [int(candidates.get(t, 0)) for t in winners["_type"]],
        "typology on frontier": ["yes" if t in set(frontier["_type"]) else "no" for t in winners["_type"]],
    })
    table["pass rate"] = (100 * table["passing options"] / table["candidates"].replace(0, np.nan)).round(0).astype("Int64").astype(str) + "%"
    return table.sort_values("carbon (kgCO2e/m2)").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Candidate CSV to plot.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for PNG exports.")
    args = parser.parse_args()

    df, type_col = prepare_data(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    palette = category_palette(df["_type"])
    xlim, ylim = axis_limits(df)
    frontier = pareto_frontier(df)

    variants = (
        ("01_floor_options_coloured.png", False, False),
        ("02_floor_options_coloured_with_pareto.png", True, False),
        ("03_floor_options_typology_winners_with_pareto.png", True, True),
    )
    for name, show_pareto, grey_non_winners in variants:
        plot_variant(df, palette=palette, xlim=xlim, ylim=ylim, out_path=args.output_dir / name,
                     show_pareto=show_pareto, grey_non_winners=grey_non_winners)

    plot_frontier_summary(
        df, palette=palette, xlim=xlim, ylim=ylim,
        out_path=args.output_dir / "04_lowest_carbon_feasible_typology_across_span.png",
    )

    frontier.to_csv(args.output_dir / "pareto_frontier_rows.csv", index=False)
    table = lowest_carbon_table(df, args.input, frontier)
    table.to_csv(args.output_dir / "lowest_carbon_option_per_typology_detail.csv", index=False)
    simple = table[["typology", "span capacity (m)", "carbon (kgCO2e/m2)"]].rename(
        columns={"span capacity (m)": "span (m)", "carbon (kgCO2e/m2)": "kgCO2e/m2"})
    simple.to_csv(args.output_dir / "lowest_carbon_option_per_typology.csv", index=False)
    (args.output_dir / "lowest_carbon_option_per_typology.md").write_text(markdown_table(simple), encoding="utf-8")
    print(f"Lowest-carbon option per typology: {len(table)} rows -> lowest_carbon_option_per_typology.csv / .md")
    print(f"Wrote {len(variants) + 1} aligned PNGs from {len(df):,} passing rows ({type_col} groups).")
    print(f"Pareto frontier: {len(frontier)} non-dominated options.")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
