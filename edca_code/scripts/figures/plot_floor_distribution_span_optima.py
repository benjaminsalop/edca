#!/usr/bin/env python3
"""Overlay 6 m and 10 m selected floor options on the floor box plot.

The distribution is the current floor-component catalogue.  Markers are the
lowest-carbon eligible, code-verified floor option in each floor type from the
saved geometry sweep.  Consequently both the boxes and markers use the same
metric: floor embodied carbon in kgCO2e/m2.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DISTRIBUTION = ROOT / "outputs/edca_run/components/floor/summary_ranked_all.csv"
DEFAULT_SWEEP = ROOT / "outputs/geometry_sweep"
DEFAULT_OUT_DIR = ROOT / "figures/load_span_curves"
DEFAULT_SPAN_STYLES = {
    6.0: {"name": "Selected at 6 m", "color": "#1976D2", "symbol": "diamond"},
    10.0: {"name": "Selected at 10 m", "color": "#7B1FA2", "symbol": "star"},
}
FALLBACK_STYLES = (
    ("#00897B", "circle"),
    ("#EF6C00", "square"),
    ("#C62828", "triangle-up"),
    ("#455A64", "cross"),
)


def as_true(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def load_distribution(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = {"type", "carbon_per_m2"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Distribution file lacks: {', '.join(sorted(missing))}")
    df = df.copy()
    df["carbon_per_m2"] = pd.to_numeric(df["carbon_per_m2"], errors="coerce")
    if "pass_overall" in df:
        df = df.loc[as_true(df["pass_overall"])]
    return df.dropna(subset=["type", "carbon_per_m2"])


SWEEP_POINT = re.compile(r"span_(\d+(?:\.\d+)?)m__height_(\d+(?:\.\d+)?)m")
SWEEP_COLUMNS = [
    "demand_span_m", "floor_type", "floor_carbon_per_m2", "floor_variant",
    "eligible_for_ranking", "code_verified",
]


def load_sweep(path: Path, spans: tuple[float, ...], height: float | None) -> pd.DataFrame:
    """Load summary_assemblies_ranked rows for the requested spans.

    ``path`` is either a geometry-sweep root (``span_<S>m__height_<H>m/`` point
    folders, as written by scripts/run_geometry_sweep.py) or one combined CSV.
    For a sweep root a single height is used, as in edca_geometry_carbon_plots:
    the nearest available height to ``--height``, or the median sampled height.
    """
    if path.is_file():
        header = pd.read_csv(path, nrows=0).columns
        return pd.read_csv(path, usecols=[c for c in SWEEP_COLUMNS if c in header], low_memory=False)

    points = []
    for folder in sorted(path.glob("span_*__height_*")):
        match = SWEEP_POINT.fullmatch(folder.name)
        csv = folder / "summary_assemblies_ranked.csv"
        if match and csv.exists() and float(match.group(1)) in spans:
            points.append((float(match.group(1)), float(match.group(2)), csv))
    if not points:
        raise FileNotFoundError(
            f"No span_<S>m__height_<H>m/summary_assemblies_ranked.csv found under {path} "
            f"for spans {', '.join(f'{s:g}' for s in spans)} m. "
            "Run scripts/run_geometry_sweep.py first, or pass --sweep <csv>."
        )
    heights = sorted({h for _s, h, _c in points})
    chosen = float(np.median(heights)) if height is None else min(heights, key=lambda h: abs(h - height))
    if height is not None and not np.isclose(chosen, height):
        print(f"[warn] Requested height {height:g} m is unavailable; using {chosen:g} m.")
    print(f"Using geometry sweep height {chosen:g} m (available: {', '.join(f'{h:g}' for h in heights)}).")

    frames = []
    for span, point_height, csv in points:
        if not np.isclose(point_height, chosen):
            continue
        header = pd.read_csv(csv, nrows=0).columns
        frame = pd.read_csv(csv, usecols=[c for c in SWEEP_COLUMNS if c in header], low_memory=False)
        if "demand_span_m" not in frame.columns:
            frame["demand_span_m"] = span
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def selected_floor_rows(path: Path, spans: tuple[float, ...], height: float | None = None) -> pd.DataFrame:
    df = load_sweep(path, spans, height)
    missing = set(SWEEP_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Sweep summaries lack: {', '.join(sorted(missing))}")
    df["demand_span_m"] = pd.to_numeric(df["demand_span_m"], errors="coerce")
    df["floor_carbon_per_m2"] = pd.to_numeric(df["floor_carbon_per_m2"], errors="coerce")
    df = df.loc[
        df["demand_span_m"].isin(spans)
        & as_true(df["eligible_for_ranking"])
        & as_true(df["code_verified"])
    ].dropna(subset=["floor_type", "floor_carbon_per_m2"])
    # One representative, minimum-carbon floor design per span and type.
    return (
        df.sort_values(["demand_span_m", "floor_type", "floor_carbon_per_m2", "floor_variant"])
        .groupby(["demand_span_m", "floor_type"], as_index=False)
        .first()
    )


def span_styles(spans: tuple[float, ...]) -> dict[float, dict[str, str]]:
    """Give each requested span a stable, distinct legend entry and marker."""
    styles: dict[float, dict[str, str]] = {}
    for index, span in enumerate(spans):
        if span in DEFAULT_SPAN_STYLES:
            styles[span] = DEFAULT_SPAN_STYLES[span]
        else:
            color, symbol = FALLBACK_STYLES[index % len(FALLBACK_STYLES)]
            styles[span] = {"name": f"Selected at {span:g} m", "color": color, "symbol": symbol}
    return styles


def build_figure(
    distribution: pd.DataFrame,
    selections: pd.DataFrame,
    styles: dict[float, dict[str, str]],
) -> tuple[list[dict], dict]:
    categories = sorted(distribution["type"].astype(str).unique())
    traces: list[dict] = []
    for category in categories:
        values = distribution.loc[distribution["type"].astype(str).eq(category), "carbon_per_m2"]
        traces.append({"type": "box", "y": values.tolist(), "name": category, "boxmean": True})

    for span, style in styles.items():
        selected = selections.loc[selections["demand_span_m"].eq(span)].copy()
        # Do not create a misleading marker where the span sweep has no
        # selected, eligible result for a displayed type.
        selected = selected.loc[selected["floor_type"].isin(categories)]
        traces.append({
            "type": "scatter",
            "x": selected["floor_type"].tolist(),
            "y": selected["floor_carbon_per_m2"].tolist(),
            "mode": "markers",
            "name": style["name"],
            "marker": {"color": style["color"], "symbol": style["symbol"], "size": 12,
                       "line": {"color": "white", "width": 1.4}},
            "customdata": selected[["floor_variant"]].values.tolist(),
            "hovertemplate": (
                f"<b>{style['name']}</b><br>"
                "Floor type: %{x}<br>Floor carbon: %{y:.2f} kgCO₂e/m²<br>"
                "Variant: %{customdata[0]}<extra></extra>"
            ),
        })

    layout = {
        "title": "Embodied carbon distribution by floor type — selected span options",
        "xaxis": {"title": "Floor type", "categoryorder": "array", "categoryarray": categories},
        "yaxis": {"title": "Floor embodied carbon (kgCO₂e/m²)"},
        "margin": {"l": 60, "r": 30, "t": 70, "b": 120},
        "width": max(1000, 110 * len(categories)),
        "height": 650,
        "legend": {"title": {"text": "Span-specific selected option"}},
    }
    return traces, layout


def write_html(path: Path, traces: list[dict], layout: dict) -> None:
    """Write a self-contained chart wrapper without a local Plotly package.

    The repository's existing interactive figures load Plotly from its CDN too.
    """
    path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<script src='https://cdn.plot.ly/plotly-3.7.0.min.js'></script></head>"
        "<body><div id='chart'></div><script>"
        f"Plotly.newPlot('chart', {json.dumps(traces)}, {json.dumps(layout)}, {{responsive:true}});"
        "</script></body></html>",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", type=Path, default=DEFAULT_DISTRIBUTION)
    parser.add_argument("--sweep", type=Path, default=DEFAULT_SWEEP,
                        help="Geometry-sweep root (span_*m__height_*m folders) or a combined summary CSV.")
    parser.add_argument("--height", type=float, default=None,
                        help="Floor-to-floor height (m) to use from the sweep. Default: median sampled height.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--spans", type=float, nargs="+", default=[6.0, 10.0], metavar="M",
        help="Span(s), in metres, to mark. Default: 6 10.",
    )
    args = parser.parse_args()

    distribution = load_distribution(args.distribution)
    spans = tuple(dict.fromkeys(args.spans))
    styles = span_styles(spans)
    selections = selected_floor_rows(args.sweep, spans, args.height)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "carbon_distribution_by_type_with_6m_10m_optima"
    selections.to_csv(args.out_dir / f"{stem}_rows.csv", index=False)
    traces, layout = build_figure(distribution, selections, styles)
    write_html(args.out_dir / f"{stem}.html", traces, layout)
    print(f"Wrote {args.out_dir / f'{stem}.html'}")
    print(f"Wrote {args.out_dir / f'{stem}_rows.csv'}")


if __name__ == "__main__":
    main()
