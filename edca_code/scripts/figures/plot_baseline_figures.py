#!/usr/bin/env python3
"""Baseline-case figures drawn from one geometry-sweep point (no full pipeline run).

Re-draws, with the pipeline's own plotting functions, the two charts a full
``run_edca.py`` run writes after the analysis:

* ``comparison_chart_verified_feasible_no_lateral.png``  (selected typologies)
* ``carbon_distribution_by_type.png``                     (floor-type box plot)

The inputs are the ``summary_assemblies_ranked.csv`` and
``components/floor/candidates_floor.csv`` of the sweep point that matches the
baseline geometry (default 6 m span, 5 m floor-to-floor, which is what
``control_file.yaml`` specifies).  This avoids repeating the slow, plots-on
baseline run when a sweep covering that point already exists.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

CATEGORY_STYLE = {
    "cast_in_place": ("Cast-in-place", "#D66A2B"),
    "precast": ("Precast", "#4C78A8"),
    "composite": ("Composite", "#54A24B"),
    "timber": ("Timber", "#C9A44C"),
}


MARKER_STYLE = [("square", "#111111"), ("triangle-up", "#FFFFFF"), ("diamond", "#888888")]


def lowest_per_type(floors: pd.DataFrame, carbon_col: str = "carbon_per_m2") -> pd.DataFrame:
    """Lowest-carbon passing floor option within each floor type."""
    df = floors[["type", carbon_col]].copy()
    df[carbon_col] = pd.to_numeric(df[carbon_col], errors="coerce")
    df = df.dropna(subset=[carbon_col, "type"])
    return df.groupby("type", as_index=False)[carbon_col].min()


def plot_distribution_by_category(floors: pd.DataFrame, out_path: Path, carbon_col: str = "carbon_per_m2",
                                  optima: dict[float, pd.DataFrame] | None = None) -> Path | None:
    """Box plot of floor carbon by floor type, coloured by floor category.

    Types are grouped by category (cast-in-place, precast, composite, timber)
    along the x axis and the legend has one entry per category.  ``optima`` maps
    a span (m) to the lowest-carbon option per floor type at that span; each span
    is drawn as a marker series (square, triangle, ...) over the boxes.
    """
    import plotly.graph_objects as go
    from edca_code.scripts.core.reporting_legacy import _save_plotly_figure

    cat_col = "floor_category" if "floor_category" in floors.columns else "category"
    if not {"type", cat_col, carbon_col} <= set(floors.columns):
        return None
    df = floors[["type", cat_col, carbon_col]].copy()
    df[carbon_col] = pd.to_numeric(df[carbon_col], errors="coerce")
    df = df.dropna(subset=[carbon_col, "type", cat_col])
    if df.empty:
        return None
    df["type"] = df["type"].astype(str)
    df["_cat"] = df[cat_col].astype(str).str.lower()

    order = [c for c in CATEGORY_STYLE if c in set(df["_cat"])] + sorted(set(df["_cat"]) - set(CATEGORY_STYLE))
    fig = go.Figure()
    categories = []
    for cat in order:
        label, colour = CATEGORY_STYLE.get(cat, (cat.replace("_", " ").title(), "#888888"))
        types = sorted(df.loc[df["_cat"] == cat, "type"].unique())
        for index, t in enumerate(types):
            fig.add_trace(go.Box(
                y=df.loc[(df["_cat"] == cat) & (df["type"] == t), carbon_col],
                x=[t] * int(((df["_cat"] == cat) & (df["type"] == t)).sum()),
                name=label, legendgroup=label, showlegend=(index == 0),
                marker_color=colour, line=dict(color=colour), fillcolor=colour, opacity=0.75,
                boxmean=True,
            ))
            categories.append(t)
    for (span, best), (symbol, fill) in zip((optima or {}).items(), MARKER_STYLE):
        best = best.loc[best["type"].astype(str).isin(categories)]
        fig.add_trace(go.Scatter(
            x=best["type"].astype(str).tolist(), y=best[carbon_col].tolist(), mode="markers",
            name=f"Lowest-carbon option at {span:g} m",
            marker=dict(symbol=symbol, size=12, color=fill, line=dict(color="#111111", width=1.6)),
            hovertemplate="%{x}<br>%{y:.1f} kgCO₂e/m²<extra>" + f"{span:g} m optimum" + "</extra>",
        ))
    fig.update_layout(
        title="Embodied carbon distribution by floor type, coloured by category"
              + (" — lowest-carbon options marked" if optima else ""),
        yaxis_title="Embodied Carbon (kgCO₂e/m²)", xaxis_title="Type",
        legend_title_text="Floor category",
        xaxis=dict(categoryorder="array", categoryarray=categories),
        template="plotly_white",
    )
    _save_plotly_figure(fig, out_path, width=max(1000, 110 * len(categories)), height=650)
    return out_path


def point_dir(sweep: Path, span: float, height: float) -> Path:
    path = sweep / f"span_{span:g}m__height_{height:g}m"
    if not (path / "summary_assemblies_ranked.csv").exists():
        raise FileNotFoundError(
            f"{path}/summary_assemblies_ranked.csv not found. Run the geometry sweep "
            f"(it must include span {span:g} m at height {height:g} m)."
        )
    return path


def _type_colours(types: list[str]) -> dict[str, str]:
    """Pipeline colour logic: blues for composite/steel, reds for timber (CLT), greens for the rest."""
    from edca_code.scripts.core.reporting_legacy import _infer_material_family, _mpl_color_to_plotly, _shaded_palette
    buckets: dict[str, list[str]] = {"steel": [], "concrete": [], "timber": []}
    for t in sorted(set(types)):
        buckets[_infer_material_family(t)].append(t)
    colours: dict[str, str] = {}
    for family, cmap in (("steel", "Blues"), ("concrete", "Greens"), ("timber", "Reds")):
        for label, colour in zip(buckets[family], _shaded_palette(cmap, len(buckets[family]))):
            colours[label] = colour if isinstance(colour, str) else _mpl_color_to_plotly(colour)
    return colours


def plot_distribution_clean(floors_all: pd.DataFrame, out_path: Path,
                            optima: dict[float, pd.DataFrame] | None = None,
                            carbon_col: str = "carbon_per_m2") -> Path | None:
    """Box plot of floor carbon by floor type (all candidates), pipeline colours, no title/legend clutter.

    ``optima`` maps span (m) -> lowest-carbon passing option per type; each span is a marker series.
    """
    import plotly.graph_objects as go
    from edca_code.scripts.core.reporting_legacy import _save_plotly_figure

    if not {"type", carbon_col} <= set(floors_all.columns):
        return None
    df = floors_all[["type", carbon_col]].copy()
    df[carbon_col] = pd.to_numeric(df[carbon_col], errors="coerce")
    df = df.dropna(subset=[carbon_col, "type"])
    if df.empty:
        return None
    df["type"] = df["type"].astype(str)
    types = sorted(df["type"].unique())
    colours = _type_colours(types)

    fig = go.Figure()
    for t in types:
        fig.add_trace(go.Box(y=df.loc[df["type"] == t, carbon_col], x=[t] * int((df["type"] == t).sum()),
                             name=t, marker_color=colours[t], boxmean=True, showlegend=False))
    for (span, best), (symbol, fill) in zip((optima or {}).items(), MARKER_STYLE):
        best = best.loc[best["type"].astype(str).isin(types)]
        fig.add_trace(go.Scatter(
            x=best["type"].astype(str).tolist(), y=best[carbon_col].tolist(), mode="markers",
            name=f"Lowest-carbon option at {span:g} m",
            marker=dict(symbol=symbol, size=11, color=fill, line=dict(color="#111111", width=1.6)),
            hovertemplate="%{x}<br>%{y:.1f} kgCO₂e/m²<extra>" + f"{span:g} m optimum" + "</extra>",
        ))
    # Identical frame for every variant (with or without markers) so the charts can be superimposed:
    # fixed size, fixed margins, fixed axis ranges, and the legend lives inside the fixed top margin.
    y_top = float(df[carbon_col].max()) * 1.05
    fig.update_layout(
        autosize=False, template="plotly_white",
        margin=dict(l=90, r=30, t=70, b=140),
        yaxis=dict(title="Embodied Carbon (kgCO₂e/m²)", range=[0, y_top]),
        xaxis=dict(title=None, categoryorder="array", categoryarray=types,
                   range=[-0.5, len(types) - 0.5], tickangle=30),
        showlegend=bool(optima),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0),
    )
    fig.update_layout(width=max(1100, 95 * len(types)), height=640)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.write_image(str(out_path), scale=2)       # keeps the fixed margins set above
    except Exception:
        _save_plotly_figure(fig, out_path, width=max(1100, 95 * len(types)), height=640)
    return out_path


# Rows of the multi-span typology grid: (label, assembly_family in the sweep summaries, group strip).
# Edit this list to change the rows; every span panel always shows every row (blank if no design works).
TYPOLOGY_ROWS = [
    ("CLT on steel frame",               "Clt Floor + Steel Frame",            "Timber"),
    ("CLT on glulam frame",              "Clt Floor + Timber Frame",           "Timber"),
    ("CLT on concrete frame",            "Clt Floor + Concrete Frame",         "Timber"),
    ("Composite deck on steel frame",    "Composite Deck + Steel Frame",       "Composite"),
    ("Hollowcore on steel frame",        "Hollowcore + Steel Frame",           "Precast"),
    ("Flat slab on concrete columns",    "Flat Slab + Concrete Columns",       "CIP"),
    ("2-way slab on concrete frame",     "Two Way Slab + Concrete Frame",      "CIP"),
    ("Waffle slab on concrete columns",  "Waffle Slab + Concrete Columns",     "CIP"),
    ("PT flat slab on concrete columns", "Pt Slab + Concrete Columns",         "CIP"),
    ("Solid slab on concrete frame",     "Solid Slab + Concrete Frame",        "CIP"),
    ("Hollowcore on concrete frame",     "Hollowcore + Concrete Frame",        "Precast"),
    ("Double tee on concrete frame",     "Double Tee + Concrete Frame",        "Precast"),
]


def best_design_per_typology(summary: pd.DataFrame, seg_cols: list[str]) -> dict[str, pd.Series]:
    """Lowest gravity-carbon eligible, code-verified design for each TYPOLOGY_ROWS family."""
    ok = summary.copy()
    for flag in ("eligible_for_ranking", "code_verified"):
        if flag in ok.columns:
            ok = ok.loc[ok[flag].astype(str).str.lower().isin({"true", "1"})]
    ok[seg_cols] = ok[seg_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    ok["_gravity"] = ok[seg_cols].sum(axis=1)
    best: dict[str, pd.Series] = {}
    for _label, family, _group in TYPOLOGY_ROWS:
        rows = ok.loc[ok["assembly_family"].astype(str).eq(family)]
        if not rows.empty:
            best[family] = rows.sort_values("_gravity").iloc[0]
    return best


def _order_rows(best: dict[float, dict[str, pd.Series]], seg_cols: list[str], spans: list[float]) -> list[tuple[str, str, str]]:
    """Rows sorted by lowest carbon at the first span; rows with no design there follow, ordered by the next span."""
    def key(row):
        _label, family, _group = row
        for rank, span in enumerate(spans):
            if family in best[span]:
                return (rank, float(sum(best[span][family][c] for c in seg_cols)))
        return (len(spans), 0.0)
    return sorted(TYPOLOGY_ROWS, key=key)


def _draw_typology_panel(ax, span, rows, best, segments, xmax) -> list[dict]:
    import numpy as np
    from edca_code.scripts.core.visualize import _GROUP_COLORS

    n_rows = len(rows)
    y = np.arange(n_rows)
    for i, (_label, _family, group) in enumerate(rows):
        ax.axhspan(i - 0.5, i + 0.5, color=_GROUP_COLORS.get(group, "#FFFFFF"), zorder=0)
    left = np.zeros(n_rows)
    for col, color, _lab in segments:
        vals = np.array([
            float(pd.to_numeric(best[span][family][col], errors="coerce") or 0.0) if family in best[span] else 0.0
            for _l, family, _g in rows
        ])
        ax.barh(y, vals, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.3, zorder=2)
        left += vals
    records = []
    for i, (label, family, _group) in enumerate(rows):
        if family in best[span]:
            ax.text(left[i] + xmax * 0.012, i, f"{left[i]:,.0f}", va="center", ha="left",
                    fontsize=8.2, fontweight="bold", color="#333333", zorder=3)
            records.append({"span_m": span, "typology": label, "assembly_family": family,
                            "carbon_kgCO2e_per_m2_excl_lateral": round(float(left[i]), 2),
                            "system_variant": best[span][family].get("system_variant", "")})
    ax.set_title(f"{span:g} m span", fontsize=12, fontweight="bold", loc="left")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45, color="#CCCCCC", zorder=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Embodied carbon (kgCO2e / m2 GFA)", fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, xmax)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, _f, _g in rows], fontsize=8.6)
    return records


def plot_typology_charts(sweep: Path, spans: list[float], height: float, out_dir: Path) -> list[Path]:
    """Lowest-carbon verified design per typology.

    Writes one chart per span plus a side-by-side grid.  Every chart has the same twelve rows,
    sorted by lowest carbon at the first span (rows with no design there follow), and the same
    x range, so charts can be compared directly.  A typology with no design is left blank.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from edca_code.scripts.core.visualize import _comp_mat_segments

    summaries = {
        span: pd.read_csv(point_dir(sweep, span, height) / "summary_assemblies_ranked.csv", low_memory=False)
        for span in spans
    }
    combined = pd.concat(summaries.values(), ignore_index=True)
    numeric = combined.copy()
    for column in numeric.columns:
        if "_carbon_" in column and column.endswith("_per_m2"):
            numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    segments = _comp_mat_segments(numeric, exclude_lateral=True)
    seg_cols = [c for c, _color, _label in segments]
    best = {span: best_design_per_typology(summary, seg_cols) for span, summary in summaries.items()}
    totals = [float(sum(row[c] for c in seg_cols)) for per_span in best.values() for row in per_span.values()]
    xmax = (max(totals) if totals else 100.0) * 1.12 + 5.0
    rows = _order_rows(best, seg_cols, spans)
    handles = [mpatches.Patch(color=color, label=label) for _c, color, label in segments]
    n_rows = len(rows)
    subtitle = f"excluding lateral; {height:g} m floor-to-floor; rows sorted by lowest carbon at {spans[0]:g} m"
    out_dir.mkdir(parents=True, exist_ok=True)
    written, records = [], []

    def finish(fig, path, title, right):
        fig.legend(handles=handles, loc="center right", fontsize=7.6, title="Component / material",
                   title_fontsize=8, framealpha=0.95, edgecolor="#CCCCCC")
        fig.suptitle(title, fontsize=12.5, fontweight="bold", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, right, 0.94))
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(path)

    for span in spans:
        fig, ax = plt.subplots(figsize=(12.6, 0.62 * n_rows + 2.4), facecolor="white")
        records += _draw_typology_panel(ax, span, rows, best, segments, xmax)
        finish(fig, out_dir / f"typology_lowest_carbon_{span:g}m.png",
               f"Lowest-carbon verified design per typology, {span:g} m span ({subtitle})", 0.78)

    fig, axes = plt.subplots(1, len(spans), figsize=(5.6 * len(spans) + 3.2, 0.62 * n_rows + 2.6),
                             sharex=True, sharey=True, facecolor="white")
    for ax, span in zip(axes if len(spans) > 1 else [axes], spans):
        _draw_typology_panel(ax, span, rows, best, segments, xmax)
    finish(fig, out_dir / ("typology_comparison_grid_" + "_".join(f"{x:g}m" for x in spans) + ".png"),
           f"Lowest-carbon verified design per typology at {', '.join(f'{x:g}' for x in spans)} m spans ({subtitle})", 0.88)
    pd.DataFrame(records).to_csv(out_dir / "typology_lowest_carbon_by_span.csv", index=False)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=ROOT / "outputs/geometry_sweep")
    parser.add_argument("--span", type=float, nargs="+", default=[6.0],
                        help="Span(s) in metres. With several spans each gets its own span_<S>m subfolder.")
    parser.add_argument("--height", type=float, default=5.0, help="Baseline floor-to-floor height (m).")
    parser.add_argument("--optima-spans", type=float, nargs="*", default=[6.0, 8.0],
                        help="Spans (m) whose lowest-carbon option per floor type is marked on the "
                             "coloured distribution chart. Empty to skip. Default: 6 8.")
    parser.add_argument("--optima-sets", nargs="*", default=["6,8,10", "6,8", "6,10"],
                        help="Span sets for the pipeline-style box plot with lowest-carbon markers, "
                             "e.g. 6,8,10 6,8 6,10 (one chart each). Empty to skip.")
    parser.add_argument("--grid-spans", type=float, nargs="*", default=[6.0, 8.0, 10.0],
                        help="Spans (m) for the twelve-typology charts (one chart per span plus a side-by-side grid; rows sorted by the first span). Empty to skip. "
                             "Default: 6 8 10.")
    parser.add_argument("--out", type=Path, default=ROOT / "figures/baseline_run")
    args = parser.parse_args()

    from edca_code.scripts.core.reporting_legacy import plot_carbon_distribution_by_type
    from edca_code.scripts.core.visualize import write_selected_typology_comparison_charts

    for span in dict.fromkeys(args.span):
        point = point_dir(args.sweep, span, args.height)
        out = args.out if len(set(args.span)) == 1 else args.out / f"span_{span:g}m"
        out.mkdir(parents=True, exist_ok=True)
        print(f"Using sweep point {point.name} -> {out}")

        assemblies = pd.read_csv(point / "summary_assemblies_ranked.csv", low_memory=False)
        charts = write_selected_typology_comparison_charts(assemblies, out)
        print(f"  typology charts: {', '.join(p.name for p in charts.values()) or 'none (no matching typologies)'}")

        floors = pd.read_csv(point / "components/floor/candidates_floor.csv", low_memory=False)
        if "pass_overall" in floors.columns:
            floors = floors.loc[floors["pass_overall"].astype(str).str.lower().isin({"true", "1"})]
        box = plot_carbon_distribution_by_type(floors, out)
        print(f"  distribution chart: {', '.join(p.name for p in box.values()) or 'none'}")
        coloured = plot_distribution_by_category(floors, out / "carbon_distribution_by_type_coloured_by_category.png")
        print(f"  coloured distribution chart: {coloured.name if coloured else 'none'}")

    if args.optima_spans:
        optima, floors_by_span = {}, {}
        for span in dict.fromkeys(args.optima_spans):
            point = point_dir(args.sweep, span, args.height)
            floors = pd.read_csv(point / "components/floor/candidates_floor.csv", low_memory=False)
            if "pass_overall" in floors.columns:
                floors = floors.loc[floors["pass_overall"].astype(str).str.lower().isin({"true", "1"})]
            floors_by_span[span] = floors
            optima[span] = lowest_per_type(floors)
        # Boxes: the candidates passing at the longest marked span (they also pass at shorter ones).
        reference = floors_by_span[max(floors_by_span)]
        spans_label = "_".join(f"{s:g}m" for s in optima)
        args.out.mkdir(parents=True, exist_ok=True)
        marked = plot_distribution_by_category(
            reference, args.out / f"carbon_distribution_by_type_coloured_with_optima_{spans_label}.png", optima=optima)
        print(f"Optima chart ({', '.join(f'{s:g} m' for s in optima)}; boxes = options passing at "
              f"{max(floors_by_span):g} m): {marked.name if marked else 'none'}")

    if args.optima_sets:
        sets = [[float(x) for x in item.split(",") if x.strip()] for item in args.optima_sets]
        needed = sorted({x for st in sets for x in st})
        passing, everything = {}, None
        for span in needed:
            point = point_dir(args.sweep, span, args.height)
            cand = pd.read_csv(point / "components/floor/candidates_floor.csv", low_memory=False)
            if span == max(needed):
                everything = cand           # all candidates; the set does not depend on span
            if "pass_overall" in cand.columns:
                cand = cand.loc[cand["pass_overall"].astype(str).str.lower().isin({"true", "1"})]
            passing[span] = lowest_per_type(cand)
        args.out.mkdir(parents=True, exist_ok=True)
        base = plot_distribution_clean(everything, args.out / "carbon_distribution_by_type_clean.png")
        print(f"Box plot (no markers): {base.name if base else 'none'}")
        for st in sets:
            name = "carbon_distribution_by_type_optima_" + "_".join(f"{x:g}m" for x in st) + ".png"
            done = plot_distribution_clean(everything, args.out / name, optima={x: passing[x] for x in st})
            print(f"Box plot with {', '.join(f'{x:g} m' for x in st)} optima: {done.name if done else 'none'}")

    if args.grid_spans:
        spans = list(dict.fromkeys(args.grid_spans))
        paths = plot_typology_charts(args.sweep, spans, args.height, args.out)
        print(f"Typology charts ({', '.join(f'{x:g} m' for x in spans)}): {', '.join(p.name for p in paths)}")


if __name__ == "__main__":
    main()
