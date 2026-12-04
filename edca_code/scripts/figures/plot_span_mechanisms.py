#!/usr/bin/env python3
"""Three-panel figure: contrasting mechanisms of span sensitivity.

For each of three assembly families the lowest-carbon, eligible and
code-verified design at every swept span is taken from the geometry sweep
(``outputs/geometry_sweep/span_<S>m__height_<H>m/summary_assemblies_ranked.csv``,
written by ``scripts/run_geometry_sweep.py``).  Stacked bars show the gravity
carbon split into floor / primary beam / secondary beam / column (lateral is
excluded, as in the other span plots); the line is the frame fraction
(beams + columns) / gravity total on the right-hand axis.

Several panel sets (PRESETS) are drawn on every run, one figure each:

* ``classic``      waffle | CLT on steel | solid plank on steel
* ``glulam``       waffle | CLT on steel | CLT on glulam (same floor, timber frame)
* ``ptsteel``      waffle | CLT on steel | PT slab on steel frame
* ``compsteel``    waffle | composite deck on steel | CLT on timber
* ``rcframe``      waffle | CLT on steel | 2-way slab on concrete frame
* ``pt``           one PT slab, three support systems: concrete columns | concrete frame | steel frame

``--preset`` selects one (or ``all``); ``--family`` draws a custom set instead.
"""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SWEEP = ROOT / "outputs/geometry_sweep"
DEFAULT_OUT = ROOT / "figures/span_mechanisms"

SWEEP_POINT = re.compile(r"span_(\d+(?:\.\d+)?)m__height_(\d+(?:\.\d+)?)m")

COMPONENTS = [
    ("floor_carbon_per_m2", "Floor", "#4C72B0"),
    ("beam_carbon_per_m2", "Primary beam", "#DD8452"),
    ("secondary_beam_carbon_per_m2", "Secondary beam", "#55A868"),
    ("column_carbon_per_m2", "Column", "#C44E52"),
]
KEY_COLUMNS = ["assembly_family", "eligible_for_ranking", "code_verified"]

WAFFLE = ("Waffle Slab + Concrete Columns", "A.  Waffle Slab + Concrete Columns",
          "Beamless two-way slab — floor self-weight governs")
CLT_STEEL = ("Clt Floor + Steel Frame", "B.  CLT + Steel Frame",
             "One-way panel on steel secondary/primary beams — frame grows with span")
TITLE = "Contrasting mechanisms of span sensitivity across three assembly families"

# name -> (figure title, panels); a panel is (assembly_family, title, note).
PRESETS = {
    "classic": (TITLE, [
        WAFFLE, CLT_STEEL,
        ("Solid Plank + Steel Frame", "C.  Solid Plank + Steel Frame",
         "Tight (1.0 m) secondary-beam spacing — member count escalates with span"),
    ]),
    "glulam": (TITLE, [
        WAFFLE, CLT_STEEL,
        ("Clt Floor + Timber Frame", "C.  CLT + Timber (Glulam) Frame",
         "Same CLT floor on timber beams and columns — carbon stays low, but span capacity ends"),
    ]),
    "ptsteel": (TITLE, [
        WAFFLE, CLT_STEEL,
        ("Pt Slab + Steel Frame", "C.  PT Slab + Steel Frame",
         "PT slab on steel beams — frame share and carbon rise steadily; reaches 11 m"),
    ]),
    "compsteel": (TITLE, [
        WAFFLE,
        ("Composite Deck + Steel Frame", "B.  Composite Deck + Steel Frame",
         "Standard steel-frame floor — secondary and primary beams grow with span"),
        ("Clt Floor + Timber Frame", "C.  CLT + Timber (Glulam) Frame",
         "Same CLT floor on timber beams and columns — carbon stays low, but span capacity ends"),
    ]),
    "rcframe": (TITLE, [
        WAFFLE, CLT_STEEL,
        ("Two Way Slab + Concrete Frame", "C.  2-Way Slab + Concrete Frame",
         "RC beam-and-slab frame — primary beam carbon steps up sharply, then no design"),
    ]),
    "pt": ("Same PT slab, three support systems: the supporting structure sets the span sensitivity", [
        ("Pt Slab + Concrete Columns", "A.  PT Slab + Concrete Columns",
         "Beamless flat plate — slab thickens with span, frame share stays small"),
        ("Pt Slab + Concrete Frame", "B.  PT Slab + Concrete Frame",
         "RC beams carry the slab — beam carbon steps up sharply, then no design"),
        ("Pt Slab + Steel Frame", "C.  PT Slab + Steel Frame",
         "Steel beams extend the span — frame share and carbon rise steadily"),
    ]),
}
PRESET_FILENAMES = {
    "classic": "span_mechanisms_three_panel",       # original name kept
    "glulam": "span_mechanisms_waffle_clt_glulam",
    "ptsteel": "span_mechanisms_waffle_clt_ptsteel",
    "compsteel": "span_mechanisms_waffle_composite_clt_timber",
    "rcframe": "span_mechanisms_waffle_clt_rcframe",
    "pt": "span_mechanisms_pt_support_systems",
}


def as_true(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def load_sweep(path: Path, height: float | None) -> tuple[pd.DataFrame, float | None]:
    """Return gravity-component rows for every swept span at one height."""
    wanted = set(KEY_COLUMNS) | {c for c, _l, _k in COMPONENTS} | {"demand_span_m"}

    def read(csv: Path, span: float | None) -> pd.DataFrame:
        header = pd.read_csv(csv, nrows=0).columns
        frame = pd.read_csv(csv, usecols=[c for c in header if c in wanted], low_memory=False)
        if "demand_span_m" not in frame.columns:
            frame["demand_span_m"] = span
        return frame

    if path.is_file():
        return read(path, None), None

    points = []
    for folder in sorted(path.glob("span_*__height_*")):
        match = SWEEP_POINT.fullmatch(folder.name)
        csv = folder / "summary_assemblies_ranked.csv"
        if match and csv.exists():
            points.append((float(match.group(1)), float(match.group(2)), csv))
    if not points:
        raise FileNotFoundError(
            f"No span_<S>m__height_<H>m/summary_assemblies_ranked.csv found under {path}. "
            "Run run_scripts/run_geometry_sweep.zsh first, or pass --sweep <csv>."
        )
    heights = sorted({h for _s, h, _c in points})
    chosen = float(np.median(heights)) if height is None else min(heights, key=lambda h: abs(h - height))
    if height is not None and not np.isclose(chosen, height):
        print(f"[warn] Requested height {height:g} m is unavailable; using {chosen:g} m.")
    print(f"Using geometry sweep height {chosen:g} m (available: {', '.join(f'{h:g}' for h in heights)}).")
    frames = [read(csv, span) for span, h, csv in points if np.isclose(h, chosen)]
    return pd.concat(frames, ignore_index=True), chosen


def best_per_span(df: pd.DataFrame, family: str) -> pd.DataFrame:
    """Lowest gravity-carbon eligible, code-verified design per span."""
    missing = (set(KEY_COLUMNS) | {c for c, _l, _k in COMPONENTS}) - set(df.columns)
    if missing:
        raise ValueError(f"Sweep summaries lack: {', '.join(sorted(missing))}")
    sub = df.loc[
        df["assembly_family"].astype(str).eq(family)
        & as_true(df["eligible_for_ranking"])
        & as_true(df["code_verified"])
    ].copy()
    for col, _label, _color in COMPONENTS:
        sub[col] = pd.to_numeric(sub[col], errors="coerce").fillna(0.0)
    sub["demand_span_m"] = pd.to_numeric(sub["demand_span_m"], errors="coerce")
    sub = sub.dropna(subset=["demand_span_m"])
    sub["gravity_total"] = sub[[c for c, _l, _k in COMPONENTS]].sum(axis=1)
    sub = sub.loc[sub["gravity_total"] > 0]
    best = sub.sort_values(["demand_span_m", "gravity_total"]).groupby("demand_span_m", as_index=False).first()
    best["frame_fraction"] = 1.0 - best["floor_carbon_per_m2"] / best["gravity_total"]
    best["family"] = family
    return best


def draw(panels, data: dict[str, pd.DataFrame], spans: list[float], out_stem: Path, figure_title: str = TITLE,
         shared_y: bool = True) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.6), sharex=True)
    axes = np.atleast_1d(axes)
    # Same y-axis limits in every panel (the tallest stacked bar across all panels sets the top).
    y_top = max(
        (float(table[[c for c, _l, _k in COMPONENTS]].sum(axis=1).max()) for table in data.values() if not table.empty),
        default=1.0,
    ) * 1.06
    for index, (ax, (family, title, note)) in enumerate(zip(axes, panels)):
        best = data[family]
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        if best.empty:
            ax.text(0.5, 0.5, "No eligible, code-verified\ndesign at any swept span",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9, color="#666666")
        else:
            bottom = np.zeros(len(best))
            for col, label, color in COMPONENTS:
                ax.bar(best["demand_span_m"], best[col], bottom=bottom, width=0.65,
                       color=color, label=label, alpha=0.95)
                bottom += best[col].to_numpy()
            right = ax.twinx()
            right.plot(best["demand_span_m"], best["frame_fraction"], color="black", marker="o",
                       markersize=3.5, linewidth=1.4, label="Frame fraction (right axis)")
            right.set_ylim(0, 1.0)
            if index == len(panels) - 1:
                right.set_ylabel("Frame fraction", fontsize=9)
            else:
                right.set_yticklabels([])
            right.spines["top"].set_visible(False)
        ax.text(0.02, 0.97, "\n".join(textwrap.wrap(note, 52)), transform=ax.transAxes, fontsize=7.5,
                va="top", color="#444444")
        if shared_y:
            ax.set_ylim(0, y_top)
        ax.set_xlabel("Span (m)", fontsize=10)
        ax.set_xticks(spans)
        ax.grid(True, linestyle="-", linewidth=0.4, alpha=0.35)
        ax.spines["top"].set_visible(False)
        if index == 0:
            ax.set_ylabel("A1–A3 embodied carbon (kgCO₂e/m² GFA)", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _c, _l, color in COMPONENTS]
    labels = [label for _c, label, _k in COMPONENTS]
    handles.append(plt.Line2D([0], [0], color="black", marker="o", markersize=3.5))
    labels.append("Frame fraction (right axis)")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(figure_title, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for suffix in (".png", ".svg", ".pdf"):
        fig.savefig(out_stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=DEFAULT_SWEEP,
                        help="Geometry-sweep root (span_*m__height_*m folders) or a combined summary CSV.")
    parser.add_argument("--height", type=float, default=None,
                        help="Floor-to-floor height (m). Default: median sampled height.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--independent-y", action="store_true",
                        help="Let each panel choose its own y-axis limits (default: one shared range).")
    parser.add_argument("--preset", default="all", choices=["all", *PRESETS],
                        help="Panel set to draw (default: all of them, one figure each).")
    parser.add_argument("--family", action="append", default=[],
                        help="assembly_family to plot (repeatable; draws a custom figure instead of the presets).")
    args = parser.parse_args()

    if args.family:
        jobs = {"custom": (TITLE, [(f, f"{chr(65 + i)}.  {f}", "") for i, f in enumerate(args.family)])}
        filenames = {"custom": "span_mechanisms_custom"}
    else:
        names = list(PRESETS) if args.preset == "all" else [args.preset]
        jobs = {name: PRESETS[name] for name in names}
        filenames = PRESET_FILENAMES

    df, height = load_sweep(args.sweep, args.height)
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (title, panels) in jobs.items():
        data = {family: best_per_span(df, family) for family, _t, _n in panels}
        spans = sorted({float(s) for table in data.values() for s in table["demand_span_m"]})
        if not spans:
            present = sorted(df["assembly_family"].dropna().astype(str).unique()) if "assembly_family" in df else []
            print(f"[skip] {name}: none of {', '.join(f for f, _t, _n in panels)} has an eligible, code-verified "
                  f"design in the sweep ({len(present)} families present, e.g. {present[:4]}). Check that the sweep "
                  "used a control that admits them (run_geometry_sweep.zsh uses control_file_geometry_sweep.yaml).")
            continue
        stem = args.out / filenames[name]
        draw(panels, data, spans, stem, title, shared_y=not args.independent_y)
        pd.concat(data.values(), ignore_index=True).to_csv(stem.with_name(stem.name + "_data.csv"), index=False)
        written.append(stem.with_suffix(".png").name)
    if not written:
        raise ValueError("No span-mechanism figure could be drawn (see the [skip] messages above).")
    print(f"Wrote {', '.join(written)} to {args.out}" + (f" (height {height:g} m)" if height is not None else ""))


if __name__ == "__main__":
    main()
