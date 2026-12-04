#!/usr/bin/env python3
"""Raw vs final-adjusted weight-error charts, on the 421 scored observations of the V5.2 workbook.

Source: the ``All Observations`` sheet of ``Calibration_Industry_V5_2_FINAL.xlsx``.  Every row
carries the reference mass, the raw (uncalibrated) EDCA prediction and the final adjusted
prediction, so both versions of every chart use identical rows.  The sheet reproduces the
thesis tables exactly (421 observations; raw MdAPE 31.1% -> adjusted 19.3%; within +/-20%
40.6% -> 51.1%).

Three charts, each as uncalibrated, calibrated and side by side (same axes, one fixed colour
per material category):

1. weight parity by material category, all 421 observations (log axes)
2. category contributions to the weight error of each typology (stacked)
3. weight error per material category for each typology (grouped bars)

Charts 2 and 3 pool the cases of each source and structural typology and show the nine
sources of the thesis validation table.  Typology labels carry no source prefix; rows are
grouped by source with thin separators.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
WORKBOOK_NAME = "Calibration_Industry_V5_2_FINAL.xlsx"
DEFAULT_WORKBOOKS = [
    ROOT / "inputs/reference_workbooks" / WORKBOOK_NAME,
    ROOT / "outputs/superseded/industry_calibration_v5_2" / WORKBOOK_NAME,
    Path.home() / "Downloads" / WORKBOOK_NAME,
]
DEFAULT_OUT = ROOT / "figures/error_comparison"
OBSERVATIONS_SHEET = "All Observations"

# Sources of the thesis validation table (Table 6), in its order.
TABLE_SOURCES = ["Hart", "Warneford", "SEAOC", "Hawkins", "Kumar", "UCSB", "MKA", "Hafez", "Pierobon"]
CATEGORY_ORDER = ["concrete", "rebar", "steel", "wood"]
CATEGORY_COLORS = {"concrete": "#1f77b4", "rebar": "#d62728", "steel": "#8c564b", "wood": "#e377c2"}
MATERIAL_TO_CATEGORY = {
    "Concrete": "concrete", "Rebar": "rebar", "Structural Steel": "steel", "Metal Deck": "steel", "Timber": "wood",
}
VERSIONS = [("uncalibrated", "Uncalibrated", "ref_t", "uncal_t"),
            ("calibrated", "Calibrated", "ref_t", "cal_t")]
X_CLIP = (-100.0, 150.0)          # shared x range (percent) for the error charts


def find_workbook(explicit: Path | None) -> Path:
    for candidate in ([explicit] if explicit else DEFAULT_WORKBOOKS):
        if candidate and candidate.exists():
            return candidate
    tried = [str(explicit)] if explicit else [str(p) for p in DEFAULT_WORKBOOKS]
    raise FileNotFoundError(
        f"{WORKBOOK_NAME} not found (looked in: " + ", ".join(tried) + "). "
        "Copy it to inputs/reference_workbooks/ or pass --workbook <path>."
    )


def compact_typology(system: str) -> str:
    """'Timber CLT Floor, Timber Primary Beams, ...' -> 'CLT / timber frame'."""
    parts = [p.strip() for p in str(system).split(",") if p.strip()]
    if not parts:
        return "unknown typology"
    floor_names = {
        "CIP 2-Way Slab Floor": "2-way slab", "CIP Flat Slab Floor": "flat slab",
        "CIP Drop-Panel Slab Floor": "drop-panel slab", "CIP PT Flat Slab Floor": "PT flat slab",
        "CIP Solid Slab Floor": "solid slab", "Composite Deck Floor": "composite deck",
        "Timber CLT Floor": "CLT", "Precast Hollowcore Floor": "hollowcore",
        "Precast Solid Plank Floor": "solid plank",
    }
    floor = floor_names.get(parts[0], re.sub(r"^CIP\s+|\s+Floor$", "", parts[0]).lower())

    def material(token: str) -> str:
        word = token.split()[0]
        return "RC" if word.upper() == "RC" else word.lower()

    beams = [material(p) for p in parts[1:] if "Beam" in p]
    columns = [material(p) for p in parts[1:] if "Col" in p]
    if not columns and not beams:
        return floor
    column = columns[0] if columns else beams[0]
    if not beams:
        frame = f"{column} columns"
    elif set(beams) == {column}:
        frame = f"{column} frame"
    else:
        frame = f"{beams[0]} beams / {column} columns"
    return f"{floor} / {frame}"


def load_rows(workbook: Path) -> pd.DataFrame:
    obs = pd.read_excel(workbook, sheet_name=OBSERVATIONS_SHEET)
    for column in ("reference_t", "raw_prediction_t", "calibrated_prediction_t"):
        obs[column] = pd.to_numeric(obs[column], errors="coerce")
    obs = obs.dropna(subset=["reference_t", "raw_prediction_t", "calibrated_prediction_t"])
    obs = obs[obs["reference_t"].abs() > 1e-12].copy()
    out = pd.DataFrame({
        "author": obs["source"].astype(str),
        "split": obs["split"].astype(str).str.upper(),
        "case_id": obs["case_id"].astype(str),
        "component": obs["component"].astype(str),
        "material": obs["material"].astype(str),
        "ref_t": obs["reference_t"].astype(float),
        "uncal_t": obs["raw_prediction_t"].astype(float),
        "cal_t": obs["calibrated_prediction_t"].astype(float),
    })
    out["category"] = out["material"].map(MATERIAL_TO_CATEGORY).fillna("other")
    out["label"] = [compact_typology(s) for s in obs["structural_system"]]
    out["project"] = out["label"]            # pooling key: all cases of a source and typology
    out["factor"] = out["cal_t"] / out["uncal_t"].replace(0, np.nan)
    out["author_order"] = out["author"].map({a: i for i, a in enumerate(TABLE_SOURCES)}).fillna(99)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def option_order(rows: pd.DataFrame) -> pd.DataFrame:
    options = rows[["author", "author_order", "project", "label"]].drop_duplicates()
    return options.sort_values(["author_order", "label", "project"]).reset_index(drop=True)


def contribution_table(rows: pd.DataFrame, tool_col: str) -> pd.DataFrame:
    """Percentage-point contribution of each category to each option's total weight error."""
    total_ref = rows.groupby(["author", "project"])["ref_t"].sum().rename("option_ref_t")
    cat = rows.groupby(["author", "project", "category"], as_index=False)[["ref_t", tool_col]].sum()
    cat = cat.merge(total_ref.reset_index(), on=["author", "project"])
    cat["value"] = 100.0 * (cat[tool_col] - cat["ref_t"]) / cat["option_ref_t"]
    return cat


def category_error_table(rows: pd.DataFrame, tool_col: str) -> pd.DataFrame:
    cat = rows.groupby(["author", "project", "category"], as_index=False)[["ref_t", tool_col]].sum()
    cat = cat[cat["ref_t"].abs() > 1e-12]
    cat["value"] = 100.0 * (cat[tool_col] - cat["ref_t"]) / cat["ref_t"]
    return cat


# --------------------------------------------------------------------------------------
# drawing helpers
# --------------------------------------------------------------------------------------
def legend_handles(categories: list[str]) -> list:
    return [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[c], label=c) for c in categories]


def separators(ax, options: pd.DataFrame) -> None:
    authors = options["author"].tolist()
    for i in range(1, len(authors)):
        if authors[i] != authors[i - 1]:
            ax.axhline(i - 0.5, color="#BBBBBB", linewidth=0.8, zorder=0)


def finish_error_axis(ax, options: pd.DataFrame, show_labels: bool) -> None:
    ax.axvline(0, color="#333333", linewidth=0.9, zorder=1)
    ax.set_xlim(*X_CLIP)
    ax.set_ylim(len(options) - 0.5, -0.5)
    ax.set_yticks(np.arange(len(options)))
    ax.set_yticklabels(options["label"].tolist(), fontsize=8)
    if not show_labels:
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    separators(ax, options)


def draw_contributions(ax, table: pd.DataFrame, options: pd.DataFrame, categories: list[str], title: str,
                       show_labels: bool = True) -> None:
    index = {(r.author, r.project): i for i, r in enumerate(options.itertuples())}
    n = len(options)
    pos_left, neg_left = np.zeros(n), np.zeros(n)
    for category in categories:
        values = np.zeros(n)
        for row in table[table["category"] == category].itertuples():
            values[index[(row.author, row.project)]] += row.value
        pos, neg = np.where(values > 0, values, 0.0), np.where(values < 0, values, 0.0)
        ax.barh(np.arange(n), pos, left=pos_left, height=0.72, color=CATEGORY_COLORS[category], zorder=2)
        ax.barh(np.arange(n), neg, left=neg_left, height=0.72, color=CATEGORY_COLORS[category], zorder=2)
        pos_left += pos
        neg_left += neg
    for i, total in enumerate(pos_left + neg_left):
        clipped = total < X_CLIP[0] or total > X_CLIP[1]
        x = float(np.clip(total, X_CLIP[0] + 2, X_CLIP[1] - 2))
        ha = "left" if total >= 0 and not clipped else "right" if total < 0 and not clipped else ("left" if total >= 0 else "right")
        offset = 1.0 if total >= 0 else -1.0
        ax.text(x + (0 if clipped else offset), i, f"{total:+.0f}%" + (" ▶" if total > X_CLIP[1] else " ◀" if total < X_CLIP[0] else ""),
                va="center", ha="right" if clipped else ha, fontsize=7.5, fontweight="bold", zorder=3)
    finish_error_axis(ax, options, show_labels)
    ax.set_xlabel("Contribution to total weight error\n(percentage points of reference option weight)", fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")


def draw_category_errors(ax, table: pd.DataFrame, options: pd.DataFrame, categories: list[str], title: str,
                         show_labels: bool = True) -> None:
    index = {(r.author, r.project): i for i, r in enumerate(options.itertuples())}
    n = len(options)
    bar_h = min(0.8 / max(1, len(categories)), 0.2)
    offsets = (np.arange(len(categories)) - (len(categories) - 1) / 2.0) * bar_h
    for k, category in enumerate(categories):
        values = np.full(n, np.nan)
        for row in table[table["category"] == category].itertuples():
            values[index[(row.author, row.project)]] = row.value
        present = ~np.isnan(values)
        ax.barh(np.arange(n)[present] + offsets[k], values[present], height=bar_h,
                color=CATEGORY_COLORS[category], zorder=2)
        for i in np.where(present & ((values < X_CLIP[0]) | (values > X_CLIP[1])))[0]:
            edge = X_CLIP[1] if values[i] > 0 else X_CLIP[0]
            ax.text(edge, i + offsets[k], f"{values[i]:+.0f}%", va="center", ha="right" if values[i] > 0 else "left",
                    fontsize=6.5, color="white", fontweight="bold", zorder=3)
    finish_error_axis(ax, options, show_labels)
    ax.set_xlabel("Component weight error: 100 × (tool − reference) / reference (%)", fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")
    return path


# --------------------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------------------
def stats_text(rows: pd.DataFrame, tool_col: str) -> str:
    e = 100 * (rows[tool_col] - rows["ref_t"]) / rows["ref_t"]
    return (f"n = {len(rows)}\nMdAPE {e.abs().median():.1f}%\nbias {e.mean():+.1f}%\n"
            f"within ±20%: {(e.abs() <= 20).mean() * 100:.1f}%")


def parity_charts(rows: pd.DataFrame, out: Path) -> None:
    both = rows[(rows["uncal_t"] > 0) & (rows["cal_t"] > 0)]
    low = float(min(both[["ref_t", "uncal_t", "cal_t"]].min())) * 0.7
    high = float(max(both[["ref_t", "uncal_t", "cal_t"]].max())) * 1.4
    categories = [c for c in CATEGORY_ORDER if c in set(rows["category"])]

    def draw(ax, tool_col: str, title: str) -> None:
        for category in categories:
            sub = both[both["category"] == category]
            color = CATEGORY_COLORS[category]
            dev = sub[sub["split"] == "DEVELOPMENT"]
            hold = sub[sub["split"] == "HOLDOUT"]
            skip = sub[~sub["split"].isin(["DEVELOPMENT", "HOLDOUT"])]
            ax.scatter(dev["ref_t"], dev[tool_col], s=26, color=color, alpha=0.75, linewidths=0, zorder=3)
            ax.scatter(hold["ref_t"], hold[tool_col], s=46, facecolors="none", edgecolors=color, linewidths=1.4, zorder=4)
            ax.scatter(skip["ref_t"], skip[tool_col], s=22, marker="x", color=color, alpha=0.45, linewidths=0.9, zorder=2)
        ax.plot([low, high], [low, high], linestyle="--", color="#333333", linewidth=1.1, zorder=1)
        for factor in (0.8, 1.2):                      # ±20% band
            ax.plot([low, high], [low * factor, high * factor], color="#999999", linewidth=0.7, linestyle=":", zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.grid(True, which="major", alpha=0.3)
        ax.set_xlabel("Reference weight (t)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.text(0.98, 0.03, stats_text(rows, tool_col), transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))

    handles = legend_handles(categories) + [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777", markeredgecolor="none", label="development source"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#555555", label="hold-out source"),
        plt.Line2D([0], [0], marker="x", color="#777777", linestyle="none", label="a-priori excluded (scope)"),
    ]
    for key, title, _r, tool in VERSIONS:
        fig, ax = plt.subplots(figsize=(8, 7.6))
        draw(ax, tool, f"Weight parity, {title.lower()}: colour = material category")
        ax.set_ylabel("Tool weight (t)")
        ax.legend(handles=handles, title="Component category", fontsize=8, frameon=False, loc="upper left")
        save(fig, out / f"weight_parity_by_category_{key}.png")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), sharex=True, sharey=True)
    for ax, (key, title, _r, tool) in zip(axes, VERSIONS):
        draw(ax, tool, f"{title}: colour = material category")
    axes[0].set_ylabel("Tool weight (t)")
    axes[0].legend(handles=handles, title="Component category", fontsize=8, frameon=False, loc="upper left")
    save(fig, out / "weight_parity_by_category_side_by_side.png")


def error_charts(rows: pd.DataFrame, out: Path, name: str, builder, drawer, xlabel_title: str) -> None:
    options = option_order(rows)
    tables = {key: builder(rows, tool) for key, _t, _r, tool in VERSIONS}
    present = set().union(*[set(t["category"]) for t in tables.values()])
    categories = [c for c in CATEGORY_ORDER if c in present]
    height = max(6.0, 0.4 * len(options) + 1.8)
    handles = legend_handles(categories)
    for key, title, _r, _tool in VERSIONS:
        fig, ax = plt.subplots(figsize=(12, height))
        drawer(ax, tables[key], options, categories, f"{xlabel_title}: {title.lower()}")
        ax.legend(handles=handles, fontsize=8, ncol=len(categories), loc="upper right", frameon=True)
        save(fig, out / f"{name}_{key}.png")
    fig, axes = plt.subplots(1, 2, figsize=(20, height))
    for i, (ax, (key, title, _r, _tool)) in enumerate(zip(axes, VERSIONS)):
        drawer(ax, tables[key], options, categories, title, show_labels=(i == 0))
    axes[0].legend(handles=handles, fontsize=8, ncol=len(categories), loc="upper right", frameon=True)
    fig.suptitle(xlabel_title, fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out / f"{name}_side_by_side.png")


def summary(rows: pd.DataFrame) -> str:
    def stats(col: str) -> str:
        e = 100 * (rows[col] - rows["ref_t"]) / rows["ref_t"]
        return (f"MdAPE {e.abs().median():.1f}%, bias {e.mean():+.1f}%, within ±10%: {(e.abs() <= 10).mean() * 100:.1f}%, "
                f"within ±20%: {(e.abs() <= 20).mean() * 100:.1f}%")
    return f"{len(rows)} observations | raw: {stats('uncal_t')} | adjusted: {stats('cal_t')}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=None,
                        help=f"{WORKBOOK_NAME} (default: inputs/reference_workbooks, outputs/superseded/industry_calibration_v5_2, ~/Downloads).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sources", nargs="+", default=TABLE_SOURCES,
                        help="Sources shown in the per-typology charts (default: the nine of the thesis table).")
    args = parser.parse_args()

    workbook = find_workbook(args.workbook)
    rows = load_rows(workbook)
    args.out.mkdir(parents=True, exist_ok=True)
    rows.drop(columns=["author_order", "project"]).to_csv(args.out / "error_comparison_rows.csv", index=False)
    print(f"Workbook: {workbook}\nAll sources: {summary(rows)}")

    parity_charts(rows, args.out)
    shown = rows[rows["author"].isin(args.sources)].copy()
    print(f"Per-typology charts: {len(shown)} observations from {len(args.sources)} sources")
    error_charts(shown, args.out, "category_contributions_by_typology", contribution_table, draw_contributions,
                 "Material/category contributions to weight error by typology")
    error_charts(shown, args.out, "project_errors_by_typology", category_error_table, draw_category_errors,
                 "Component weight error by typology")


if __name__ == "__main__":
    main()
