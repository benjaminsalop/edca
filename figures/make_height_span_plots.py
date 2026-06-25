#!/usr/bin/env python3
"""
make_height_span_plots.py

Run from your EDCA project folder. The script scans outputs/edca_run for span and
height runs, merges the summary CSVs, and creates height/span embodied-carbon
plots.

Typical use:
    python make_height_span_plots.py

Optional:
    python make_height_span_plots.py --base outputs/edca_run --out figures/height_span_carbon
    python make_height_span_plots.py --carbon-max 300 --exclude-regex "clt.*steel|steel.*clt"

Expected run folders can look like:
    outputs/edca_run/2m/
    outputs/edca_run/3m/
    outputs/edca_run/h3.0/
    outputs/edca_run/h3.5/

The script is intentionally defensive: it searches recursively for summary CSVs
and skips folders it cannot parse.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_NAME_PATTERNS = [
    "summary_ranked_all",
    "summary_lowest_overall",
    "summary_lowest_per_type",
    "summary_lowest_per_material",
]


def clean_name(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


def parse_span(text: str) -> Optional[float]:
    patterns = [
        r"(?:^|[_/\\-])span[_-]?(\d+(?:\.\d+)?)m?",
        r"^(\d+(?:\.\d+)?)m$",
        r"^(\d+(?:\.\d+)?)$",
        r"(\d+(?:\.\d+)?)m(?:$|[_/\\-])",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def parse_height(text: str) -> Optional[float]:
    m = re.search(r"(?:^|[_/\\-])h(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def candidate_csvs(folder: Path) -> list[Path]:
    candidates = []
    for csv in folder.rglob("*.csv"):
        name = csv.name.lower()
        if any(p in name for p in CSV_NAME_PATTERNS):
            candidates.append(csv)
    def priority(p: Path) -> tuple[int, int, str]:
        name = p.name.lower()
        for i, pat in enumerate(CSV_NAME_PATTERNS):
            if pat in name:
                return (i, len(str(p)), str(p))
        return (999, len(str(p)), str(p))
    return sorted(candidates, key=priority)


def choose_csv(folder: Path) -> Optional[Path]:
    cs = candidate_csvs(folder)
    return cs[0] if cs else None


def choose_carbon(df: pd.DataFrame, exclude_lateral: bool) -> pd.Series:
    if exclude_lateral and {"total_embodied_carbon_per_m2", "lateral_carbon_per_m2"}.issubset(df.columns):
        return pd.to_numeric(df["total_embodied_carbon_per_m2"], errors="coerce") - pd.to_numeric(df["lateral_carbon_per_m2"], errors="coerce").fillna(0)
    for col in [
        "gravity_embodied_carbon_per_m2",
        "total_no_lateral_carbon_per_m2",
        "total_embodied_carbon_no_lateral_per_m2",
        "total_embodied_carbon_per_m2",
        "carbon_per_m2",
        "embodied_carbon_per_m2",
        "floor_carbon_per_m2",
    ]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    raise ValueError("No usable carbon column found.")


def load_runs(base: Path, exclude_lateral: bool, exclude_regex: str | None) -> pd.DataFrame:
    frames = []
    if not base.exists():
        raise FileNotFoundError(f"Base folder not found: {base.resolve()}")

    for folder in sorted([p for p in base.iterdir() if p.is_dir()]):
        csv = choose_csv(folder)
        if csv is None:
            continue
        try:
            df = pd.read_csv(csv)
        except Exception as exc:
            print(f"Skipping {csv}: {exc}")
            continue
        if df.empty:
            continue

        df = df.copy()
        df["_source_file"] = str(csv)
        df["_source_folder"] = str(folder)
        df["height_m"] = parse_height(folder.name) or parse_height(csv.name) or parse_height(str(csv))

        if "demand_span_m" in df.columns:
            df["span_m"] = pd.to_numeric(df["demand_span_m"], errors="coerce")
        else:
            df["span_m"] = parse_span(folder.name) or parse_span(csv.name) or parse_span(str(csv))

        try:
            df["carbon_kgco2e_m2"] = choose_carbon(df, exclude_lateral=exclude_lateral)
        except Exception as exc:
            print(f"Skipping {csv}: {exc}")
            continue

        for col in [
            "floor_carbon_per_m2",
            "beam_carbon_per_m2",
            "secondary_beam_carbon_per_m2",
            "column_carbon_per_m2",
            "lateral_carbon_per_m2",
        ]:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        df["frame_carbon_per_m2"] = df["beam_carbon_per_m2"] + df["secondary_beam_carbon_per_m2"] + df["column_carbon_per_m2"]
        df["gravity_carbon_per_m2"] = df["floor_carbon_per_m2"] + df["frame_carbon_per_m2"]

        if "assembly_family" not in df.columns:
            df["assembly_family"] = df.get("structural_class", df.get("floor_type", "Unknown assembly"))
        if "floor_type" not in df.columns:
            df["floor_type"] = df.get("floor_category", "Unknown type")
        if "structural_class" not in df.columns:
            df["structural_class"] = df["assembly_family"]

        frames.append(df)
        print(f"Loaded {len(df):>5} rows from {csv}")

    if not frames:
        raise RuntimeError(f"No summary CSVs found under {base.resolve()}")
    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.dropna(subset=["span_m", "carbon_kgco2e_m2"])

    if exclude_regex:
        mask = all_df["assembly_family"].astype(str).str.contains(exclude_regex, case=False, regex=True, na=False)
        print(f"Excluding {int(mask.sum())} rows matching regex: {exclude_regex}")
        all_df = all_df[~mask]

    return all_df


def apply_plot_filter(df: pd.DataFrame, carbon_max: float | None) -> pd.DataFrame:
    d = df.copy()
    if carbon_max is not None:
        d = d[d["carbon_kgco2e_m2"] <= carbon_max]
    return d


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def lowest_by(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.sort_values("carbon_kgco2e_m2").groupby(keys, as_index=False).first()


def plot_lowest_carbon_vs_span_by_height(df: pd.DataFrame, out: Path, carbon_max: float | None) -> None:
    d = apply_plot_filter(df, carbon_max)
    best = lowest_by(d, ["height_m", "span_m"]).sort_values(["height_m", "span_m"])
    plt.figure(figsize=(11, 6))
    for h, g in best.groupby("height_m", dropna=False):
        label = "height unknown" if pd.isna(h) else f"h{h:.1f} m"
        plt.plot(g["span_m"], g["carbon_kgco2e_m2"], marker="o", label=label)
    plt.title("Lowest embodied carbon vs span by floor-to-floor height")
    plt.xlabel("Span (m)")
    plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Height")
    savefig(out / "01_lowest_carbon_vs_span_by_height.png")


def plot_lowest_carbon_vs_height_by_span(df: pd.DataFrame, out: Path, carbon_max: float | None) -> None:
    d = apply_plot_filter(df, carbon_max)
    best = lowest_by(d, ["height_m", "span_m"]).sort_values(["span_m", "height_m"])
    spans = sorted(best["span_m"].dropna().unique())
    if len(spans) > 9:
        desired = [4, 6, 8, 10, 12, 14, 16, 18, 20]
        spans = [s for s in desired if s in spans]
    plt.figure(figsize=(11, 6))
    for s in spans:
        g = best[best["span_m"] == s]
        plt.plot(g["height_m"], g["carbon_kgco2e_m2"], marker="o", label=f"{s:g} m span")
    plt.title("Lowest embodied carbon vs floor-to-floor height by span")
    plt.xlabel("Floor-to-floor height (m)")
    plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Span", ncol=2)
    savefig(out / "02_lowest_carbon_vs_height_by_span.png")


def plot_heatmap(df: pd.DataFrame, out: Path, carbon_max: float | None) -> None:
    d = apply_plot_filter(df, carbon_max)
    best = lowest_by(d, ["height_m", "span_m"])
    pivot = best.pivot_table(index="height_m", columns="span_m", values="carbon_kgco2e_m2", aggfunc="min").sort_index()
    plt.figure(figsize=(12, 5))
    im = plt.imshow(pivot.values, aspect="auto", origin="lower")
    plt.colorbar(im, label="kgCO₂e / m² GFA")
    plt.xticks(np.arange(len(pivot.columns)), [f"{c:g}" for c in pivot.columns], rotation=45, ha="right")
    plt.yticks(np.arange(len(pivot.index)), [f"{i:.1f}" for i in pivot.index])
    plt.title("Lowest embodied carbon across span and floor-to-floor height")
    plt.xlabel("Span (m)")
    plt.ylabel("Floor-to-floor height (m)")
    savefig(out / "03_heatmap_lowest_carbon_span_height.png")


def plot_winner_map(df: pd.DataFrame, out: Path, carbon_max: float | None) -> None:
    d = apply_plot_filter(df, carbon_max)
    best = lowest_by(d, ["height_m", "span_m"])
    winner = best.pivot_table(index="height_m", columns="span_m", values="assembly_family", aggfunc="first").sort_index()
    out_csv = out / "04_winner_map_lowest_assembly_span_height.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    winner.to_csv(out_csv)
    print(f"Saved {out_csv}")

    categories = sorted([c for c in pd.unique(winner.values.ravel()) if isinstance(c, str)])
    cat_to_int = {c: i for i, c in enumerate(categories)}
    encoded = winner.replace(cat_to_int).apply(pd.to_numeric, errors="coerce")

    plt.figure(figsize=(13, 5))
    im = plt.imshow(encoded.values, aspect="auto", origin="lower")
    cbar = plt.colorbar(im)
    cbar.set_ticks(list(cat_to_int.values()))
    cbar.set_ticklabels([c[:35] for c in cat_to_int.keys()])
    plt.xticks(np.arange(len(winner.columns)), [f"{c:g}" for c in winner.columns], rotation=45, ha="right")
    plt.yticks(np.arange(len(winner.index)), [f"{i:.1f}" for i in winner.index])
    plt.title("Lowest-carbon assembly family by span and height")
    plt.xlabel("Span (m)")
    plt.ylabel("Floor-to-floor height (m)")
    savefig(out / "04_winner_map_lowest_assembly_span_height.png")


def plot_floor_frame_lateral_by_height(df: pd.DataFrame, out: Path, carbon_max: float | None) -> None:
    d = apply_plot_filter(df, carbon_max)
    best = lowest_by(d, ["height_m", "span_m"])
    grouped = best.groupby("height_m", as_index=False)[["floor_carbon_per_m2", "frame_carbon_per_m2", "lateral_carbon_per_m2"]].mean().sort_values("height_m")
    x = np.arange(len(grouped))
    bottom = np.zeros(len(grouped))
    plt.figure(figsize=(10, 6))
    for col, label in [("floor_carbon_per_m2", "Floor"), ("frame_carbon_per_m2", "Frame"), ("lateral_carbon_per_m2", "Lateral")]:
        vals = grouped[col].values
        plt.bar(x, vals, bottom=bottom, label=label)
        bottom += vals
    plt.xticks(x, [f"h{h:.1f}" for h in grouped["height_m"]])
    plt.title("Average floor, frame, and lateral contribution by height")
    plt.xlabel("Floor-to-floor height")
    plt.ylabel("Embodied carbon (kgCO₂e / m² GFA)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    savefig(out / "05_floor_frame_lateral_contribution_by_height.png")


def plot_family_lines_by_height(df: pd.DataFrame, out: Path, carbon_max: float | None, top_n: int) -> None:
    d = apply_plot_filter(df, carbon_max)
    family_order = d.groupby("assembly_family")["carbon_kgco2e_m2"].min().sort_values().head(top_n).index.tolist()
    d = d[d["assembly_family"].isin(family_order)]
    best = lowest_by(d, ["height_m", "span_m", "assembly_family"]).sort_values(["height_m", "assembly_family", "span_m"])
    for h, gh in best.groupby("height_m", dropna=False):
        plt.figure(figsize=(11, 6))
        for fam, gf in gh.groupby("assembly_family"):
            plt.plot(gf["span_m"], gf["carbon_kgco2e_m2"], marker="o", label=fam)
        label_h = "unknown" if pd.isna(h) else f"{h:.1f} m"
        plt.title(f"Embodied carbon vs span by assembly family — h{label_h}")
        plt.xlabel("Span (m)")
        plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        savefig(out / f"06_carbon_vs_span_by_assembly_family_h{clean_name(label_h)}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="outputs/edca_run", help="EDCA output root to scan")
    parser.add_argument("--out", default="figures/height_span_carbon", help="Output figure folder")
    parser.add_argument("--include-lateral", action="store_true", help="Use total embodied carbon including lateral")
    parser.add_argument("--carbon-max", type=float, default=300, help="Max carbon for main plots; use negative value to disable")
    parser.add_argument("--exclude-regex", default="clt.*steel|steel.*clt", help="Regex for assembly families to exclude; blank to disable")
    parser.add_argument("--top-n-families", type=int, default=8)
    args = parser.parse_args()

    base = Path(args.base)
    out = Path(args.out)
    carbon_max = None if args.carbon_max is not None and args.carbon_max < 0 else args.carbon_max
    exclude_regex = args.exclude_regex if args.exclude_regex.strip() else None

    df = load_runs(base, exclude_lateral=not args.include_lateral, exclude_regex=exclude_regex)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "merged_height_span_dataset.csv", index=False)
    print(f"Saved {out / 'merged_height_span_dataset.csv'}")

    print("Dataset summary")
    print("Rows:", len(df))
    print("Heights:", sorted(df["height_m"].dropna().unique()))
    print("Spans:", sorted(df["span_m"].dropna().unique()))

    plot_lowest_carbon_vs_span_by_height(df, out, carbon_max)
    plot_lowest_carbon_vs_height_by_span(df, out, carbon_max)
    plot_heatmap(df, out, carbon_max)
    plot_winner_map(df, out, carbon_max)
    plot_floor_frame_lateral_by_height(df, out, carbon_max)
    plot_family_lines_by_height(df, out, carbon_max, args.top_n_families)


if __name__ == "__main__":
    main()
