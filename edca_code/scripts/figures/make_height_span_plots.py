#!/usr/bin/env python3
"""
make_height_span_plots.py

Run from your EDCA project folder. The script scans outputs/edca_run for span and
height runs, merges the summary CSVs, and creates height/span embodied-carbon
plots.

Typical use:
    python -m edca_code.scripts.figures.make_height_span_plots --base outputs/geometry_sweep --out figures/geometry_sweep_enhanced --exclude-regex ''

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
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]

CSV_NAME_PATTERNS = [
    "summary_assemblies_ranked",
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
        # Current per-case summary exports suffix metrics with e.g.
        # ``__Office_EC``.  Treat those exactly like their unsuffixed peers.
        suffixed = next((name for name in df.columns if name.startswith(f"{col}__")), None)
        if suffixed is not None:
            return pd.to_numeric(df[suffixed], errors="coerce")
    raise ValueError("No usable carbon column found.")


def load_runs(
    base: Path,
    exclude_lateral: bool,
    exclude_regex: str | None,
    allow_span_mismatch: bool,
) -> pd.DataFrame:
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
        metadata_path = folder / "_sweep_metadata.json"
        metadata = {}
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                print(f"Ignoring invalid {metadata_path}: {exc}")
        df["height_m"] = metadata.get("floor_to_floor_height_m") or parse_height(folder.name) or parse_height(csv.name) or parse_height(str(csv))
        df["live_load"] = metadata.get("live_load", np.nan)
        df["occupancy"] = metadata.get("occupancy", "")
        df["load_pattern"] = metadata.get("load_pattern", df["occupancy"])
        df["pattern_sdl"] = metadata.get("pattern_sdl", np.nan)
        df["pattern_ll"] = metadata.get("pattern_ll", np.nan)

        if "demand_span_m" in df.columns:
            df["span_m"] = pd.to_numeric(df["demand_span_m"], errors="coerce")
            requested_span = metadata.get("span_m")
            observed_spans = sorted(df["span_m"].dropna().unique())
            if (
                requested_span is not None
                and observed_spans
                and not np.isclose(observed_spans, float(requested_span), rtol=0, atol=1e-6).all()
            ):
                message = (
                    f"{folder.name}: requested span {float(requested_span):g} m, but output reports "
                    f"{', '.join(f'{s:g}' for s in observed_spans)} m. "
                    "This normally means ONE_WAY_IRREGULAR pinned a separate geometry."
                )
                if not allow_span_mismatch:
                    raise ValueError(message + " Re-run the sweep without --respect-one-way-irregular.")
                print("WARNING:", message)
        else:
            df["span_m"] = metadata.get("span_m") or parse_span(folder.name) or parse_span(csv.name) or parse_span(str(csv))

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


def analysis_height(df: pd.DataFrame) -> float:
    """Use an observed central height for comparisons without duplication."""
    samples = sorted(df["height_m"].dropna().unique())
    return float(samples[len(samples) // 2])


def analysis_span(df: pd.DataFrame) -> float:
    """Use an observed central grid span for height-led comparisons."""
    samples = sorted(df["span_m"].dropna().unique())
    return float(samples[len(samples) // 2])


def at_reference_span(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Keep one span so changes in the height plots are not confounded by grid."""
    span = analysis_span(df)
    return df[np.isclose(pd.to_numeric(df["span_m"], errors="coerce"), span)].copy(), span


def baseline_load_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """Use the Office_EC baseline for height comparisons when load cases coexist."""
    if "load_pattern" not in df.columns:
        return df.copy()
    patterns = df["load_pattern"].fillna("").astype(str)
    return df[patterns.eq("Office_EC")].copy() if patterns.eq("Office_EC").any() else df.copy()


def at_reference_geometry(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Select the central sampled geometry for load-pattern comparisons."""
    d = df.dropna(subset=["span_m", "height_m"]).copy()
    if d.empty:
        raise ValueError("Load-pattern plots require span and height metadata")
    span, height = analysis_span(d), analysis_height(d)
    selected = d[np.isclose(d["span_m"], span) & np.isclose(d["height_m"], height)].copy()
    if not selected.empty:
        return selected, span, height
    # Fall back only for incomplete sweep grids.
    geometry = d.groupby(["span_m", "height_m"], dropna=False).size().sort_values(ascending=False)
    span, height = geometry.index[0]
    return d[np.isclose(d["span_m"], float(span)) & np.isclose(d["height_m"], float(height))].copy(), float(span), float(height)


def best_by(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    # The merged sweep has many optional output columns; copy first to avoid
    # pandas fragmentation warnings during repeated grouped selections.
    return df.copy().sort_values("carbon_kgco2e_m2").groupby(group_cols, as_index=False).first()


def total_mass(df: pd.DataFrame) -> pd.Series:
    cols = [
        f"total_{material}_mass_per_m2"
        for material in ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]
        if f"total_{material}_mass_per_m2" in df.columns
    ]
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) if cols else pd.Series(np.nan, index=df.index)


def component_mass(df: pd.DataFrame, prefix: str) -> pd.Series:
    """Sum all material masses belonging to one gravity-frame component."""
    materials = ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]
    cols = [f"{prefix}_{material}_mass_per_m2" for material in materials if f"{prefix}_{material}_mass_per_m2" in df.columns]
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) if cols else pd.Series(0.0, index=df.index)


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


def plot_variants_vs_live_load(df: pd.DataFrame, out: Path, carbon_max: float | None, top_n: int) -> None:
    """Plot the best variants through imposed-load changes, when a load sweep exists."""
    d = apply_plot_filter(df, carbon_max)
    d["live_load"] = pd.to_numeric(d["live_load"], errors="coerce")
    d = d.dropna(subset=["live_load"])
    if d["live_load"].nunique() < 2:
        return
    selected = d.groupby("assembly_family")["carbon_kgco2e_m2"].min().nsmallest(top_n).index
    d = d[d["assembly_family"].isin(selected)]
    best = lowest_by(d, ["live_load", "assembly_family"])
    plt.figure(figsize=(11, 6))
    for family, group in best.groupby("assembly_family"):
        plt.plot(group["live_load"], group["carbon_kgco2e_m2"], marker="o", label=family)
    plt.title("Lowest-carbon variant by assembly family across live load")
    plt.xlabel("Live load (occupancy native unit)")
    plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    savefig(out / "07_variants_vs_live_load_by_assembly_family.png")


def plot_lowest_carbon_by_load_pattern(df: pd.DataFrame, out: Path, carbon_max: float | None) -> None:
    """Compare the best feasible system for each complete occupancy pattern."""
    d = apply_plot_filter(df, carbon_max).copy()
    d["load_pattern"] = d["load_pattern"].fillna("").astype(str)
    d = d[d["load_pattern"].ne("")]
    if d["load_pattern"].nunique() < 2:
        return

    # One value per pattern avoids reporting the arbitrary number of catalogue
    # rows or span points as a load effect.  The source data remains available
    # in the merged CSV for assembly-level comparisons.
    best = lowest_by(d, ["load_pattern"])
    best = best.sort_values("carbon_kgco2e_m2")
    out.mkdir(parents=True, exist_ok=True)
    best.to_csv(out / "08_lowest_carbon_by_eurocode_load_pattern.csv", index=False)
    labels = []
    for row in best.itertuples():
        sdl = pd.to_numeric(pd.Series([getattr(row, "pattern_sdl", np.nan)]), errors="coerce").iloc[0]
        ll = pd.to_numeric(pd.Series([getattr(row, "pattern_ll", np.nan)]), errors="coerce").iloc[0]
        suffix = f"\nSDL {sdl:g}, LL {ll:g} kN/m²" if pd.notna(sdl) and pd.notna(ll) else ""
        labels.append(f"{row.load_pattern}{suffix}")
    plt.figure(figsize=(max(9, 1.35 * len(best)), 6))
    bars = plt.bar(np.arange(len(best)), best["carbon_kgco2e_m2"], color="#4C78A8")
    plt.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    plt.xticks(np.arange(len(best)), labels, rotation=35, ha="right")
    plt.title("Lowest embodied carbon by Eurocode occupancy load pattern")
    plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    plt.grid(axis="y", alpha=0.3)
    savefig(out / "08_lowest_carbon_by_eurocode_load_pattern.png")


def representative_families_by_height(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Return low-carbon, adequately represented families at the reference span."""
    d, _ = at_reference_span(baseline_load_pattern(df))
    coverage = d.groupby("assembly_family").agg(
        heights=("height_m", "nunique"),
        best_carbon=("carbon_kgco2e_m2", "min"),
    )
    keep = coverage.sort_values(["heights", "best_carbon"], ascending=[False, True]).head(top_n).index
    return d[d["assembly_family"].isin(keep)].copy()


def plot_typology_carbon_and_mass_by_height(df: pd.DataFrame, out: Path, top_n: int) -> None:
    """Show comparable typology performance through the column-height sweep."""
    d = representative_families_by_height(df, top_n)
    if d["height_m"].nunique() < 2:
        return
    best = lowest_by(d, ["height_m", "assembly_family"]).sort_values(["assembly_family", "height_m"])
    best["total_mass_kg_m2"] = total_mass(best)
    _, span = at_reference_span(df)
    best.to_csv(out / "01_typology_carbon_mass_by_column_height.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
    for family, g in best.groupby("assembly_family"):
        axes[0].plot(g["height_m"], g["carbon_kgco2e_m2"], marker="o", label=family)
        if g["total_mass_kg_m2"].notna().any():
            axes[1].plot(g["height_m"], g["total_mass_kg_m2"], marker="o", label=family)
    axes[0].set_title("Embodied carbon by column height")
    axes[0].set_ylabel("kgCO₂e / m² GFA")
    axes[1].set_title("Structural mass by column height")
    axes[1].set_ylabel("kg / m² GFA")
    for ax in axes:
        ax.set_xlabel("Floor-to-floor / column height (m)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle(f"Representative typologies at {span:g} m grid span", y=1.02)
    savefig(out / "01_typology_carbon_mass_by_column_height.png")


def plot_typology_efficiency_by_height(df: pd.DataFrame, out: Path, top_n: int) -> None:
    """Express each typology as a carbon penalty above the height-specific best."""
    d = representative_families_by_height(df, top_n)
    if d["height_m"].nunique() < 2:
        return
    best = lowest_by(d, ["height_m", "assembly_family"]).copy()
    floor_best = best.groupby("height_m")["carbon_kgco2e_m2"].transform("min")
    best["carbon_penalty_pct_vs_height_winner"] = 100 * (best["carbon_kgco2e_m2"] / floor_best - 1)
    best.to_csv(out / "02_typology_efficiency_by_column_height.csv", index=False)
    plt.figure(figsize=(11, 6))
    for family, g in best.sort_values("height_m").groupby("assembly_family"):
        plt.plot(g["height_m"], g["carbon_penalty_pct_vs_height_winner"], marker="o", label=family)
    plt.axhline(0, color="black", linewidth=1)
    plt.title("Typology carbon penalty relative to the most efficient option at each height")
    plt.xlabel("Floor-to-floor / column height (m)")
    plt.ylabel("Carbon penalty above height winner (%)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    savefig(out / "02_typology_efficiency_by_column_height.png")


def plot_height_distributions(df: pd.DataFrame, out: Path) -> None:
    """Expose the full feasible-option spread at each height, not only winners."""
    d, span = at_reference_span(baseline_load_pattern(df))
    if d["height_m"].nunique() < 2:
        return
    d["total_mass_kg_m2"] = total_mass(d)
    heights = sorted(d["height_m"].dropna().unique())
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, metric, title, label in [
        (axes[0], "carbon_kgco2e_m2", "Embodied-carbon spread", "kgCO₂e / m² GFA"),
        (axes[1], "total_mass_kg_m2", "Structural-mass spread", "kg / m² GFA"),
    ]:
        data = [d.loc[np.isclose(d["height_m"], height), metric].dropna() for height in heights]
        if any(len(values) for values in data):
            ax.boxplot(data, tick_labels=[f"{height:g}" for height in heights], showfliers=False)
        ax.set_title(title)
        ax.set_xlabel("Floor-to-floor / column height (m)")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"All feasible options at {span:g} m grid span", y=1.02)
    savefig(out / "03_carbon_mass_ranges_by_column_height.png")


def plot_height_winners(df: pd.DataFrame, out: Path) -> None:
    """Identify the most efficient typology at each sampled column height."""
    d, span = at_reference_span(baseline_load_pattern(df))
    if d["height_m"].nunique() < 2:
        return
    winners = lowest_by(d, ["height_m"]).sort_values("height_m")
    winners.to_csv(out / "04_most_efficient_typology_by_column_height.csv", index=False)
    categories = list(dict.fromkeys(winners["assembly_family"].astype(str)))
    codes = {name: i for i, name in enumerate(categories)}
    plt.figure(figsize=(11, 5))
    plt.scatter(winners["height_m"], winners["carbon_kgco2e_m2"], c=winners["assembly_family"].map(codes), cmap="tab10", s=130)
    for row in winners.itertuples():
        plt.annotate(str(row.assembly_family), (row.height_m, row.carbon_kgco2e_m2), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    plt.title(f"Most efficient typology by column height ({span:g} m grid span)")
    plt.xlabel("Floor-to-floor / column height (m)")
    plt.ylabel("Lowest embodied carbon (kgCO₂e / m² GFA)")
    plt.grid(True, alpha=0.3)
    savefig(out / "04_most_efficient_typology_by_column_height.png")


def plot_height_winner_gravity_components(df: pd.DataFrame, out: Path) -> None:
    """Break the height-specific winner into floor, beam, and column effects."""
    d, span = at_reference_span(baseline_load_pattern(df))
    if d["height_m"].nunique() < 2:
        return
    winners = lowest_by(d, ["height_m"]).sort_values("height_m").copy()
    components = [
        ("floor", "Floor"),
        ("beam", "Primary beams"),
        ("sec_beam", "Secondary beams"),
        ("column", "Columns"),
    ]
    for prefix, label in components:
        winners[f"{prefix}_mass_per_m2"] = component_mass(winners, prefix)
    winners.to_csv(out / "05_winner_gravity_frame_components_by_column_height.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
    x = np.arange(len(winners))
    for ax, suffix, title, ylabel in [
        (axes[0], "carbon_per_m2", "Embodied carbon", "kgCO₂e / m² GFA"),
        (axes[1], "mass_per_m2", "Structural mass", "kg / m² GFA"),
    ]:
        bottom = np.zeros(len(winners))
        for prefix, label in components:
            column = f"{prefix}_{suffix}"
            source = winners[column] if column in winners.columns else pd.Series(0.0, index=winners.index)
            values = pd.to_numeric(source, errors="coerce").fillna(0).to_numpy()
            ax.bar(x, values, bottom=bottom, width=0.72, label=label)
            bottom += values
        ax.set_title(title)
        ax.set_xlabel("Floor-to-floor / column height (m)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [f"{value:g}" for value in winners["height_m"]])
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle(f"Gravity-frame component change in the height-specific carbon winner ({span:g} m grid span)", y=1.02)
    savefig(out / "05_winner_gravity_frame_components_by_column_height.png")


def plot_load_pattern_ranges_and_winners(df: pd.DataFrame, out: Path) -> None:
    """Show carbon/mass dispersion and the best typology for each EC load pattern."""
    d = df.copy()
    d["load_pattern"] = d["load_pattern"].fillna("").astype(str)
    d = d[d["load_pattern"].ne("")]
    if d["load_pattern"].nunique() < 2:
        return
    d, span, height = at_reference_geometry(d)
    d["total_mass_kg_m2"] = total_mass(d)
    patterns = sorted(d["load_pattern"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(max(14, 1.7 * len(patterns)), 6))
    for ax, metric, title, label in [
        (axes[0], "carbon_kgco2e_m2", "Embodied-carbon variability", "kgCO₂e / m² GFA"),
        (axes[1], "total_mass_kg_m2", "Structural-mass variability", "kg / m² GFA"),
    ]:
        values = [d.loc[d["load_pattern"].eq(pattern), metric].dropna() for pattern in patterns]
        ax.boxplot(values, tick_labels=patterns, showfliers=False)
        ax.set_title(title)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Feasible-option ranges across EC load patterns ({span:g} m span; {height:g} m height)", y=1.02)
    savefig(out / "05_ec_load_pattern_carbon_mass_ranges.png")

    winners = lowest_by(d, ["load_pattern"]).sort_values("carbon_kgco2e_m2")
    winners.to_csv(out / "06_most_efficient_typology_by_ec_load_pattern.csv", index=False)
    plt.figure(figsize=(max(10, 1.35 * len(winners)), 6))
    bars = plt.bar(np.arange(len(winners)), winners["carbon_kgco2e_m2"], color="#4C78A8")
    plt.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    labels = [f"{pattern}\n{family}" for pattern, family in zip(winners["load_pattern"], winners["assembly_family"])]
    plt.xticks(np.arange(len(winners)), labels, rotation=35, ha="right")
    plt.title("Most efficient typology in each EC load pattern")
    plt.ylabel("Lowest embodied carbon (kgCO₂e / m² GFA)")
    plt.grid(axis="y", alpha=0.3)
    savefig(out / "06_most_efficient_typology_by_ec_load_pattern.png")


def ec_pattern_design_loads(df: pd.DataFrame) -> pd.Series:
    """Return EN 1990 ULS upper-floor load for each canonical EC pattern.

    Existing sweep outputs pre-date explicit partition metadata, so the
    canonical occupancy table is deliberately the source of truth here.
    """
    occupancies = pd.read_csv(REPO / "inputs/canonical/occupancies.csv")
    ec = occupancies[occupancies["code"].astype(str).str.upper().eq("EC")].copy()
    for column in ["sdl", "sdl_partition", "ll"]:
        ec[column] = pd.to_numeric(ec.get(column, 0), errors="coerce").fillna(0.0)
    ec["upper_floor_uls_kpa"] = 1.35 * (ec["sdl"] + ec["sdl_partition"]) + 1.5 * ec["ll"]
    loads = ec.set_index("use")["upper_floor_uls_kpa"]
    patterns = df["load_pattern"].astype(str).unique()
    return loads.reindex(patterns)


def load_response_data(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Prepare a fixed-geometry EC load-response dataset with ULS load values."""
    d = df.copy()
    d["load_pattern"] = d["load_pattern"].fillna("").astype(str)
    d = d[d["load_pattern"].ne("")]
    d, span, height = at_reference_geometry(d)
    loads = ec_pattern_design_loads(d)
    d["upper_floor_uls_kpa"] = d["load_pattern"].map(loads)
    return d.dropna(subset=["upper_floor_uls_kpa"]), span, height


def plot_typology_load_response(df: pd.DataFrame, out: Path, top_n: int) -> None:
    """Plot each typology's best carbon response as the EC ULS load changes."""
    d, span, height = load_response_data(df)
    if d["upper_floor_uls_kpa"].nunique() < 2:
        return
    best = lowest_by(d, ["load_pattern", "assembly_family"])
    keep = best.groupby("assembly_family")["carbon_kgco2e_m2"].min().nsmallest(top_n).index
    best = best[best["assembly_family"].isin(keep)].sort_values("upper_floor_uls_kpa")
    best.to_csv(out / "07_typology_response_to_ec_design_load.csv", index=False)
    plt.figure(figsize=(11, 6.5))
    for family, g in best.groupby("assembly_family"):
        plt.plot(g["upper_floor_uls_kpa"], g["carbon_kgco2e_m2"], marker="o", linewidth=2, label=family)
    plt.title(f"Typology embodied-carbon response to upper-floor EC design load ({span:g} m span; {height:g} m height)")
    plt.xlabel("Upper-floor EN 1990 ULS design load (kPa)")
    plt.ylabel("Best embodied carbon in typology (kgCO₂e / m² GFA)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    savefig(out / "07_typology_response_to_ec_design_load.png")


def plot_load_feasibility_response(df: pd.DataFrame, out: Path) -> None:
    """Show whether higher load removes viable typologies or only alters mass."""
    d, span, height = load_response_data(df)
    if d["upper_floor_uls_kpa"].nunique() < 2:
        return
    counts = d.groupby(["load_pattern", "upper_floor_uls_kpa"], as_index=False).agg(
        feasible_assemblies=("assembly_family", "nunique"),
        feasible_options=("assembly_family", "size"),
    ).sort_values("upper_floor_uls_kpa")
    counts.to_csv(out / "08_feasible_typologies_by_ec_design_load.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(counts["upper_floor_uls_kpa"], counts["feasible_assemblies"], marker="o", color="#4C78A8")
    ax1.set_xlabel("Upper-floor EN 1990 ULS design load (kPa)")
    ax1.set_ylabel("Feasible assembly families", color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")
    ax2 = ax1.twinx()
    ax2.plot(counts["upper_floor_uls_kpa"], counts["feasible_options"], marker="s", color="#F58518")
    ax2.set_ylabel("Feasible catalogue options", color="#F58518")
    ax2.tick_params(axis="y", labelcolor="#F58518")
    ax1.set_title(f"Feasibility retained as EC design load rises ({span:g} m span; {height:g} m height)")
    ax1.grid(True, alpha=0.3)
    savefig(out / "08_feasible_typologies_by_ec_design_load.png")


def plot_typology_load_elasticity(df: pd.DataFrame, out: Path, top_n: int) -> None:
    """Rank typologies by the material carbon change over the sampled load range."""
    d, _, _ = load_response_data(df)
    if d["upper_floor_uls_kpa"].nunique() < 2:
        return
    best = lowest_by(d, ["load_pattern", "assembly_family"])
    response = []
    for family, g in best.groupby("assembly_family"):
        if g["upper_floor_uls_kpa"].nunique() < 2:
            continue
        g = g.sort_values("upper_floor_uls_kpa")
        change = float(g.iloc[-1]["carbon_kgco2e_m2"] - g.iloc[0]["carbon_kgco2e_m2"])
        response.append({"assembly_family": family, "carbon_change_kgco2e_m2": change,
                         "absolute_carbon_change_kgco2e_m2": abs(change),
                         "low_load_kpa": float(g.iloc[0]["upper_floor_uls_kpa"]),
                         "high_load_kpa": float(g.iloc[-1]["upper_floor_uls_kpa"]),
                         "load_cases": g["upper_floor_uls_kpa"].nunique()})
    elasticity = pd.DataFrame(response).sort_values("absolute_carbon_change_kgco2e_m2", ascending=False).head(top_n)
    if elasticity.empty:
        return
    elasticity.to_csv(out / "09_typology_carbon_elasticity_to_ec_design_load.csv", index=False)
    plt.figure(figsize=(10, max(5, 0.55 * len(elasticity))))
    colors = np.where(elasticity["carbon_change_kgco2e_m2"] >= 0, "#E15759", "#59A14F")
    plt.barh(elasticity["assembly_family"], elasticity["carbon_change_kgco2e_m2"], color=colors)
    plt.gca().invert_yaxis()
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Typology carbon change across the EC upper-floor load range")
    plt.xlabel("Carbon change, lowest → highest ULS load (kgCO₂e / m² GFA)")
    plt.grid(axis="x", alpha=0.3)
    savefig(out / "09_typology_carbon_elasticity_to_ec_design_load.png")


def plot_carbon_envelope(df: pd.DataFrame, out: Path) -> None:
    h = analysis_height(df)
    d = df[np.isclose(df["height_m"], h)].copy()
    d["floor_type"] = d["floor_type"].fillna("Unknown")
    main_types = d.groupby("floor_type")["carbon_kgco2e_m2"].size().nlargest(10).index
    plt.figure(figsize=(12, 6.5))
    for floor_type, group in d[d["floor_type"].isin(main_types)].groupby("floor_type"):
        plt.scatter(group["span_m"], group["carbon_kgco2e_m2"], s=13, alpha=0.20, label=str(floor_type))
    envelope = d.groupby("span_m")["carbon_kgco2e_m2"].agg(["min", "median", lambda s: s.quantile(0.1)]).sort_index()
    plt.plot(envelope.index, envelope["min"], color="black", linewidth=2.5, marker="o", label="Lowest")
    plt.plot(envelope.index, envelope["<lambda_0>"], color="black", linestyle="--", linewidth=1.5, label="10th percentile")
    plt.plot(envelope.index, envelope["median"], color="black", linestyle=":", linewidth=1.5, label="Median")
    plt.title(f"Feasible carbon envelope by span (h={h:g} m)")
    plt.xlabel("Span (m)")
    plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8, ncol=2)
    savefig(out / "08_carbon_envelope_all_feasible_options.png")


def plot_feasibility(df: pd.DataFrame, out: Path) -> None:
    h = analysis_height(df)
    d = df[np.isclose(df["height_m"], h)].copy()
    counts = d.groupby("span_m").agg(families=("assembly_family", "nunique"), floor_types=("floor_type", "nunique"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 2]})
    counts.plot.bar(ax=axes[0], color=["#4C78A8", "#F58518"])
    axes[0].set_title(f"Feasible choices by span (h={h:g} m)")
    axes[0].set_xlabel("Span (m)"); axes[0].set_ylabel("Count"); axes[0].grid(axis="y", alpha=0.25); axes[0].legend(["Assembly families", "Floor types"])
    availability = d.assign(available=1).pivot_table(index="floor_type", columns="span_m", values="available", aggfunc="max", fill_value=0)
    availability = availability.loc[availability.sum(axis=1).sort_values(ascending=False).index]
    axes[1].imshow(availability.values, aspect="auto", cmap="Greens", vmin=0, vmax=1)
    axes[1].set_title("Floor-type feasibility envelope")
    axes[1].set_xlabel("Span (m)"); axes[1].set_ylabel("Floor type")
    axes[1].set_xticks(range(len(availability.columns)), [f"{x:g}" for x in availability.columns])
    axes[1].set_yticks(range(len(availability.index)), availability.index)
    savefig(out / "09_feasibility_and_option_count_by_span.png")


def plot_typology_penalty(df: pd.DataFrame, out: Path) -> None:
    d = best_by(df, ["span_m", "height_m", "floor_type"])
    d = best_by(d, ["span_m", "floor_type"])
    global_best = d.groupby("span_m")["carbon_kgco2e_m2"].min()
    d["penalty"] = d["carbon_kgco2e_m2"] - d["span_m"].map(global_best)
    pivot = d.pivot(index="floor_type", columns="span_m", values="penalty")
    pivot = pivot.loc[pivot.notna().sum(axis=1).sort_values(ascending=False).head(16).index]
    plt.figure(figsize=(13, max(5, 0.45 * len(pivot))))
    im = plt.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0)
    plt.colorbar(im, label="Carbon penalty vs global best (kgCO₂e / m²)")
    plt.xticks(range(len(pivot.columns)), [f"{x:g}" for x in pivot.columns])
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Span (m)"); plt.ylabel("Floor type")
    plt.title("Lowest-carbon penalty by floor type and span (blank = infeasible)")
    savefig(out / "10_floor_type_carbon_penalty_heatmap.png")
    pivot.to_csv(out / "10_floor_type_carbon_penalty_heatmap.csv")


def plot_winner_transitions(df: pd.DataFrame, out: Path) -> None:
    winners = best_by(df, ["span_m", "height_m"])
    winners = best_by(winners, ["span_m"]).sort_values("span_m")
    categories = list(dict.fromkeys(winners["assembly_family"]))
    codes = {name: i for i, name in enumerate(categories)}
    plt.figure(figsize=(13, 2.8))
    plt.scatter(winners["span_m"], np.zeros(len(winners)), c=winners["assembly_family"].map(codes), cmap="viridis", s=260, marker="s")
    for row in winners.itertuples():
        plt.annotate(str(row.assembly_family).replace(" + ", " +\n"), (row.span_m, 0), xytext=(0, 16), textcoords="offset points", ha="center", fontsize=8, rotation=45)
    plt.yticks([]); plt.xlabel("Span (m)"); plt.title("Lowest-carbon assembly transition by span")
    plt.grid(axis="x", alpha=0.25)
    savefig(out / "11_winner_transitions_by_span.png")
    winners.to_csv(out / "11_winner_transitions_by_span.csv", index=False)


def plot_winner_components(df: pd.DataFrame, out: Path) -> None:
    winners = best_by(df, ["span_m", "height_m"])
    winners = best_by(winners, ["span_m"]).sort_values("span_m")
    cols = [("floor_carbon_per_m2", "Floor"), ("beam_carbon_per_m2", "Primary beam"), ("secondary_beam_carbon_per_m2", "Secondary beam"), ("column_carbon_per_m2", "Columns")]
    bottom = np.zeros(len(winners))
    plt.figure(figsize=(12, 6))
    for col, label in cols:
        vals = pd.to_numeric(winners[col], errors="coerce").fillna(0).to_numpy()
        plt.bar(winners["span_m"], vals, bottom=bottom, width=0.75, label=label)
        bottom += vals
    plt.title("Component carbon of the lowest-carbon assembly at each span")
    plt.xlabel("Span (m)"); plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    plt.legend(); plt.grid(axis="y", alpha=0.25)
    savefig(out / "12_winner_component_breakdown_by_span.png")


def plot_geometry_carbon(df: pd.DataFrame, out: Path) -> None:
    h = analysis_height(df)
    d = df[np.isclose(df["height_m"], h)].copy()
    d["floor_type"] = d["floor_type"].fillna("Unknown")
    fields = [("floor_overall_depth", "Floor depth"), ("beam_depth", "Beam depth"), ("column_depth", "Column depth")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, (field, label) in zip(axes, fields):
        x = pd.to_numeric(d[field], errors="coerce")
        ax.scatter(x, d["carbon_kgco2e_m2"], c=d["span_m"], cmap="viridis", s=18, alpha=0.45)
        ax.set_title(label); ax.set_xlabel(f"{label} (catalogue units)"); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
    fig.suptitle(f"Geometry–carbon relationships (h={h:g} m; colour = span)", y=1.02)
    savefig(out / "13_geometry_vs_carbon_scatter.png")


def plot_mass_carbon_pareto(df: pd.DataFrame, out: Path) -> None:
    d = df.copy(); d["total_mass_kg_m2"] = total_mass(d)
    h = analysis_height(d); d = d[np.isclose(d["height_m"], h)].dropna(subset=["total_mass_kg_m2"])
    spans = [s for s in [6, 9, 12, 16] if s in set(d["span_m"])]
    fig, axes = plt.subplots(1, len(spans), figsize=(4.3 * len(spans), 4.6), squeeze=False)
    for ax, span in zip(axes[0], spans):
        g = d[d["span_m"] == span].copy()
        # A point is non-dominated when, ordered by increasing mass, it sets
        # a new lowest carbon value.  This O(n log n) form avoids pairwise
        # comparisons across the large short-span candidate sets.
        g = g.sort_values(["total_mass_kg_m2", "carbon_kgco2e_m2"])
        g["pareto"] = g["carbon_kgco2e_m2"].lt(g["carbon_kgco2e_m2"].cummin().shift(fill_value=np.inf))
        ax.scatter(g["total_mass_kg_m2"], g["carbon_kgco2e_m2"], alpha=0.25, s=18)
        p = g[g["pareto"]].sort_values("total_mass_kg_m2")
        ax.plot(p["total_mass_kg_m2"], p["carbon_kgco2e_m2"], color="crimson", marker="o", linewidth=1.5)
        ax.set_title(f"{span:g} m"); ax.set_xlabel("Mass (kg / m²)"); ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("Carbon (kgCO₂e / m²)")
    fig.suptitle(f"Carbon–mass Pareto frontiers (h={h:g} m)", y=1.03)
    savefig(out / "14_carbon_mass_pareto_selected_spans.png")


def plot_family_small_multiples(df: pd.DataFrame, out: Path) -> None:
    h = analysis_height(df); d = df[np.isclose(df["height_m"], h)]
    families = d.groupby("assembly_family").span_m.nunique().sort_values(ascending=False).head(9).index
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    for ax, family in zip(axes.flat, families):
        g = best_by(d[d["assembly_family"] == family], ["span_m"]).sort_values("span_m")
        ax.plot(g["span_m"], g["carbon_kgco2e_m2"], marker="o")
        ax.set_title(str(family), fontsize=9); ax.grid(alpha=0.25)
    for ax in axes[-1]: ax.set_xlabel("Span (m)")
    for ax in axes[:, 0]: ax.set_ylabel("kgCO₂e / m²")
    fig.suptitle(f"Full feasible-span trends for highest-coverage families (h={h:g} m)", y=1.02)
    savefig(out / "15_family_small_multiples_full_feasible_range.png")


def baseline_representatives(df: pd.DataFrame, max_families: int = 8) -> pd.DataFrame:
    """Pick comparable, non-duplicated typologies for the legacy-style charts.

    One representative is retained per floor type.  This deliberately differs
    from the coverage-only small multiples: steel frames have the widest
    catalogue coverage, so a pure coverage sort naturally returns steel-only
    panels even though other structural solutions are present in the sweep.
    """
    h = analysis_height(df)
    d = df[np.isclose(df["height_m"], h)].copy()
    scores = d.groupby(["floor_type", "assembly_family"], dropna=False).agg(
        feasible_spans=("span_m", "nunique"),
        median_carbon=("carbon_kgco2e_m2", "median"),
        best_carbon=("carbon_kgco2e_m2", "min"),
    ).reset_index()
    representatives = (
        scores.sort_values(["floor_type", "feasible_spans", "median_carbon", "best_carbon"], ascending=[True, False, True, True])
        .groupby("floor_type", as_index=False)
        .first()
        .sort_values(["feasible_spans", "median_carbon"], ascending=[False, True])
        .head(max_families)
    )
    return d[d["assembly_family"].isin(representatives["assembly_family"])].copy()


def best_family_span(df: pd.DataFrame) -> pd.DataFrame:
    return best_by(df, ["assembly_family", "span_m"]).sort_values(["assembly_family", "span_m"])


def plot_legacy_baseline_suite(df: pd.DataFrame, out: Path) -> None:
    """Recreate the useful old geometry charts from the current sweep schema."""
    d = baseline_representatives(df)
    series = best_family_span(d)
    if series.empty:
        return
    series["total_mass_kg_m2"] = total_mass(series)

    # Carbon and mass overlay equivalents of the old baseline plots.
    for value, title, ylabel, filename in [
        ("carbon_kgco2e_m2", "Embodied carbon vs span for representative structural typologies", "Embodied carbon excluding lateral (kgCO₂e / m² GFA)", "16_baseline_typologies_carbon_vs_span_overlay.png"),
        ("total_mass_kg_m2", "Mass vs span for representative structural typologies", "Gravity-system mass (kg / m²)", "17_baseline_typologies_mass_vs_span_overlay.png"),
    ]:
        usable = series.dropna(subset=[value])
        if usable.empty:
            continue
        plt.figure(figsize=(12, 6.5))
        for family, g in usable.groupby("assembly_family"):
            plt.plot(g["span_m"], g[value], marker="o", linewidth=2, label=str(family))
        plt.title(title); plt.xlabel("Span (m)"); plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3); plt.legend(fontsize=8, ncol=2)
        savefig(out / filename)

    # One carbon, mass, and component view per representative family.
    component_cols = [
        ("floor_carbon_per_m2", "Floor"), ("beam_carbon_per_m2", "Primary beams"),
        ("secondary_beam_carbon_per_m2", "Secondary beams"), ("column_carbon_per_m2", "Columns"),
    ]
    for family, g in series.groupby("assembly_family"):
        slug = clean_name(family)
        plt.figure(figsize=(8.5, 5.5))
        plt.plot(g["span_m"], g["carbon_kgco2e_m2"], marker="o", linewidth=2.5)
        plt.title(str(family)); plt.xlabel("Span (m)")
        plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)"); plt.grid(True, alpha=0.3)
        savefig(out / "18_individual_baseline_carbon" / f"{slug}_carbon_vs_span.png")

        if g["total_mass_kg_m2"].notna().any():
            plt.figure(figsize=(8.5, 5.5))
            plt.plot(g["span_m"], g["total_mass_kg_m2"], marker="o", linewidth=2.5)
            plt.title(f"{family}: mass vs span"); plt.xlabel("Span (m)"); plt.ylabel("Gravity-system mass (kg / m²)")
            plt.grid(True, alpha=0.3)
            savefig(out / "19_individual_baseline_mass" / f"{slug}_mass_vs_span.png")

        bottom = np.zeros(len(g))
        plt.figure(figsize=(9, 5.8))
        for col, label in component_cols:
            values = pd.to_numeric(g[col], errors="coerce").fillna(0).to_numpy()
            plt.bar(g["span_m"], values, bottom=bottom, width=0.75, label=label)
            bottom += values
        plt.title(f"Component breakdown: {family}"); plt.xlabel("Span (m)")
        plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
        plt.grid(axis="y", alpha=0.3); plt.legend(fontsize=8, ncol=2)
        savefig(out / "20_baseline_component_breakdowns" / f"{slug}_component_breakdown.png")

    # Rank each family within each span, using its best feasible variant.
    all_family_span = best_family_span(df[np.isclose(df["height_m"], analysis_height(df))])
    all_family_span["rank_within_span"] = all_family_span.groupby("span_m")["carbon_kgco2e_m2"].rank(method="min")
    selected = all_family_span[all_family_span["assembly_family"].isin(series["assembly_family"].unique())]
    plt.figure(figsize=(12, 6.5))
    for family, g in selected.groupby("assembly_family"):
        plt.plot(g["span_m"], g["rank_within_span"], marker="o", linewidth=2, label=str(family))
    plt.gca().invert_yaxis(); plt.title("Rank volatility across span — representative typologies")
    plt.xlabel("Span (m)"); plt.ylabel("Carbon rank; lower is better"); plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    savefig(out / "21_rank_volatility_representative_typologies.png")
    selected.to_csv(out / "21_rank_volatility_representative_typologies.csv", index=False)

    # A scatter keeps all feasible variants, so it exposes the trade-off rather
    # than hiding it behind the single best option at each span.
    h = analysis_height(df); scatter = df[np.isclose(df["height_m"], h)].copy()
    scatter = scatter.dropna(subset=["demand_trib_width_m", "carbon_kgco2e_m2"])
    if not scatter.empty:
        plt.figure(figsize=(10.5, 6.5))
        for category, g in scatter.groupby("floor_category", dropna=False):
            plt.scatter(g["demand_trib_width_m"], g["carbon_kgco2e_m2"], s=25, alpha=0.45, label=str(category))
        plt.title(f"Tributary width vs embodied carbon (h={h:g} m)")
        plt.xlabel("Tributary width (m)"); plt.ylabel("Embodied carbon excluding lateral (kgCO₂e / m² GFA)")
        plt.grid(True, alpha=0.3); plt.legend(title="Floor category", fontsize=8)
        savefig(out / "22_tributary_width_vs_embodied_carbon_scatter.png")


def plot_diverse_small_multiples(df: pd.DataFrame, out: Path) -> None:
    """A counterpart to plot 15 with one well-covered family per floor type."""
    d = baseline_representatives(df, max_families=9)
    families = d["assembly_family"].drop_duplicates().tolist()
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    for ax, family in zip(axes.flat, families):
        g = best_by(d[d["assembly_family"] == family], ["span_m"]).sort_values("span_m")
        ax.plot(g["span_m"], g["carbon_kgco2e_m2"], marker="o")
        ax.set_title(str(family), fontsize=9); ax.grid(alpha=0.25)
    for ax in axes.flat[len(families):]:
        ax.set_visible(False)
    for ax in axes[-1]: ax.set_xlabel("Span (m)")
    for ax in axes[:, 0]: ax.set_ylabel("kgCO₂e / m²")
    fig.suptitle(f"Diverse floor-type representatives across feasible spans (h={analysis_height(df):g} m)", y=1.02)
    savefig(out / "15b_family_small_multiples_diverse_floor_types.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="outputs/edca_run", help="EDCA output root to scan")
    parser.add_argument("--out", default="figures/height_span_carbon", help="Output figure folder")
    parser.add_argument("--include-lateral", action="store_true", help="Use total embodied carbon including lateral")
    parser.add_argument("--carbon-max", type=float, default=-1, help="Max carbon for main plots; negative disables filtering")
    parser.add_argument("--exclude-regex", default="clt.*steel|steel.*clt", help="Regex for assembly families to exclude; blank to disable")
    parser.add_argument("--top-n-families", type=int, default=8)
    parser.add_argument(
        "--allow-span-mismatch",
        action="store_true",
        help="Plot runs whose recorded requested span differs from their actual output span (not recommended).",
    )
    args = parser.parse_args()

    base = Path(args.base)
    out = Path(args.out)
    carbon_max = None if args.carbon_max is not None and args.carbon_max < 0 else args.carbon_max
    exclude_regex = args.exclude_regex if args.exclude_regex.strip() else None

    df = load_runs(
        base,
        exclude_lateral=not args.include_lateral,
        exclude_regex=exclude_regex,
        allow_span_mismatch=args.allow_span_mismatch,
    )
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "merged_height_span_dataset.csv", index=False)
    print(f"Saved {out / 'merged_height_span_dataset.csv'}")

    print("Dataset summary")
    print("Rows:", len(df))
    print("Heights:", sorted(df["height_m"].dropna().unique()))
    print("Spans:", sorted(df["span_m"].dropna().unique()))

    # The suite is deliberately height-led: span is held at its middle sampled
    # value so a column-height effect is never obscured by grid variation.
    plot_typology_carbon_and_mass_by_height(df, out, args.top_n_families)
    plot_typology_efficiency_by_height(df, out, args.top_n_families)
    plot_height_distributions(df, out)
    plot_height_winners(df, out)
    plot_height_winner_gravity_components(df, out)
    plot_load_pattern_ranges_and_winners(df, out)
    plot_typology_load_response(df, out, args.top_n_families)
    plot_load_feasibility_response(df, out)
    plot_typology_load_elasticity(df, out, args.top_n_families)


if __name__ == "__main__":
    main()
