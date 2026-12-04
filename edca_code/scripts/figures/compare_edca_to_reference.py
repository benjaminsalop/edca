#!/usr/bin/env python3
"""
compare_edca_to_reference.py

Dynamic EDCA-vs-reference validation plotting for your comparison workbooks.

This v5 adds focus-case-study charts for UCSB, MKA, Kumar, Zeitz, and Hawkins: option-level percent weight deviation and stacked material/category contributions to that percent deviation.

This version fixes the main issue in the earlier script and adds a
validation-row filter: it does NOT assume fixed columns for every workbook,
and component deviation charts only use rows whose workbook validation columns
(AO/AP = Weight Contrast / Weight Percent) are filled and within a set error band. Warneford uses one layout; UCSB / Structural BoM use a
slightly shifted layout with an extra source column. This script reads the header
row, finds the reference/tool blocks, and then uses the workbook's filled contrast
columns when available:

    Weight Contrast, Weight Percent, Carbon Contrast, Carbon Percent

That means the material-deviation charts should match the already-filled rows in
the workbook/CSV much more closely, rather than producing the huge bogus errors
caused by reading the wrong tool-weight column or summing option-total material
columns.

Typical use from your EDCA folder:

    python -m edca_code.scripts.figures.compare_edca_to_reference \
      --workbook inputs/reference_workbooks/Calibration_Complete.xlsx \
      --workbook inputs/reference_workbooks/Structural_Literature_Comparison.xlsx \
      --workbook inputs/reference_workbooks/UCSB_Comparison.xlsx \
      --workbook inputs/reference_workbooks/Warneford_Comparison.xlsx \
      --out figures/validation_post_calibration

Outputs:

    figures/validation_comparison/
      extracted_validation_rows.csv
      extracted_option_totals.csv
      validation_summary.txt
      combined_* plots
      by_case_study/<sheet-specific plots>

Only rows with filled numeric reference/tool pairs or filled contrast columns are
used in the relevant charts.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import openpyxl
except ImportError as exc:
    raise SystemExit("Please install openpyxl: pip install openpyxl") from exc

DEFAULT_SHEET_EXCLUDE_REGEX = (
    r"summary_|audit|source_inputs|assumptions|control|subtotals"
)

CATEGORY_ORDER = [
    "concrete",
    "rebar",
    "screed topping",
    "steel",
    "wood",
    "post tensioning",
    "other",
]

CATEGORY_DISPLAY = {
    "concrete": "concrete",
    "rebar": "rebar",
    "screed topping": "screed topping",
    "steel": "steel",
    "wood": "wood",
    "post tensioning": "post tensioning",
    "other": "other",
}

CATEGORY_COLORS = {
    "concrete": "#1f77b4",
    "rebar": "#ff7f0e",
    "screed topping": "#2ca02c",
    "steel": "#d62728",
    "wood": "#9467bd",
    "post tensioning": "#8c564b",
    "other": "#7f7f7f",
}

PROJECT_ERROR_SOURCES = (
    "Hart",
    "Hafez",
    "Warneford",
    "UCSB",
    "SEAOC",
    "MKA",
    "Kumar",
    "Pierobon",
    "Hawkins",
)


def slug(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_") or "item"


def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and pd.isna(x):
        return ""
    return str(x).strip()


def norm_header(x) -> str:
    s = safe_str(x).lower()
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def to_num(x) -> float:
    if x is None:
        return np.nan
    if isinstance(x, str):
        cleaned = x.strip().replace(",", "")
        if cleaned in {"", "#DIV/0!", "#VALUE!", "#N/A", "nan", "None"}:
            return np.nan
        cleaned = re.sub(r"[^0-9eE+\-.]", "", cleaned)
        if cleaned in {"", ".", "-", "+"}:
            return np.nan
        try:
            return float(cleaned)
        except ValueError:
            return np.nan
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def pct_to_percent(x) -> float:
    """Convert workbook percent values to percentage points."""
    v = to_num(x)
    if not np.isfinite(v):
        return np.nan
    # Excel percent cells usually come through as 0.050 for 5.0%.
    # If someone typed 5 directly, keep it as 5%.
    if abs(v) <= 3:
        return v * 100
    return v


def load_sheet_as_df(workbook: Path, sheet_name: str) -> pd.DataFrame:
    """
    Load sheet values with cached formula results, preserving column positions.

    We intentionally do NOT use read_only mode here because row hidden/visible
    state matters for these validation workbooks. If you manually hide rows in
    Excel because they are not part of the chart/validation set, the script can
    respect that.
    """
    wb = openpyxl.load_workbook(workbook, data_only=True, read_only=False)
    ws = wb[sheet_name]
    values = list(ws.values)
    hidden_rows = {idx for idx in range(1, ws.max_row + 1) if ws.row_dimensions[idx].hidden}
    wb.close()
    if not values:
        return pd.DataFrame()
    max_len = max(len(r) for r in values)
    padded = [list(r) + [None] * (max_len - len(r)) for r in values]
    df = pd.DataFrame(padded)
    df.attrs["hidden_excel_rows"] = hidden_rows
    return df


def col_letter(zero_index: int) -> str:
    return openpyxl.utils.get_column_letter(zero_index + 1)


def find_first(headers: list[str], start: int, end: int, patterns: list[str]) -> Optional[int]:
    for idx in range(start, min(end, len(headers))):
        h = headers[idx]
        if all(p in h for p in patterns):
            return idx
    return None


def find_header_columns(raw: pd.DataFrame) -> Optional[dict[str, int]]:
    """Detect the comparison-layout columns from row 1 headers."""
    if raw.empty or raw.shape[0] < 2:
        return None

    headers = [norm_header(v) for v in raw.iloc[0].tolist()]

    # Standard workbooks say Option; calibration workbooks use Project / Case
    # for the reference block and Option / Case for the tool block.
    option_cols = [i for i, h in enumerate(headers) if h in {"option", "project"}]
    if len(option_cols) < 2:
        return None

    ref_option = option_cols[0]
    tool_option = option_cols[1]

    # Stop the tool block before contrast/audit columns if present.
    contrast_starters = []
    for i in range(tool_option + 1, len(headers)):
        h = headers[i]
        if any(key in h for key in ["weight contrast", "carbon contrast", "weight percent", "carbon percent"]):
            contrast_starters.append(i)
        if h in {"warneford option", "my option"}:
            contrast_starters.append(i)
    tool_end = min(contrast_starters) if contrast_starters else len(headers)

    ref_end = tool_option

    ref_component = find_first(headers, ref_option + 1, ref_end, ["component"])
    if ref_component is None:
        ref_component = find_first(headers, ref_option + 1, ref_end, ["case"])
    tool_component = find_first(headers, tool_option + 1, tool_end, ["component"])
    if tool_component is None:
        tool_component = find_first(headers, tool_option + 1, tool_end, ["case"])

    # Prefer Weight (1 level) when present; fall back to Weight (total).
    ref_weight = find_first(headers, ref_option + 1, ref_end, ["weight", "1 level"])
    if ref_weight is None:
        ref_weight = find_first(headers, ref_option + 1, ref_end, ["weight", "total"])
    if ref_weight is None:
        ref_weight = find_first(headers, ref_option + 1, ref_end, ["weight"])

    tool_weight = find_first(headers, tool_option + 1, tool_end, ["weight", "1 level"])
    if tool_weight is None:
        tool_weight = find_first(headers, tool_option + 1, tool_end, ["weight", "total"])
    if tool_weight is None:
        tool_weight = find_first(headers, tool_option + 1, tool_end, ["weight"])

    ref_carbon = find_first(headers, ref_option + 1, ref_end, ["tco2"])
    tool_carbon = find_first(headers, tool_option + 1, tool_end, ["tco2"])

    ref_kg_m2 = find_first(headers, ref_option + 1, ref_end, ["kgco2"])
    tool_kg_m2 = find_first(headers, tool_option + 1, tool_end, ["kgco2"])

    # Calibrated workbooks retain the original contrast columns and append an
    # ``Updated Weight Contrast/Percent`` pair. Prefer the latter whenever it
    # exists; it is expressed as reference minus calibrated-tool.
    updated_weight_contrast = find_first(headers, tool_end, len(headers), ["updated", "weight", "contrast"])
    updated_weight_percent = find_first(headers, tool_end, len(headers), ["updated", "weight", "percent"])
    weight_contrast = updated_weight_contrast if updated_weight_contrast is not None else find_first(headers, tool_end, len(headers), ["weight", "contrast"])
    weight_percent = updated_weight_percent if updated_weight_percent is not None else find_first(headers, tool_end, len(headers), ["weight", "percent"])
    carbon_contrast = find_first(headers, tool_end, len(headers), ["carbon", "contrast"])
    carbon_percent = find_first(headers, tool_end, len(headers), ["carbon", "percent"])

    required = [ref_component, tool_component, ref_weight, tool_weight]
    if any(v is None for v in required):
        return None

    cols = {
        "ref_option": ref_option,
        "ref_component": ref_component,
        "ref_weight": ref_weight,
        "tool_option": tool_option,
        "tool_component": tool_component,
        "tool_weight": tool_weight,
        "weight_contrast_is_ref_minus_tool": updated_weight_contrast is not None,
    }

    optional = {
        "ref_carbon": ref_carbon,
        "tool_carbon": tool_carbon,
        "ref_kg_m2": ref_kg_m2,
        "tool_kg_m2": tool_kg_m2,
        "weight_contrast": weight_contrast,
        "weight_percent": weight_percent,
        "carbon_contrast": carbon_contrast,
        "carbon_percent": carbon_percent,
    }
    cols.update({k: v for k, v in optional.items() if v is not None})
    return cols


def is_comparison_sheet(raw: pd.DataFrame) -> bool:
    cols = find_header_columns(raw)
    if cols is None:
        return False
    header_text = " ".join(norm_header(v) for v in raw.iloc[0].tolist())
    return "option" in header_text and ("component" in header_text or "case" in header_text) and "weight" in header_text


def classify_component(*texts: str) -> str:
    text = " ".join(safe_str(t).lower() for t in texts)
    text = text.replace("/", " ").replace("_", " ").replace("-", " ")
    if any(k in text for k in ["rebar", "reinforcement", "reinf", "mesh", "bar ", "bars"]):
        return "rebar"
    if any(k in text for k in ["post tension", "post-tension", "pt ", "tendon", "strand"]):
        return "post tensioning"
    if any(k in text for k in ["screed", "topping", "plasterboard", "gypsum", "finish"]):
        return "screed topping"
    if any(k in text for k in ["timber", "wood", "glulam", "clt", "lvl", "plywood"]):
        return "wood"
    if any(k in text for k in ["steel", "deck", "metal", "beam", "column"]):
        # Concrete beam/column rows are caught below if they explicitly say concrete.
        if "concrete" not in text and "rc " not in text:
            return "steel"
    if any(k in text for k in ["concrete", "slab", "wall", "foundation", "mat", "rc "]):
        return "concrete"
    return "other"


def classify_v51_material(material: str, component: str) -> str:
    """Classify V5.1 rows by their explicit material before component wording."""
    text = safe_str(material).lower()
    if "rebar" in text or "reinforcement" in text:
        return "rebar"
    if "structural steel" in text or text == "steel":
        return "steel"
    if "timber" in text or "wood" in text:
        return "wood"
    if "concrete" in text:
        return "concrete"
    if text in {"pt", "post tensioning", "post-tensioning"}:
        return "post tensioning"
    return classify_component(material, component)


def concise_project_typology(source: str, project: str, structural_typology: str) -> str:
    """Return the short typology used in the calibrated project-error chart.

    The project title is preferred where it carries span or construction
    distinctions. Repeated case/storey identifiers are removed so observations
    of the same author/typology can be pooled before an error is calculated.
    """
    source = safe_str(source)
    project = re.sub(r"\s+", " ", safe_str(project)).strip()
    structural_typology = re.sub(r"\s+", " ", safe_str(structural_typology)).strip()

    if source == "Hart":
        label = re.sub(r"^Hart\s+hart_\d+\s*[—-]\s*", "", project, flags=re.IGNORECASE)
    elif source == "Hafez":
        label = re.sub(r"^Hafez(?:\s+\d{4})?\s*[—-]\s*", "", project, flags=re.IGNORECASE)
        label = re.sub(r"\s*[—-]\s*(?:5|10)\s+storeys?\b", "", label, flags=re.IGNORECASE)
        label = re.sub(r"\s*[—-]\s*C\d+(?:/\d+)?\s*$", "", label, flags=re.IGNORECASE)
    elif source == "Pierobon":
        label = re.sub(r"^Pierobon(?:\s+\d{4})?\s*[—-]\s*", "", project, flags=re.IGNORECASE)
    elif source == "SEAOC":
        label = re.sub(r"^SEAOC(?:\s+\d{4})?\s*[—-]\s*", "", project, flags=re.IGNORECASE)
    elif source == "MKA":
        mka_labels = {
            "A": "NLT floor / glulam frame",
            "B": "composite deck / steel frame",
            "C": "PT slab",
        }
        match = re.search(r"\bDesign\s+([ABC])\b", project, flags=re.IGNORECASE)
        label = mka_labels.get(match.group(1).upper(), structural_typology) if match else structural_typology
    elif source in {"UCSB", "Kumar", "Hawkins"}:
        compact_structural_labels = {
            "CIP PT Flat Slab Floor, RC Primary Beams, RC Columns": "PT flat slab / RC frame",
            "CIP PT Flat Slab Floor, RC Columns": "PT flat slab",
            "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns": "composite deck / steel frame",
            "Timber CLT Floor, Timber Primary Beams, Timber Secondary Beams, Timber Columns": "CLT / timber frame",
            "Timber CLT Floor, Timber Primary Beams, Timber Columns": "CLT / timber frame",
        }
        label = compact_structural_labels.get(structural_typology, structural_typology or project)
    else:
        label = project or structural_typology

    label = re.sub(r"\s*—\s*|\s+-\s+", " – ", label)
    label = re.sub(r"(?<=\d)\s*m?\s*[xX×]\s*(?=\d)", " × ", label)
    label = re.sub(r"\s+", " ", label).strip(" –")
    return label or "Unknown typology"


def load_v51_project_error_rows(workbook: Path) -> pd.DataFrame:
    """Load comparable component rows from a V5.1 ``Row Results`` sheet."""
    wb = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
    if "Row Results" not in wb.sheetnames:
        wb.close()
        raise ValueError(f"{workbook} has no 'Row Results' sheet")

    values = list(wb["Row Results"].values)
    wb.close()
    if len(values) < 5:
        return pd.DataFrame()

    headers = [safe_str(v) for v in values[3]]
    required = {
        "Source", "Project / option", "V5.1 structural typology", "Component",
        "Material", "Reference (t)", "V5.1 analytical (t)", "Status",
    }
    missing = required.difference(headers)
    if missing:
        raise ValueError(f"{workbook} Row Results is missing columns: {sorted(missing)}")
    col = {name: headers.index(name) for name in required}

    rows = []
    for raw in values[4:]:
        if safe_str(raw[col["Status"]]).lower() != "comparable":
            continue
        ref = to_num(raw[col["Reference (t)"]])
        tool = to_num(raw[col["V5.1 analytical (t)"]])
        if not (np.isfinite(ref) and np.isfinite(tool) and abs(ref) > 1e-12):
            continue
        source = safe_str(raw[col["Source"]])
        project = safe_str(raw[col["Project / option"]])
        structural_typology = safe_str(raw[col["V5.1 structural typology"]])
        component = safe_str(raw[col["Component"]])
        material = safe_str(raw[col["Material"]])
        rows.append({
            "source": source,
            "project": project,
            "typology": concise_project_typology(source, project, structural_typology),
            "component_category": classify_v51_material(material, component),
            "ref_weight_t": ref,
            "tool_weight_t": tool,
        })
    return pd.DataFrame(rows)


def calibrated_project_error_table(
    rows: pd.DataFrame,
    sources: Iterable[str] = PROJECT_ERROR_SOURCES,
) -> pd.DataFrame:
    """Pool repeated cases by author/typology and calculate category errors."""
    if rows.empty:
        return pd.DataFrame()
    source_order = {source: i for i, source in enumerate(sources)}
    d = rows[rows["source"].isin(source_order)].copy()
    grouped = d.groupby(
        ["source", "typology", "component_category"], as_index=False
    )[["ref_weight_t", "tool_weight_t"]].sum()
    grouped = grouped[grouped["ref_weight_t"].abs() > 1e-12].copy()
    grouped["pct_error"] = 100.0 * (
        grouped["tool_weight_t"] - grouped["ref_weight_t"]
    ) / grouped["ref_weight_t"]
    grouped["label"] = grouped["source"] + " – " + grouped["typology"]
    grouped["source_order"] = grouped["source"].map(source_order)
    return grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["pct_error"])


def calibrated_project_category_contribution_table(
    rows: pd.DataFrame,
    sources: Iterable[str] = PROJECT_ERROR_SOURCES,
) -> pd.DataFrame:
    """Calculate category contributions to each pooled project/typology error."""
    if rows.empty:
        return pd.DataFrame()
    source_order = {source: i for i, source in enumerate(sources)}
    d = rows[rows["source"].isin(source_order)].copy()
    cat = d.groupby(
        ["source", "typology", "component_category"], as_index=False
    )[["ref_weight_t", "tool_weight_t"]].sum()
    totals = cat.groupby(["source", "typology"], as_index=False)["ref_weight_t"].sum()
    totals = totals.rename(columns={"ref_weight_t": "total_ref_weight_t"})
    cat = cat.merge(totals, on=["source", "typology"], how="left")
    cat = cat[cat["total_ref_weight_t"].abs() > 1e-12].copy()
    cat["pct_point_contribution"] = 100.0 * (
        cat["tool_weight_t"] - cat["ref_weight_t"]
    ) / cat["total_ref_weight_t"]
    cat["label"] = cat["source"] + " – " + cat["typology"]
    cat["source_order"] = cat["source"].map(source_order)
    return cat.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["pct_point_contribution"]
    )


def plot_calibrated_project_errors(
    workbook: Path,
    out: Path,
    sources: Iterable[str] = PROJECT_ERROR_SOURCES,
) -> Path:
    """Write the requested author/typology calibrated component-error chart."""
    sources = tuple(sources)
    table = calibrated_project_error_table(load_v51_project_error_rows(workbook), sources)
    if table.empty:
        raise ValueError(f"No requested comparable project rows found in {workbook}")
    missing = [source for source in sources if source not in set(table["source"])]
    if missing:
        raise ValueError(f"Requested sources missing from {workbook}: {', '.join(missing)}")

    out.mkdir(parents=True, exist_ok=True)
    table = table.sort_values(["source_order", "typology", "component_category"])
    table.to_csv(out / "validation_calibrated_project_errors.csv", index=False)
    pivot = table.pivot_table(
        index=["source_order", "source", "typology", "label"],
        columns="component_category",
        values="pct_error",
        aggfunc="mean",
        fill_value=0.0,
    ).sort_index(level=[0, 2])
    for category in CATEGORY_ORDER:
        if category not in pivot.columns:
            pivot[category] = 0.0
    nonzero = [c for c in CATEGORY_ORDER if (pivot[c].abs() > 1e-12).any()]
    plot = pivot[nonzero]

    plt.figure(figsize=(12, max(6, len(plot) * 0.48)))
    y = np.arange(len(plot))
    bar_h = min(0.72 / max(1, len(nonzero)), 0.18)
    offsets = (np.arange(len(nonzero)) - (len(nonzero) - 1) / 2.0) * bar_h
    for i, category in enumerate(nonzero):
        plt.barh(
            y + offsets[i], plot[category].values.astype(float), height=bar_h,
            label=CATEGORY_DISPLAY.get(category, category),
        )
    plt.axvline(0, linewidth=1)
    plt.xlim(-50, 50)
    plt.yticks(y, [idx[-1] for idx in plot.index])
    plt.xlabel("Component weight error: 100 × (analytical − reference) / reference (%)")
    plt.title("Calibrated project errors by author and typology")
    plt.grid(True, axis="x", alpha=0.3)
    plt.legend(fontsize=8, ncol=3, loc="best")
    path = out / "by_case_study/calibration_complete__project_comparison__component_weight_pct_error.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    savefig(path)
    return path


def plot_calibrated_focus_stacked_errors(
    workbook: Path,
    out: Path,
    sources: Iterable[str] = PROJECT_ERROR_SOURCES,
) -> Path:
    """Plot one stacked category-contribution bar per author/typology."""
    sources = tuple(sources)
    table = calibrated_project_category_contribution_table(
        load_v51_project_error_rows(workbook), sources
    )
    if table.empty:
        raise ValueError(f"No requested comparable project rows found in {workbook}")
    missing = [source for source in sources if source not in set(table["source"])]
    if missing:
        raise ValueError(f"Requested sources missing from {workbook}: {', '.join(missing)}")

    out.mkdir(parents=True, exist_ok=True)
    table = table.sort_values(["source_order", "typology", "component_category"])
    table.to_csv(out / "focus_case_study_category_weight_pct_contributions.csv", index=False)
    pivot = table.pivot_table(
        index=["source_order", "source", "typology", "label"],
        columns="component_category",
        values="pct_point_contribution",
        aggfunc="sum",
        fill_value=0.0,
    ).sort_index(level=[0, 2])
    for category in CATEGORY_ORDER:
        if category not in pivot.columns:
            pivot[category] = 0.0
    pivot = pivot[CATEGORY_ORDER]
    pivot["_total_pct_error"] = pivot[CATEGORY_ORDER].sum(axis=1)
    nonzero = [c for c in CATEGORY_ORDER if (pivot[c].abs() > 1e-12).any()]
    plot = pivot[nonzero]

    plt.figure(figsize=(13, max(6, len(plot) * 0.48)))
    y = np.arange(len(plot))
    left_pos = np.zeros(len(plot))
    left_neg = np.zeros(len(plot))
    for category in nonzero:
        values = plot[category].to_numpy(dtype=float)
        pos = np.where(values > 0, values, 0.0)
        neg = np.where(values < 0, values, 0.0)
        label = CATEGORY_DISPLAY.get(category, category)
        color = CATEGORY_COLORS.get(category)
        if pos.any():
            plt.barh(y, pos, left=left_pos, label=label, color=color)
            left_pos += pos
        if neg.any():
            plt.barh(y, neg, left=left_neg, color=color)
            left_neg += neg

    totals = pivot["_total_pct_error"].to_numpy(dtype=float)
    for yi, total in enumerate(totals):
        if total < -50:
            x, ha = -48.0, "left"
        elif total > 50:
            x, ha = 48.0, "right"
        else:
            x = total + (0.6 if total >= 0 else -0.6)
            ha = "left" if total >= 0 else "right"
        plt.text(
            x, yi, f"{total:+.1f}%", va="center", ha=ha, fontsize=8,
        )

    plt.axvline(0, linewidth=1)
    plt.xlim(-50, 50)
    plt.yticks(y, [idx[-1] for idx in plot.index])
    plt.xlabel("Contribution to project weight error (percentage points of reference weight)")
    plt.title("Material/category contributions to weight error by author and typology")
    plt.grid(True, axis="x", alpha=0.3)
    plt.legend(fontsize=8, ncol=3, loc="best")
    path = out / "combined_10_focus_case_studies_stacked_weight_pct_by_typology.png"
    savefig(path)
    return path


def short_case_name(workbook: str, sheet: str) -> str:
    wb = Path(workbook).stem
    # Avoid repeating long filenames in labels.
    wb = wb.replace("Warneford_Comparison_Regenerated_rowmatched_formulae", "Warneford")
    wb = wb.replace("Structural_BoM_Validation_Comparison_Format_Final", "Structural_BoM")
    wb = wb.replace("UCSB_Comparison_populated", "UCSB")
    return f"{wb} — {sheet}"


def read_comparison_sheets(workbook: Path, exclude_regex: str) -> dict[str, pd.DataFrame]:
    wb = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
    sheet_names = wb.sheetnames
    wb.close()

    out = {}
    for sheet in sheet_names:
        if exclude_regex and re.search(exclude_regex, sheet, flags=re.IGNORECASE):
            continue
        try:
            raw = load_sheet_as_df(workbook, sheet)
        except Exception as exc:
            print(f"Skipping {workbook.name}::{sheet}: {exc}")
            continue
        if is_comparison_sheet(raw):
            out[sheet] = raw
    return out


def get_cell(raw: pd.DataFrame, row: int, col: Optional[int]):
    if col is None:
        return None
    if row >= raw.shape[0] or col >= raw.shape[1]:
        return None
    return raw.iat[row, col]


def extract_rows(workbook: Path, sheet: str, raw: pd.DataFrame) -> pd.DataFrame:
    cols = find_header_columns(raw)
    if cols is None:
        return pd.DataFrame()

    rows = []
    current_ref_option = ""
    current_tool_option = ""

    for i in range(1, raw.shape[0]):
        ref_opt = safe_str(get_cell(raw, i, cols.get("ref_option")))
        tool_opt = safe_str(get_cell(raw, i, cols.get("tool_option")))
        if ref_opt:
            current_ref_option = ref_opt
        if tool_opt:
            current_tool_option = tool_opt

        ref_component = safe_str(get_cell(raw, i, cols.get("ref_component")))
        tool_component = safe_str(get_cell(raw, i, cols.get("tool_component")))

        ref_weight = to_num(get_cell(raw, i, cols.get("ref_weight")))
        tool_weight = to_num(get_cell(raw, i, cols.get("tool_weight")))
        ref_carbon = to_num(get_cell(raw, i, cols.get("ref_carbon")))
        tool_carbon = to_num(get_cell(raw, i, cols.get("tool_carbon")))
        ref_kg_m2 = to_num(get_cell(raw, i, cols.get("ref_kg_m2")))
        tool_kg_m2 = to_num(get_cell(raw, i, cols.get("tool_kg_m2")))

        raw_weight_delta = to_num(get_cell(raw, i, cols.get("weight_contrast")))
        raw_weight_pct = pct_to_percent(get_cell(raw, i, cols.get("weight_percent")))
        if cols.get("weight_contrast_is_ref_minus_tool"):
            # Workbook updated contrasts are reference − calibrated tool;
            # standardize all extracted data to tool − reference.
            raw_weight_delta = -raw_weight_delta if np.isfinite(raw_weight_delta) else raw_weight_delta
            raw_weight_pct = -raw_weight_pct if np.isfinite(raw_weight_pct) else raw_weight_pct
        raw_carbon_delta = to_num(get_cell(raw, i, cols.get("carbon_contrast")))
        raw_carbon_pct = pct_to_percent(get_cell(raw, i, cols.get("carbon_percent")))

        # Warneford's post-calibration workbook has stale #VALUE!-derived
        # material-carbon contrasts after the embedded-summary layout changed.
        # They can be millions of tCO2e and must not contaminate generic
        # validation charts; the dedicated Warneford visual script retrieves
        # verified assembly totals from summary_* instead.
        if "warneford" in workbook.name.lower() and np.isfinite(raw_carbon_delta) and abs(raw_carbon_delta) > 1e4:
            raw_carbon_delta = np.nan
            raw_carbon_pct = np.nan

        # For component rows, use a consistent sign convention: tool - reference.
        # Some workbooks used reference - tool in their contrast formulas, while
        # others used tool - reference. Computing from the detected columns avoids
        # sign/layout inconsistencies. If a pair is missing, fall back to the
        # workbook contrast cell.
        if cols.get("weight_contrast_is_ref_minus_tool") and np.isfinite(raw_weight_delta):
            weight_delta = raw_weight_delta
            if np.isfinite(ref_weight):
                tool_weight = ref_weight + raw_weight_delta
            weight_pct = raw_weight_pct if np.isfinite(raw_weight_pct) else (100 * raw_weight_delta / ref_weight if ref_weight else np.nan)
        elif np.isfinite(ref_weight) and np.isfinite(tool_weight):
            weight_delta = tool_weight - ref_weight
            weight_pct = 100 * (tool_weight - ref_weight) / ref_weight if ref_weight else np.nan
        else:
            weight_delta = raw_weight_delta
            weight_pct = raw_weight_pct

        if np.isfinite(ref_carbon) and np.isfinite(tool_carbon):
            carbon_delta = tool_carbon - ref_carbon
        else:
            carbon_delta = raw_carbon_delta

        if np.isfinite(ref_carbon) and ref_carbon != 0 and np.isfinite(tool_carbon):
            carbon_pct = 100 * (tool_carbon - ref_carbon) / ref_carbon
        else:
            carbon_pct = raw_carbon_pct

        component_for_category = ref_component or tool_component
        excel_row = i + 1
        hidden_excel_rows = raw.attrs.get("hidden_excel_rows", set())
        is_hidden_excel_row = excel_row in hidden_excel_rows

        rec = {
            "workbook": workbook.name,
            "sheet": sheet,
            "case_study": short_case_name(workbook.name, sheet),
            "excel_row": excel_row,
            "is_hidden_excel_row": is_hidden_excel_row,
            "ref_option_raw": ref_opt,
            "tool_option_raw": tool_opt,
            "ref_option_group": current_ref_option,
            "tool_option_group": current_tool_option,
            "ref_component": ref_component,
            "tool_component": tool_component,
            "component_label": component_for_category,
            "component_category": classify_component(ref_component, tool_component, current_ref_option, current_tool_option),
            "ref_weight_t": ref_weight,
            "tool_weight_t": tool_weight,
            "delta_weight_t": weight_delta,
            "pct_error_weight_t": weight_pct,
            "raw_delta_weight_t": raw_weight_delta,
            "raw_pct_error_weight_t": raw_weight_pct,
            "ref_carbon_tco2e": ref_carbon,
            "tool_carbon_tco2e": tool_carbon,
            "delta_carbon_tco2e": carbon_delta,
            "pct_error_carbon_tco2e": carbon_pct,
            "raw_delta_carbon_tco2e": raw_carbon_delta,
            "raw_pct_error_carbon_tco2e": raw_carbon_pct,
            "ref_kgco2e_m2": ref_kg_m2,
            "tool_kgco2e_m2": tool_kg_m2,
            "detected_ref_weight_col": col_letter(cols["ref_weight"]),
            "detected_tool_weight_col": col_letter(cols["tool_weight"]),
        }
        rows.append(rec)

    df = pd.DataFrame(rows)

    df["has_weight_pair"] = df["ref_weight_t"].notna() & df["tool_weight_t"].notna()
    df["has_carbon_pair"] = df["ref_carbon_tco2e"].notna() & df["tool_carbon_tco2e"].notna()
    df["has_kg_m2_pair"] = df["ref_kgco2e_m2"].notna() & df["tool_kgco2e_m2"].notna()
    df["has_weight_contrast"] = df["delta_weight_t"].notna()
    df["has_carbon_contrast"] = df["delta_carbon_tco2e"].notna()

    # Option totals are usually rows with option names and no component labels.
    df["is_option_total"] = (
        df["ref_option_raw"].astype(bool)
        & df["tool_option_raw"].astype(bool)
        & (df["ref_component"] == "")
        # In Warneford sheets the tool-side component cell may contain the
        # selected EDCA variant name on option-total rows, so do not require
        # tool_component to be blank.
        & (df["has_weight_contrast"] | df["has_carbon_contrast"] | df["has_weight_pair"] | df["has_carbon_pair"])
    )


    # For option-total rows, the workbook contrast column is often the most
    # reliable total because some tool-side option-total weight cells are helper
    # sums while the contrast cell sums the actual comparable component rows.
    opt_mask = df["is_option_total"]
    raw_w = df["raw_delta_weight_t"].notna()
    df.loc[opt_mask & raw_w, "delta_weight_t"] = df.loc[opt_mask & raw_w, "raw_delta_weight_t"]
    df.loc[opt_mask & raw_w & df["ref_weight_t"].notna(), "tool_weight_t"] = (
        df.loc[opt_mask & raw_w & df["ref_weight_t"].notna(), "ref_weight_t"]
        + df.loc[opt_mask & raw_w & df["ref_weight_t"].notna(), "raw_delta_weight_t"]
    )
    df.loc[opt_mask & raw_w & df["ref_weight_t"].notna() & (df["ref_weight_t"] != 0), "pct_error_weight_t"] = (
        100 * df.loc[opt_mask & raw_w & df["ref_weight_t"].notna() & (df["ref_weight_t"] != 0), "raw_delta_weight_t"]
        / df.loc[opt_mask & raw_w & df["ref_weight_t"].notna() & (df["ref_weight_t"] != 0), "ref_weight_t"]
    )

    raw_c = df["raw_delta_carbon_tco2e"].notna()
    df.loc[opt_mask & raw_c, "delta_carbon_tco2e"] = df.loc[opt_mask & raw_c, "raw_delta_carbon_tco2e"]
    df.loc[opt_mask & raw_c & df["ref_carbon_tco2e"].notna() & (df["ref_carbon_tco2e"] != 0), "pct_error_carbon_tco2e"] = (
        100 * df.loc[opt_mask & raw_c & df["ref_carbon_tco2e"].notna() & (df["ref_carbon_tco2e"] != 0), "raw_delta_carbon_tco2e"]
        / df.loc[opt_mask & raw_c & df["ref_carbon_tco2e"].notna() & (df["ref_carbon_tco2e"] != 0), "ref_carbon_tco2e"]
    )

    # Component rows are the rows that make the stacked material/component deviation charts.
    # Exclude option-total rows where the tool-side component cell contains a variant name.
    df["is_component_row"] = (
        (df["ref_component"].astype(bool) | df["tool_component"].astype(bool))
        & ~df["is_option_total"]
        & ~(df["ref_option_raw"].astype(bool) & (df["ref_component"] == ""))
        & (df["has_weight_contrast"] | df["has_carbon_contrast"] | df["has_weight_pair"] | df["has_carbon_pair"])
    )

    # These are the workbook-side validation columns shown in your screenshots:
    # AO = Weight Contrast and AP = Weight Percent. A row is chart-valid only if
    # both are filled. The percent threshold and hidden-row behavior are applied
    # later from command-line args, but keeping this precomputed makes debugging
    # easier in extracted_component_rows.csv.
    df["has_workbook_weight_validation_pair"] = (
        df["raw_delta_weight_t"].notna()
        & df["raw_pct_error_weight_t"].notna()
    )
    df["abs_raw_pct_error_weight_t"] = df["raw_pct_error_weight_t"].abs()

    return df


def load_all(workbooks: Iterable[Path], exclude_regex: str) -> pd.DataFrame:
    frames = []
    for wb in workbooks:
        sheets = read_comparison_sheets(wb, exclude_regex=exclude_regex)
        print(f"{wb.name}: found comparison sheets {list(sheets)}")
        for sheet, raw in sheets.items():
            extracted = extract_rows(wb, sheet, raw)
            if not extracted.empty:
                frames.append(extracted)
    if not frames:
        raise RuntimeError("No comparison sheets found. Check workbook paths or exclude regex.")
    return pd.concat(frames, ignore_index=True)


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def parity_plot(
    df: pd.DataFrame,
    ref_col: str,
    tool_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    label_col: Optional[str] = None,
    color_col: Optional[str] = None,
) -> None:
    cols = [ref_col, tool_col] + ([label_col] if label_col else []) + ([color_col] if color_col else [])
    d = df[cols].dropna().copy()
    d = d[(d[ref_col] != 0) | (d[tool_col] != 0)]
    if d.empty:
        print(f"Skipping {path.name}: no data")
        return

    plt.figure(figsize=(8, 7))
    if color_col:
        for category, group in d.groupby(color_col, dropna=False):
            plt.scatter(group[ref_col], group[tool_col], alpha=0.75, label=str(category))
        plt.legend(title=color_col.replace("_", " ").title(), fontsize=8, frameon=False)
    else:
        plt.scatter(d[ref_col], d[tool_col], alpha=0.75)
    mn = float(np.nanmin([d[ref_col].min(), d[tool_col].min(), 0]))
    mx = float(np.nanmax([d[ref_col].max(), d[tool_col].max()]))
    if not math.isfinite(mx) or mx <= 0:
        mx = 1
    pad = (mx - mn) * 0.05 if mx > mn else 1
    plt.plot([mn, mx + pad], [mn, mx + pad], linestyle="--")
    plt.xlim(mn - pad, mx + pad)
    plt.ylim(mn - pad, mx + pad)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)

    if label_col:
        dd = d.copy()
        dd["rel_gap"] = (dd[tool_col] - dd[ref_col]).abs() / dd[ref_col].replace(0, np.nan).abs()
        for _, row in dd.sort_values("rel_gap", ascending=False).head(6).iterrows():
            if pd.notna(row.get(label_col)):
                plt.annotate(str(row[label_col])[:30], (row[ref_col], row[tool_col]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    savefig(path)


def option_error_bar(df: pd.DataFrame, pct_col: str, title: str, path: Path, max_items: int = 28) -> None:
    d = df[df["is_option_total"]].dropna(subset=[pct_col]).copy()
    if d.empty:
        print(f"Skipping {path.name}: no option-total data")
        return
    d["label"] = d["case_study"] + " — " + d["ref_option_group"].astype(str)
    d = d.sort_values(pct_col)
    if len(d) > max_items:
        d = pd.concat([d.head(max_items // 2), d.tail(max_items // 2)])

    plt.figure(figsize=(11, max(5, len(d) * 0.34)))
    y = np.arange(len(d))
    plt.barh(y, d[pct_col])
    plt.axvline(0, linewidth=1)
    plt.yticks(y, d["label"].str.slice(0, 78))
    plt.xlabel("Tool error relative to reference (%)")
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.3)
    savefig(path)


def component_deviation_chart(
    df: pd.DataFrame,
    value_kind: str,
    title: str,
    path: Path,
    top_n: Optional[int] = 24,
) -> None:
    """
    Component/material-category deviation by option.

    For weight, this now plots percentage error by component category:

        100 * (tool weight - reference weight) / reference weight

    aggregated within each option/category. This avoids the misleading large
    absolute-tonnage bars that made small percentage errors look enormous.

    For carbon, this preserves the previous signed absolute deviation in tCO2e,
    because carbon-factor and scope differences are often interpreted as absolute
    contributions. You can convert this the same way if needed.
    """
    if value_kind == "weight":
        # For mass/weight deviation, show percentage error rather than absolute tonnes.
        # Aggregate first by option and material category, then compute percent error
        # from the summed reference/tool weights. This keeps the chart aligned with
        # the workbook's row-level AO/AP validation logic but avoids invalidly stacking
        # raw tonnage differences.
        d = df[df["is_component_row"]].copy()
        if "use_in_component_charts" in d.columns:
            d = d[d["use_in_component_charts"]]
        d = d[d["ref_weight_t"].notna() & d["tool_weight_t"].notna()]
        d = d[d["ref_weight_t"].abs() > 1e-12]
        if d.empty:
            print(f"Skipping {path.name}: no component weight percentage errors")
            return

        d["option_label"] = d["case_study"] + " — " + d["ref_option_group"].replace("", np.nan).fillna(d["tool_option_group"])

        grouped = (
            d.groupby(["option_label", "component_category"], as_index=False)[["ref_weight_t", "tool_weight_t"]]
            .sum()
        )
        grouped = grouped[grouped["ref_weight_t"].abs() > 1e-12]
        grouped["pct_error"] = 100.0 * (grouped["tool_weight_t"] - grouped["ref_weight_t"]) / grouped["ref_weight_t"]

        # Guard against accidental infinities or extreme spreadsheet artifacts.
        grouped = grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["pct_error"])
        if grouped.empty:
            print(f"Skipping {path.name}: no finite component weight percentage errors")
            return

        pivot = grouped.pivot_table(
            index="option_label",
            columns="component_category",
            values="pct_error",
            aggfunc="mean",
            fill_value=0,
        )

        for cat in CATEGORY_ORDER:
            if cat not in pivot.columns:
                pivot[cat] = 0.0
        pivot = pivot[CATEGORY_ORDER]

        pivot["_max_abs_pct"] = pivot[CATEGORY_ORDER].abs().max(axis=1)
        pivot = pivot[pivot["_max_abs_pct"] > 0].sort_values("_max_abs_pct", ascending=False)
        if top_n is not None and len(pivot) > top_n:
            pivot = pivot.head(top_n)

        if pivot.empty:
            print(f"Skipping {path.name}: no nonzero component weight percentage errors")
            return

        plot = pivot[CATEGORY_ORDER]
        nonzero_cats = [c for c in CATEGORY_ORDER if (plot[c].abs() > 1e-12).any()]
        plot = plot[nonzero_cats]

        plt.figure(figsize=(12, max(5.5, len(plot) * 0.48)))
        y = np.arange(len(plot))
        ncat = max(1, len(nonzero_cats))
        bar_h = min(0.72 / ncat, 0.18)
        offsets = (np.arange(ncat) - (ncat - 1) / 2.0) * bar_h

        for i, cat in enumerate(nonzero_cats):
            vals = plot[cat].values.astype(float)
            label = CATEGORY_DISPLAY.get(cat, cat)
            plt.barh(y + offsets[i], vals, height=bar_h, label=label)

        plt.axvline(0, linewidth=1)
        plt.yticks(y, [str(x)[:85] for x in plot.index])
        plt.xlabel("Component weight error: 100 × (tool − reference) / reference (%)")
        plt.title(title)
        plt.grid(True, axis="x", alpha=0.3)
        handles, labels = plt.gca().get_legend_handles_labels()
        if handles:
            plt.legend(fontsize=8, ncol=3, loc="best")
        savefig(path)
        return

    elif value_kind in {"carbon", "carbon_pct"}:
        delta_col = "delta_carbon_tco2e"
        xlabel = "Signed carbon deviation: tool - reference (tCO₂e)"
    else:
        raise ValueError("value_kind must be 'weight' or 'carbon'")

    d = df[df["is_component_row"]].dropna(subset=[delta_col]).copy()
    if "use_in_component_charts" in d.columns:
        d = d[d["use_in_component_charts"]]
    d = d[d[delta_col] != 0]
    if d.empty:
        print(f"Skipping {path.name}: no component deviations")
        return

    d["option_label"] = d["case_study"] + " — " + d["ref_option_group"].replace("", np.nan).fillna(d["tool_option_group"])

    if value_kind == "carbon_pct":
        d = d[d["ref_carbon_tco2e"].abs() > 1e-12]
        grouped = d.groupby(["option_label", "component_category"], as_index=False)[["ref_carbon_tco2e", "tool_carbon_tco2e"]].sum()
        grouped[delta_col] = 100 * (grouped["tool_carbon_tco2e"] - grouped["ref_carbon_tco2e"]) / grouped["ref_carbon_tco2e"]
        xlabel = "Signed carbon deviation: 100 × (tool − reference) / reference (%)"
    else:
        grouped = d.groupby(["option_label", "component_category"], as_index=False)[delta_col].sum()
    pivot = grouped.pivot_table(
        index="option_label",
        columns="component_category",
        values=delta_col,
        aggfunc="sum",
        fill_value=0,
    )

    for cat in CATEGORY_ORDER:
        if cat not in pivot.columns:
            pivot[cat] = 0.0
    pivot = pivot[CATEGORY_ORDER]

    pivot["_abs_total"] = pivot[CATEGORY_ORDER].abs().sum(axis=1)
    pivot = pivot[pivot["_abs_total"] > 0].sort_values("_abs_total", ascending=False)
    if top_n is not None and len(pivot) > top_n:
        pivot = pivot.head(top_n)

    if pivot.empty:
        print(f"Skipping {path.name}: no nonzero deviations")
        return

    plot = pivot[CATEGORY_ORDER]

    plt.figure(figsize=(12, max(5.5, len(plot) * 0.42)))
    y = np.arange(len(plot))
    left_pos = np.zeros(len(plot))
    left_neg = np.zeros(len(plot))

    for cat in CATEGORY_ORDER:
        vals = plot[cat].values.astype(float)
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        label = CATEGORY_DISPLAY.get(cat, cat)
        if pos.any():
            plt.barh(y, pos, left=left_pos, label=label)
            left_pos += pos
        if neg.any():
            # Avoid duplicate legend entry for the negative half.
            plt.barh(y, neg, left=left_neg)
            left_neg += neg

    plt.axvline(0, linewidth=1)
    plt.yticks(y, [str(x)[:85] for x in plot.index])
    plt.xlabel(xlabel)
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.3)
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(fontsize=8, ncol=3, loc="best")
    savefig(path)


def project_weight_pct_error_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate validated component rows into one weight error per project."""
    d = df[df["is_component_row"]].copy()
    if "use_in_component_charts" in d.columns:
        d = d[d["use_in_component_charts"]]
    d = d[d["ref_weight_t"].notna() & d["tool_weight_t"].notna()]
    d["project"] = d["ref_option_group"].replace("", np.nan).fillna(d["tool_option_group"])
    d = d[d["project"].astype(bool)]
    grouped = d.groupby("project", as_index=False)[["ref_weight_t", "tool_weight_t"]].sum()
    grouped = grouped[grouped["ref_weight_t"].abs() > 1e-12].copy()
    grouped["pct_error"] = 100.0 * (
        grouped["tool_weight_t"] - grouped["ref_weight_t"]
    ) / grouped["ref_weight_t"]
    return grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["pct_error"])


def project_weight_pct_error_chart(
    df: pd.DataFrame,
    title: str,
    path: Path,
    top_n: Optional[int] = 24,
) -> None:
    """Plot one signed, annotated percentage-error bar per project."""
    d = project_weight_pct_error_table(df)
    if d.empty:
        print(f"Skipping {path.name}: no project weight percentage errors")
        return
    if top_n is not None and len(d) > top_n:
        d = d.assign(_abs=d["pct_error"].abs()).nlargest(top_n, "_abs")
    d = d.sort_values("pct_error")

    plt.figure(figsize=(12, max(5.5, len(d) * 0.48)))
    y = np.arange(len(d))
    values = d["pct_error"].to_numpy(dtype=float)
    colors = np.where(values >= 0, "#1f77b4", "#d62728")
    plt.barh(y, values, color=colors)
    plt.axvline(0, linewidth=1)
    plt.yticks(y, [str(x)[:85] for x in d["project"]])
    plt.xlabel("Project weight error: 100 × (tool − reference) / reference (%)")
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.3)

    span = max(1.0, float(np.nanmax(np.abs(values))))
    pad = max(0.5, span * 0.018)
    for yi, value in enumerate(values):
        plt.text(
            value + (pad if value >= 0 else -pad),
            yi,
            f"{value:+.1f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    xmin = min(-5.0, float(np.nanmin(values)) - span * 0.12)
    xmax = max(5.0, float(np.nanmax(values)) + span * 0.12)
    plt.xlim(xmin, xmax)
    savefig(path)

def composition_share_plot(df: pd.DataFrame, title: str, path: Path, max_options: int = 8) -> None:
    d = df[df["is_component_row"]].copy()
    if "use_in_component_charts" in d.columns:
        d = d[d["use_in_component_charts"]]
    d = d[d["ref_weight_t"].notna() | d["tool_weight_t"].notna()]
    if d.empty:
        print(f"Skipping {path.name}: no component rows")
        return

    # Keep the first max_options groups in workbook order.
    option_order = d[["ref_option_group"]].drop_duplicates()["ref_option_group"].replace("", np.nan).dropna().head(max_options).tolist()
    if not option_order:
        print(f"Skipping {path.name}: no option groups")
        return
    d = d[d["ref_option_group"].isin(option_order)]

    rows = []
    for opt, g in d.groupby("ref_option_group", sort=False):
        ref_total = g["ref_weight_t"].dropna().sum()
        tool_total = g["tool_weight_t"].dropna().sum()
        for _, r in g.iterrows():
            cat = CATEGORY_DISPLAY.get(r["component_category"], r["component_category"])
            if np.isfinite(r["ref_weight_t"]) and ref_total > 0:
                rows.append({"option": f"{opt} — Ref", "category": cat, "share": 100 * r["ref_weight_t"] / ref_total})
            if np.isfinite(r["tool_weight_t"]) and tool_total > 0:
                rows.append({"option": f"{opt} — Tool", "category": cat, "share": 100 * r["tool_weight_t"] / tool_total})

    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        print(f"Skipping {path.name}: no share rows")
        return

    pivot = plot_df.pivot_table(index="option", columns="category", values="share", aggfunc="sum", fill_value=0)
    ordered_cols = [CATEGORY_DISPLAY[c] for c in CATEGORY_ORDER if CATEGORY_DISPLAY[c] in pivot.columns]
    pivot = pivot[ordered_cols]

    plt.figure(figsize=(13, max(6, len(pivot) * 0.38)))
    y = np.arange(len(pivot))
    left = np.zeros(len(pivot))
    for col in pivot.columns:
        vals = pivot[col].values
        plt.barh(y, vals, left=left, label=col)
        left += vals
    plt.yticks(y, [str(x)[:90] for x in pivot.index])
    plt.xlabel("Share of option weight (%)")
    plt.title(title)
    plt.xlim(0, 100)
    plt.grid(True, axis="x", alpha=0.3)
    plt.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig(path)



# -----------------------------------------------------------------------------
# Focused cross-case-study validation plots: UCSB, MKA, Kumar, Zeitz, Hawkins
# -----------------------------------------------------------------------------

def focus_source_from_text(text: str, focus_regex: str) -> str:
    """Return a canonical source label if any focus case-study name is present."""
    text = safe_str(text)
    if not text:
        return ""
    patterns = [
        (r"\bUCSB\b", "UCSB"),
        (r"\bMKA\b|MKA_CISC", "MKA"),
        (r"\bKumar\b|Kumar_BoM", "Kumar"),
        (r"\bZeitz\b", "Zeitz"),
        (r"\bHawkins\b", "Hawkins"),
    ]
    for pat, label in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return label
    if focus_regex and re.search(focus_regex, text, flags=re.IGNORECASE):
        # Fallback: use the first matched literal-ish token.
        m = re.search(focus_regex, text, flags=re.IGNORECASE)
        return m.group(0) if m else "Focus"
    return ""


def add_focus_source_columns(df: pd.DataFrame, focus_regex: str) -> pd.DataFrame:
    """Add source labels for focus case-study plots."""
    d = df.copy()
    text_cols = [
        "workbook", "sheet", "case_study", "ref_option_group", "tool_option_group",
        "ref_option_raw", "tool_option_raw", "ref_component", "tool_component",
    ]
    available = [c for c in text_cols if c in d.columns]
    joined = d[available].astype(str).agg(" | ".join, axis=1) if available else pd.Series("", index=d.index)
    d["focus_source"] = joined.apply(lambda x: focus_source_from_text(x, focus_regex))
    d["is_focus_case"] = d["focus_source"].astype(bool)
    return d


def simplify_typology_label(label: str) -> str:
    """Compact long option names for plotting."""
    s = safe_str(label)
    s = re.sub(r"\s+", " ", s).strip()
    # Remove common workbook comparison prefixes but preserve meaningful source info elsewhere.
    s = re.sub(r"^(Kumar_BoM_Comparison|MKA_CISC_Comparison|UCSB_Comparison|Zeitz.*?|Hawkins.*?)\s*[—-]\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b\d+(?:\.\d+)?x\d+(?:\.\d+)?\b", "", s).strip(" —-")
    if len(s) > 52:
        s = s[:49] + "…"
    return s or "Unknown typology"


def focus_option_weight_pct_table(df: pd.DataFrame, focus_regex: str) -> pd.DataFrame:
    """
    Build option-level percent weight-error rows for the focus case studies.

    Uses only rows selected for component charts. The percent error is based on
    summed validated component rows, not potentially-misaligned option-total rows:

        100 * (sum(tool components) - sum(reference components)) / sum(reference components)
    """
    d = add_focus_source_columns(df, focus_regex)
    d = d[d.get("use_in_component_charts", False)].copy()
    d = d[d["is_focus_case"]]
    d = d[d["ref_weight_t"].notna() & d["tool_weight_t"].notna()]
    d = d[d["ref_weight_t"].abs() > 1e-12]
    if d.empty:
        return pd.DataFrame()

    d["option_group"] = d["ref_option_group"].replace("", np.nan).fillna(d["tool_option_group"])
    d["typology"] = d["option_group"].apply(simplify_typology_label)
    d["source_typology"] = d["focus_source"] + " — " + d["typology"]

    grouped = (
        d.groupby(["focus_source", "option_group", "typology", "source_typology"], as_index=False)[["ref_weight_t", "tool_weight_t"]]
        .sum()
    )
    grouped = grouped[grouped["ref_weight_t"].abs() > 1e-12].copy()
    grouped["pct_weight_error"] = 100.0 * (grouped["tool_weight_t"] - grouped["ref_weight_t"]) / grouped["ref_weight_t"]
    grouped = grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["pct_weight_error"])
    order_map = {"UCSB": 0, "MKA": 1, "Kumar": 2, "Zeitz": 3, "Hawkins": 4}
    grouped["source_order"] = grouped["focus_source"].map(order_map).fillna(99)
    grouped = grouped.sort_values(["source_order", "focus_source", "typology"])
    return grouped


def plot_focus_weight_pct_by_typology(df: pd.DataFrame, out: Path, focus_regex: str, top_n: Optional[int] = None) -> None:
    """Horizontal bar chart: all focus case-study typologies, x = percent weight deviation."""
    tab = focus_option_weight_pct_table(df, focus_regex)
    if tab.empty:
        print("Skipping focus weight percent chart: no matching focus case-study rows")
        return
    if top_n is not None and len(tab) > top_n:
        # Keep most deviant rows if too many are present.
        tab = tab.assign(_abs=tab["pct_weight_error"].abs()).sort_values("_abs", ascending=False).head(top_n).sort_values(["source_order", "focus_source", "typology"])

    path_csv = out / "focus_case_study_option_weight_pct_errors.csv"
    tab.to_csv(path_csv, index=False)
    print(f"Saved {path_csv}")

    plt.figure(figsize=(12, max(5.5, len(tab) * 0.38)))
    y = np.arange(len(tab))
    plt.barh(y, tab["pct_weight_error"].values)
    plt.axvline(0, linewidth=1)
    plt.yticks(y, [str(x)[:88] for x in tab["source_typology"]])
    plt.xlabel("Weight error: 100 × (tool − reference) / reference (%)")
    plt.title("Validated component weight error by case-study typology")
    plt.grid(True, axis="x", alpha=0.3)
    savefig(out / "combined_09_focus_case_studies_weight_pct_error_by_typology.png")


def focus_category_pct_contribution_table(df: pd.DataFrame, focus_regex: str) -> pd.DataFrame:
    """
    Build category contribution table for focus case-study stacked bar chart.

    Segment values are percentage-point contributions to total option weight error:

        100 * (tool_category - reference_category) / total_reference_weight_for_option

    Therefore each bar's stacked segments sum to the option-level percent error.
    """
    d = add_focus_source_columns(df, focus_regex)
    d = d[d.get("use_in_component_charts", False)].copy()
    d = d[d["is_focus_case"]]
    d = d[d["ref_weight_t"].notna() & d["tool_weight_t"].notna()]
    d = d[d["ref_weight_t"].abs() > 1e-12]
    if d.empty:
        return pd.DataFrame()

    d["option_group"] = d["ref_option_group"].replace("", np.nan).fillna(d["tool_option_group"])
    d["typology"] = d["option_group"].apply(simplify_typology_label)
    d["source_typology"] = d["focus_source"] + " — " + d["typology"]
    d["delta_weight_t"] = d["tool_weight_t"] - d["ref_weight_t"]

    total_ref = (
        d.groupby(["focus_source", "option_group", "typology", "source_typology"], as_index=False)["ref_weight_t"]
        .sum()
        .rename(columns={"ref_weight_t": "option_ref_weight_t"})
    )
    cat = (
        d.groupby(["focus_source", "option_group", "typology", "source_typology", "component_category"], as_index=False)["delta_weight_t"]
        .sum()
    )
    cat = cat.merge(total_ref, on=["focus_source", "option_group", "typology", "source_typology"], how="left")
    cat = cat[cat["option_ref_weight_t"].abs() > 1e-12].copy()
    cat["pct_point_contribution"] = 100.0 * cat["delta_weight_t"] / cat["option_ref_weight_t"]
    cat = cat.replace([np.inf, -np.inf], np.nan).dropna(subset=["pct_point_contribution"])
    order_map = {"UCSB": 0, "MKA": 1, "Kumar": 2, "Zeitz": 3, "Hawkins": 4}
    cat["source_order"] = cat["focus_source"].map(order_map).fillna(99)
    return cat


def plot_focus_stacked_category_pct_by_typology(df: pd.DataFrame, out: Path, focus_regex: str, top_n: Optional[int] = None) -> None:
    """Diverging stacked bars: category contributions to percent weight deviation."""
    cat = focus_category_pct_contribution_table(df, focus_regex)
    if cat.empty:
        print("Skipping focus stacked category percentage chart: no matching focus case-study rows")
        return

    cat.to_csv(out / "focus_case_study_category_weight_pct_contributions.csv", index=False)

    pivot = cat.pivot_table(
        index=["source_order", "focus_source", "typology", "source_typology"],
        columns="component_category",
        values="pct_point_contribution",
        aggfunc="sum",
        fill_value=0.0,
    )
    for c in CATEGORY_ORDER:
        if c not in pivot.columns:
            pivot[c] = 0.0
    pivot = pivot[CATEGORY_ORDER]
    pivot["_total_pct_error"] = pivot[CATEGORY_ORDER].sum(axis=1)
    pivot["_abs_total"] = pivot["_total_pct_error"].abs()
    pivot = pivot.sort_index(level=[0, 1, 2])
    if top_n is not None and len(pivot) > top_n:
        keep_index = pivot.sort_values("_abs_total", ascending=False).head(top_n).index
        pivot = pivot.loc[keep_index].sort_index(level=[0, 1, 2])

    plot = pivot[CATEGORY_ORDER]
    nonzero_cats = [c for c in CATEGORY_ORDER if (plot[c].abs() > 1e-12).any()]
    plot = plot[nonzero_cats]
    labels = [idx[-1] for idx in plot.index]

    plt.figure(figsize=(13, max(5.5, len(plot) * 0.42)))
    y = np.arange(len(plot))
    left_pos = np.zeros(len(plot))
    left_neg = np.zeros(len(plot))

    for cat_name in nonzero_cats:
        vals = plot[cat_name].values.astype(float)
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        label = CATEGORY_DISPLAY.get(cat_name, cat_name)
        if pos.any():
            plt.barh(y, pos, left=left_pos, label=label)
            left_pos += pos
        if neg.any():
            plt.barh(y, neg, left=left_neg)
            left_neg += neg

    totals = pivot.loc[plot.index, "_total_pct_error"].values
    for yi, total in enumerate(totals):
        if np.isfinite(total):
            x = total
            ha = "left" if x >= 0 else "right"
            pad = 0.4 if x >= 0 else -0.4
            plt.text(x + pad, yi, f"{total:+.1f}%", va="center", ha=ha, fontsize=8)

    plt.axvline(0, linewidth=1)
    plt.yticks(y, [str(x)[:88] for x in labels])
    plt.xlabel("Contribution to total weight error (percentage points of reference option weight)")
    plt.title("Material/category contributions to weight error by case-study typology")
    plt.grid(True, axis="x", alpha=0.3)
    handles, labels_l = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(fontsize=8, ncol=3, loc="best")
    savefig(out / "combined_10_focus_case_studies_stacked_weight_pct_by_typology.png")

def make_case_study_plots(df: pd.DataFrame, out: Path, top_n: Optional[int]) -> None:
    by_case = out / "by_case_study"
    by_case.mkdir(parents=True, exist_ok=True)

    for (workbook, sheet), g in df.groupby(["workbook", "sheet"], sort=False):
        case = short_case_name(workbook, sheet)
        stem = f"{slug(Path(workbook).stem)}__{slug(sheet)}"

        component_deviation_chart(
            g,
            "weight",
            f"Material/component weight percentage error — {case}",
            by_case / f"{stem}__component_weight_pct_error.png",
            top_n=top_n,
        )
        if workbook == "Calibration_Complete.xlsx" and sheet == "Project Comparison":
            project_weight_pct_error_chart(
                g,
                "Project weight deviation from reference — Calibration Complete",
                by_case / f"{stem}__project_weight_pct_error.png",
                top_n=top_n,
            )
        component_deviation_chart(
            g,
            "carbon",
            f"Material/component carbon deviation — {case}",
            by_case / f"{stem}__component_carbon_deviation.png",
            top_n=top_n,
        )
        composition_share_plot(
            g,
            f"Weight-share composition: reference vs tool — {case}",
            by_case / f"{stem}__weight_share_composition.png",
        )


def write_summary_text(df: pd.DataFrame, out: Path) -> None:
    option = df[df["is_option_total"]].copy()
    comp = df[df["is_component_row"]].copy()

    lines = []
    lines.append("EDCA validation comparison summary")
    lines.append("==================================")
    lines.append(f"Total extracted rows: {len(df)}")
    if "use_in_component_charts" in comp.columns:
        lines.append(f"Component rows detected: {len(comp)}")
        lines.append(f"Component rows used for material deviation charts after AO/AP + hidden-row filter: {int(comp['use_in_component_charts'].sum())}")
    else:
        lines.append(f"Component rows used for material deviation charts: {len(comp)}")
    lines.append(f"Option-total rows: {len(option)}")
    lines.append("")
    lines.append("Detected sheets:")
    for (wb, sheet), g in df.groupby(["workbook", "sheet"], sort=False):
        rw = g["detected_ref_weight_col"].dropna().iloc[0] if not g.empty else "?"
        tw = g["detected_tool_weight_col"].dropna().iloc[0] if not g.empty else "?"
        lines.append(f"  - {wb}::{sheet} | ref weight col {rw}, tool weight col {tw}")

    if not option.empty:
        for col, label in [
            ("pct_error_weight_t", "Weight"),
            ("pct_error_carbon_tco2e", "Carbon"),
        ]:
            vals = option[col].dropna()
            if not vals.empty:
                lines.append("")
                lines.append(f"{label} option-total error (%):")
                lines.append(f"  median: {vals.median():.2f}")
                lines.append(f"  mean:   {vals.mean():.2f}")
                lines.append(f"  min:    {vals.min():.2f}")
                lines.append(f"  max:    {vals.max():.2f}")

    if not comp.empty:
        comp_for_stats = comp
        if "use_in_component_charts" in comp.columns:
            comp_for_stats = comp[comp["use_in_component_charts"]]
        vals = comp_for_stats["pct_error_weight_t"].dropna()
        if not vals.empty:
            lines.append("")
            lines.append("Filtered component-row weight error used in charts (%):")
            lines.append(f"  median: {vals.median():.2f}")
            lines.append(f"  mean:   {vals.mean():.2f}")
            lines.append(f"  min:    {vals.min():.2f}")
            lines.append(f"  max:    {vals.max():.2f}")

    path = out / "validation_summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", action="append", required=True, help="Comparison workbook path. Can be passed multiple times.")
    parser.add_argument("--out", default="figures/validation_comparison", help="Output folder")
    parser.add_argument("--exclude-sheets-regex", default=DEFAULT_SHEET_EXCLUDE_REGEX, help="Sheets to skip")
    parser.add_argument("--top-n", type=int, default=24, help="Maximum options shown in each deviation chart; use 0 for all")
    parser.add_argument(
        "--validation-percent-max",
        type=float,
        default=50.0,
        help=(
            "Maximum absolute workbook Weight Percent allowed for component rows used in "
            "deviation/composition charts. Default 50 means AP must be between -50%% and +50%%. "
            "Use 30 for a stricter ±30%% chart set."
        ),
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Include Excel-hidden rows. By default hidden rows are excluded from component charts.",
    )
    parser.add_argument(
        "--focus-regex",
        default=r"UCSB|MKA|Kumar|Zeitz|Hawkins",
        help="Regex identifying case studies to combine in the focus validation charts.",
    )
    parser.add_argument(
        "--focus-top-n",
        type=int,
        default=0,
        help="Maximum focus case-study typologies to show; 0 means all.",
    )
    parser.add_argument(
        "--project-errors-workbook",
        help=(
            "Optional V5.1 validation workbook containing a Row Results sheet. "
            "When supplied, it replaces the legacy Calibration Complete Project "
            "Comparison error chart with the requested author/typology chart."
        ),
    )
    parser.add_argument(
        "--project-error-sources",
        default=",".join(PROJECT_ERROR_SOURCES),
        help="Comma-separated authors included in the calibrated project-error chart.",
    )
    args = parser.parse_args()

    workbooks = [Path(p) for p in args.workbook]
    missing = [p for p in workbooks if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing workbook(s): " + ", ".join(str(p) for p in missing))
    unsupported = [p for p in workbooks if p.name.lower().endswith("_long.xlsx")]
    if unsupported:
        raise ValueError(
            "The *_Long.xlsx export is not a row-matched comparison workbook and is deliberately excluded. "
            "Use Structural_Literature_Comparison.xlsx instead: " + ", ".join(str(p) for p in unsupported)
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    top_n = None if args.top_n == 0 else args.top_n

    df = load_all(workbooks, exclude_regex=args.exclude_sheets_regex)

    # Only rows with some filled comparison value are useful in outputs.
    useful = df[
        df["has_weight_contrast"]
        | df["has_carbon_contrast"]
        | df["has_weight_pair"]
        | df["has_carbon_pair"]
        | df["has_kg_m2_pair"]
    ].copy()

    # Component charts should match the rows you are actually validating in the workbook.
    # In your sheets, that means AO/AP are filled (Weight Contrast / Weight Percent),
    # AP is not an error/blank, and AP is within the accepted tolerance band.
    # By default, Excel-hidden rows are also excluded.
    useful["use_in_component_charts"] = (
        useful["is_component_row"]
        & useful["has_workbook_weight_validation_pair"]
        & (useful["abs_raw_pct_error_weight_t"] <= args.validation_percent_max)
    )
    if not args.include_hidden:
        useful["use_in_component_charts"] = useful["use_in_component_charts"] & ~useful["is_hidden_excel_row"]

    useful.to_csv(out / "extracted_validation_rows.csv", index=False)
    option = useful[useful["is_option_total"]].copy()
    option.to_csv(out / "extracted_option_totals.csv", index=False)
    comp = useful[useful["is_component_row"]].copy()
    comp.to_csv(out / "extracted_component_rows.csv", index=False)
    comp[comp["use_in_component_charts"]].to_csv(out / "extracted_component_rows_used_for_charts.csv", index=False)

    write_summary_text(useful, out)

    # Combined headline plots.
    parity_plot(
        useful[useful["has_weight_pair"]],
        "ref_weight_t",
        "tool_weight_t",
        "Weight parity plot: reference vs tool, all comparable filled rows",
        "Reference weight (t)",
        "Tool weight (t)",
        out / "combined_01_weight_parity_all_filled_rows.png",
    )
    parity_plot(
        useful[useful["has_weight_pair"]], "ref_weight_t", "tool_weight_t",
        "Weight parity: colour = base material category", "Reference weight (t)", "Tool weight (t)",
        out / "combined_01b_weight_parity_by_material_category.png", color_col="component_category",
    )
    parity_plot(
        option[option["has_weight_pair"]],
        "ref_weight_t",
        "tool_weight_t",
        "Weight parity plot: option totals",
        "Reference option total weight (t)",
        "Tool option total weight (t)",
        out / "combined_02_weight_parity_option_totals.png",
        label_col="ref_option_group",
    )
    parity_plot(
        option[option["has_weight_pair"]], "ref_weight_t", "tool_weight_t",
        "Weight parity: colour = typology/type", "Reference option total weight (t)", "Tool option total weight (t)",
        out / "combined_02b_weight_parity_by_typology.png", color_col="ref_option_group",
    )
    parity_plot(
        option[option["has_carbon_pair"]],
        "ref_carbon_tco2e",
        "tool_carbon_tco2e",
        "Carbon parity plot: option totals",
        "Reference option total carbon (tCO₂e)",
        "Tool option total carbon (tCO₂e)",
        out / "combined_03_carbon_parity_option_totals.png",
        label_col="ref_option_group",
    )
    parity_plot(
        useful[useful["has_carbon_pair"]], "ref_carbon_tco2e", "tool_carbon_tco2e",
        "Carbon parity: colour = base material category", "Reference carbon (tCO₂e)", "Tool carbon (tCO₂e)",
        out / "combined_03b_carbon_parity_by_material_category.png", color_col="component_category",
    )
    parity_plot(
        option[option["has_carbon_pair"]], "ref_carbon_tco2e", "tool_carbon_tco2e",
        "Carbon parity: colour = typology/type", "Reference option total carbon (tCO₂e)", "Tool option total carbon (tCO₂e)",
        out / "combined_03c_carbon_parity_by_typology.png", color_col="ref_option_group",
    )
    parity_plot(
        option[option["has_kg_m2_pair"]],
        "ref_kgco2e_m2",
        "tool_kgco2e_m2",
        "Embodied carbon intensity parity: option totals",
        "Reference carbon intensity (kgCO₂e / m²)",
        "Tool carbon intensity (kgCO₂e / m²)",
        out / "combined_04_kgco2e_per_m2_parity.png",
        label_col="ref_option_group",
    )

    option_error_bar(option, "pct_error_weight_t", "Weight error by option total", out / "combined_05_weight_error_by_option_total.png")
    option_error_bar(option, "pct_error_carbon_tco2e", "Carbon error by option total", out / "combined_06_carbon_error_by_option_total.png")

    component_deviation_chart(
        useful,
        "weight",
        "Material/component weight percentage error by option — all case studies",
        out / "combined_07_component_weight_pct_error_by_option.png",
        top_n=top_n,
    )
    component_deviation_chart(
        useful,
        "carbon_pct",
        "Material/component carbon percentage error by option — all case studies",
        out / "combined_08b_component_carbon_pct_error_by_option.png",
        top_n=top_n,
    )
    component_deviation_chart(
        useful,
        "carbon",
        "Material/component carbon deviation by option — all case studies",
        out / "combined_08_component_carbon_deviation_by_option.png",
        top_n=top_n,
    )

    focus_top_n = None if args.focus_top_n == 0 else args.focus_top_n
    plot_focus_weight_pct_by_typology(useful, out, args.focus_regex, top_n=focus_top_n)
    plot_focus_stacked_category_pct_by_typology(useful, out, args.focus_regex, top_n=focus_top_n)

    make_case_study_plots(useful, out, top_n=top_n)

    if args.project_errors_workbook:
        project_errors_workbook = Path(args.project_errors_workbook)
        if not project_errors_workbook.exists():
            raise FileNotFoundError(f"Missing project-error workbook: {project_errors_workbook}")
        project_error_sources = tuple(
            source.strip() for source in args.project_error_sources.split(",") if source.strip()
        )
        path = plot_calibrated_project_errors(
            project_errors_workbook, out, sources=project_error_sources
        )
        print(f"Saved {path}")
        path = plot_calibrated_focus_stacked_errors(
            project_errors_workbook, out, sources=project_error_sources
        )
        print(f"Saved {path}")

    print("Done.")
    print(f"Figures and extracted CSVs are in: {out.resolve()}")


if __name__ == "__main__":
    main()
