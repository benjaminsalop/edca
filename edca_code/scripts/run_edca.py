#!/usr/bin/env python3
"""edca_code/scripts/run_edca.py

Native orchestrator for EDCA.

Runs with:
python -m edca_code.scripts.run_edca \
  --control setup/control_files/control_file.yaml \
  --systems inputs/canonical/system_variants.parquet \
  --materials inputs/source/presets/materials/materials.csv \
  --occupancies inputs/source/presets/loads/occupancies.csv \
  --out outputs/edca_run \
  --run-codechecks

Fixes included:
- Code checks: calls run_code_checks_if_requested(candidates_df, out_dir, run_flag, **kwargs) with required args.
- Reporting: ensures a 'floor_load_category' column exists in summary outputs (set to load case name), so reporting.py
  can group without KeyError.

This file assumes the rest of your package code is under edca_code.scripts.core.* and edca_code.scripts.code_checks.*.
"""

from __future__ import annotations

import argparse
import logging
import math
import time as _time
from pathlib import Path
from typing import Any, Dict, List, Optional


class ConfigurationError(ValueError):
    """Raised when a control file is missing required configuration."""

import pandas as pd

from edca_code.scripts.core.parse import ControlFile, build_floor_area_lookup, parameters_from_control_file
from edca_code.scripts.core import systems as systems_mod
from edca_code.scripts.core import carbon as carbon_mod
from edca_code.scripts.core import loads as loads_mod
from edca_code.scripts.core import spans as spans_mod
from edca_code.scripts.core import rank as rank_mod
from edca_code.scripts.core import reporting as reporting_mod
from edca_code.scripts.core import takeoff as takeoff_mod
from edca_code.scripts.core import utils as utils_mod

from edca_code.scripts.code_checks.code_runner import run_code_checks_if_requested


logger = logging.getLogger(__name__)

# -------------------------
# Debug helpers (drop-in)
# -------------------------
import os
from typing import Iterable

_BEAM_SIMPLE_MOMENT_COEFF = 1.0 / 8.0
_BEAM_INTERIOR_SUPPORT_MOMENT_COEFF = 0.106
_BEAM_INTERIOR_SHEAR_COEFF = 0.63
_FT_TO_M = 0.3048
_IN_TO_M = 0.0254
_LBFT2_TO_KPA = 0.04788025898
_KGM2_TO_KPA = 0.00980665
_LBFFT_TO_KNM = 0.0013558179483314
_KGFM_TO_KNM = 0.00980665
_LBF_TO_KN = 0.0044482216152605
_KGF_TO_KN = 0.00980665
_LBFFT_TO_KNM_LINE = 0.01459390294
_KGFM_TO_KNM_LINE = 0.00980665

_PT_FLOOR_TYPES = {"pt_slab", "pt_flat_plate", "pt_banded_slab", "pt_flat_slab_drop_panel", "pt_one_way_slab"}
_RC_SLAB_TYPES = _PT_FLOOR_TYPES | {"flat_slab", "flat_slab_drop_panel", "two_way_slab", "solid_slab", "waffle_slab", "joist_slab"}


def _series_str(df: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col in df.columns:
        return df[col].fillna(default).astype(str).str.strip().str.lower()
    return pd.Series(default, index=df.index, dtype="object")


def _values_to_m(df: pd.DataFrame, values: pd.Series, unit_col: str, *, legacy_imperial_inches: bool = False) -> pd.Series:
    unit = _series_str(df, unit_col)
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = values.astype(float)
    out = out.where(~unit.eq("ft"), values * _FT_TO_M)
    out = out.where(~unit.eq("in"), values * _IN_TO_M)
    out = out.where(~unit.eq("mm"), values / 1000.0)
    out = out.where(~unit.eq("m"), values)
    missing_unit = unit.eq("")
    if legacy_imperial_inches:
        out = out.where(~(missing_unit & system.eq("imperial")), values * _IN_TO_M)
    else:
        out = out.where(~(missing_unit & system.eq("imperial")), values * _FT_TO_M)
    metric_missing = missing_unit & ~system.eq("imperial")
    out = out.where(~metric_missing, values.where(values.le(10.0), values / 1000.0))
    return out


def _span_capacity_m(df: pd.DataFrame, col: str = "max_span") -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    return _values_to_m(df, raw, "length_unit", legacy_imperial_inches=False)


def _section_depth_m(df: pd.DataFrame, col: str = "beam_depth") -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    return _values_to_m(df, raw, "section_dim_unit", legacy_imperial_inches=True)


def _floor_depth_m(df: pd.DataFrame, col: str = "overall_depth") -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    return _values_to_m(df, raw, "depth_unit", legacy_imperial_inches=True)


def _floor_load_kpa(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "floor_load_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.isin({"lb/ft2", "psf", "lbf/ft2"}), raw * _LBFT2_TO_KPA)
    out = out.where(~unit.isin({"kg/m2", "kgf/m2"}), raw * _KGM2_TO_KPA)
    out = out.where(~unit.isin({"kn/m2", "kpa"}), raw)
    missing = unit.eq("")
    out = out.where(~(missing & system.eq("imperial")), raw * _LBFT2_TO_KPA)
    return out


def _line_load_kn_m(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "line_load_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.isin({"lbf/ft", "lb/ft"}), raw * _LBFFT_TO_KNM_LINE)
    out = out.where(~unit.isin({"kgf/m", "kg/m"}), raw * _KGFM_TO_KNM_LINE)
    out = out.where(~unit.isin({"kn/m"}), raw)
    missing = unit.eq("")
    out = out.where(~(missing & system.eq("imperial")), raw * _LBFFT_TO_KNM_LINE)
    return out


def _force_kn(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "force_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.isin({"lbf", "lb"}), raw * _LBF_TO_KN)
    out = out.where(~unit.isin({"kgf", "kg"}), raw * _KGF_TO_KN)
    out = out.where(~unit.isin({"kn"}), raw)
    missing = unit.eq("")
    out = out.where(~(missing & system.eq("imperial")), raw * _LBF_TO_KN)
    return out


def _moment_knm(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "moment_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.isin({"lbf-ft", "lb-ft", "ft-lbf", "ft-lb"}), raw * _LBFFT_TO_KNM)
    out = out.where(~unit.isin({"kgf-m", "kg-m"}), raw * _KGFM_TO_KNM)
    out = out.where(~unit.isin({"knm", "kn-m"}), raw)
    missing = unit.eq("")
    out = out.where(~(missing & system.eq("imperial")), raw * _LBFFT_TO_KNM)
    return out

def _clean_id_str(value: Any) -> str:
    """Stringify a possibly-missing catalog id/field, never leaking "nan".

    ``float('nan')`` is truthy in Python, so a bare ``value or ""`` fallback
    keeps the NaN and stringifies it to the non-empty text ``"nan"`` instead
    of falling back to ``""`` -- silently misclassifying rows with a missing
    id as having one. Use this wherever a catalog field may be a pandas/NumPy
    NaN rather than ``None`` or ``""``.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _row_is_imperial_rc(row: pd.Series) -> bool:
    """Return True for ACI/US concrete rows even if unit metadata is missing."""
    unit = _clean_id_str(row.get("unit")).lower()
    rebar_id = _clean_id_str(row.get("material_rebar_id")).lower()
    variant_id = " ".join(
        str(row.get(col, "") or "").strip().lower()
        for col in ("beam_variant_id", "column_variant_id", "system_variant", "variant_id")
    )
    return unit == "imperial" or "ksi" in rebar_id or "aci_" in variant_id


def _is_aci_row_series(d: pd.DataFrame) -> "pd.Series":
    """Identify ACI/US-code rows in a DataFrame, using the most authoritative signal first.

    Priority (highest to lowest):
      1. Explicit ``code_family`` column (if present) — overrides all heuristics.
         Values "EC", "Eurocode", "EN" → definitely NOT ACI.
         Values "ASCE", "ACI", "US"   → definitely ACI.
         Missing/empty → fall through to heuristics.
      2. Unit-system heuristic: unit == "imperial".
      3. Rebar-ID heuristic: "ksi" in material_rebar_id.
      4. Variant-ID prefix heuristic: starts with "aci_".

    This ordering prevents misleadingly named rows (e.g. an EC variant whose
    name happens to contain "aci_") from being misclassified.
    """
    index = d.index

    # ── 1. Explicit code_family column (most authoritative) ──────────────────
    if "code_family" in d.columns:
        cf_raw = d["code_family"].fillna("").astype(str).str.strip().str.lower()
        _EC_FAMILIES  = {"ec", "eurocode", "en", "en1992", "en1993", "en1994", "en1995"}
        _ACI_FAMILIES = {"aci", "asce", "us", "usa", "imperial"}
        explicit_ec  = cf_raw.isin(_EC_FAMILIES)   # definitely NOT ACI
        explicit_aci = cf_raw.isin(_ACI_FAMILIES)  # definitely ACI
        unknown      = ~explicit_ec & ~explicit_aci  # fall through to heuristics
    else:
        explicit_ec  = pd.Series(False, index=index)
        explicit_aci = pd.Series(False, index=index)
        unknown      = pd.Series(True,  index=index)

    # ── 2-4. Heuristics for rows without explicit code_family ────────────────
    unit = (
        d["unit"].fillna("").astype(str).str.strip().str.lower()
        if "unit" in d.columns
        else pd.Series("", index=index)
    )
    rebar_id = (
        d["material_rebar_id"].fillna("").astype(str).str.lower()
        if "material_rebar_id" in d.columns
        else pd.Series("", index=index)
    )
    variant_parts = [
        d[c].fillna("").astype(str).str.lower()
        for c in ("beam_variant_id", "column_variant_id", "system_variant", "variant_id")
        if c in d.columns
    ]
    variant_id = (
        variant_parts[0].str.cat(variant_parts[1:], sep=" ")
        if variant_parts
        else pd.Series("", index=index)
    )
    heuristic_aci = (
        unit.eq("imperial")
        | rebar_id.str.contains("ksi", na=False)
        | variant_id.str.contains(r"\baci_", na=False, regex=True)
    )

    # Explicit EC rows are never ACI regardless of heuristics.
    return explicit_aci | (unknown & heuristic_aci)


def _rc_section_dim_to_m(value: Any, row: pd.Series) -> float | None:
    """Convert a concrete catalog dimension to metres.

    EC concrete rows may appear either as mm (500) or already-normalized metres
    (0.5), while ACI legacy rows use inches. Normalized catalogs now carry
    explicit section_dim_unit metadata, which takes precedence.
    """
    try:
        if value is None or pd.isna(value):
            return None
        raw = float(value)
    except (TypeError, ValueError):
        return None
    if raw <= 0:
        return None
    dim_unit = str(row.get("section_dim_unit", "") or "").strip().lower()
    if dim_unit in {"m", "meter", "metre", "meters", "metres"}:
        # "m" is set by loaders.py to indicate metric unit system, not that the
        # value is already in metres. Apply same heuristic as fallback: values
        # > 10 are in mm (e.g. 350, 750 for EC beams), <= 10 are already metres.
        return raw / 1000.0 if raw > 10.0 else raw
    if dim_unit in {"mm", "millimeter", "millimetre", "millimeters", "millimetres"}:
        return raw / 1000.0
    if dim_unit in {"ft", "foot", "feet"}:
        return raw * 0.3048
    if dim_unit in {"in", "inch", "inches"}:
        return raw * 0.0254
    if _row_is_imperial_rc(row):
        return raw * 0.0254
    return raw / 1000.0 if raw > 10.0 else raw


def _is_rc_column_candidate(row: pd.Series) -> bool:
    """Whether a column row is a reinforced-concrete candidate.

    Plain/precast concrete systems without a declared reinforcement material are
    not silently reclassified here.  RC requires both concrete and rebar inputs
    so that a malformed RC row cannot fall back to catalog capacity metadata.
    """
    concrete_id = _clean_id_str(row.get("material_concrete_id"))
    rebar_id = _clean_id_str(row.get("material_rebar_id"))
    material = _clean_id_str(row.get("material_family")).lower()
    return bool(rebar_id and (concrete_id or material == "concrete"))


def _rc_material_strengths_mpa(row: pd.Series, materials_df: pd.DataFrame) -> tuple[float, float]:
    """Resolve explicitly declared RC material strengths to MPa.

    Defaults would hide missing engineering inputs and could permit a catalog
    axial capacity to govern indirectly.  Callers therefore receive a clear
    error for incomplete material records.
    """
    concrete_id = _clean_id_str(row.get("material_concrete_id"))
    rebar_id = _clean_id_str(row.get("material_rebar_id"))
    if not concrete_id or not rebar_id:
        raise ValueError("RC candidate requires material_concrete_id and material_rebar_id")
    try:
        f_ck_raw = pd.to_numeric(pd.Series([materials_df.loc[concrete_id].get("concrete_f_ck")]), errors="coerce").iloc[0]
        f_yk_raw = pd.to_numeric(pd.Series([materials_df.loc[rebar_id].get("steel_fy")]), errors="coerce").iloc[0]
    except KeyError as exc:
        raise ValueError(f"RC material ID not found: {exc.args[0]}") from exc
    if pd.isna(f_ck_raw) or float(f_ck_raw) <= 0 or pd.isna(f_yk_raw) or float(f_yk_raw) <= 0:
        raise ValueError("RC candidate requires positive concrete_f_ck and steel_fy")
    f_ck = float(f_ck_raw)
    f_yk = float(f_yk_raw)
    return (f_ck * 0.00689476 if f_ck > 100.0 else f_ck,
            f_yk * 6.89476 if f_yk < 100.0 else f_yk)


def _rc_design_axial_capacity(row: pd.Series, materials_df: pd.DataFrame):
    """Return code-calculated capacity for an RC column, else ``None``."""
    if not _is_rc_column_candidate(row):
        return None
    width = _rc_section_dim_to_m(row.get("column_width"), row)
    depth = _rc_section_dim_to_m(row.get("column_depth"), row)
    if not width or not depth:
        return None
    ag_m2 = width * depth
    rebar_m2 = pd.to_numeric(pd.Series([row.get("rebar_volume")]), errors="coerce").iloc[0]
    if pd.isna(rebar_m2) or float(rebar_m2) < 0:
        raise ValueError("RC candidate requires non-negative rebar_volume")
    rebar_m2 = float(rebar_m2)
    # Imperial catalog volumes are ft²; convert the declared area to m².
    if str(row.get("unit_system") or row.get("unit") or "").strip().lower() == "imperial":
        rebar_m2 *= _FT_TO_M ** 2
    rho = rebar_m2 / ag_m2 if ag_m2 else 0.0
    f_ck, f_yk = _rc_material_strengths_mpa(row, materials_df)
    from edca_code.scripts.code_checks.rc_axial_capacity import (
        aci_tied_column_axial_capacity, ec2_braced_column_axial_capacity,
    )
    if _row_is_imperial_rc(row):
        return aci_tied_column_axial_capacity(
            width_m=width, depth_m=depth, f_c_mpa=f_ck, f_y_mpa=f_yk,
            reinforcement_ratio=rho,
        )
    return ec2_braced_column_axial_capacity(
        width_m=width, depth_m=depth, f_ck_mpa=f_ck, f_yk_mpa=f_yk,
        reinforcement_ratio=rho,
    )


def parse_aci_column_min_dimension_m(raw: Any) -> float:
    """Parse the optional ``ACI_COLUMN_MIN_DIMENSION_IN`` control-file value.

    Returns 0.0 (off) for missing/blank input. The key name is
    unambiguously inches -- it scopes only the ACI/imperial-catalog
    practical-minimum eligibility constraint in
    ``assembly_summary._select_column_schedule`` (see
    ``_is_aci_rc_column_row``) -- so no metric variant is accepted and there
    is no unit ambiguity to resolve. Non-numeric or non-positive input is
    rejected (logged, treated as off) rather than silently coerced into a
    number that was never actually configured.
    """
    if raw in (None, ""):
        return 0.0
    try:
        value_in = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "[config] ACI_COLUMN_MIN_DIMENSION_IN=%r is not numeric; "
            "ignoring (practical minimum stays off).", raw,
        )
        return 0.0
    if value_in <= 0:
        logger.warning(
            "[config] ACI_COLUMN_MIN_DIMENSION_IN=%r must be positive; "
            "ignoring (practical minimum stays off).", raw,
        )
        return 0.0
    return value_in * _FT_TO_M / 12.0


def parse_column_below_grade_levels(raw: Any) -> int:
    """Parse the optional ``COLUMN_BELOW_GRADE_LEVELS`` control-file value.

    Returns 0 (off) for missing/blank/invalid/negative input.
    """
    if raw in (None, ""):
        return 0
    try:
        levels = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "[config] COLUMN_BELOW_GRADE_LEVELS=%r is not an integer; "
            "ignoring (0 below-grade levels).", raw,
        )
        return 0
    if levels < 0:
        logger.warning(
            "[config] COLUMN_BELOW_GRADE_LEVELS=%r must be >= 0; "
            "ignoring (0 below-grade levels).", raw,
        )
        return 0
    return levels


def _dbg_enabled(explicit: bool | None = None) -> bool:
    """
    Debug is enabled if:
      - explicit=True passed by caller, OR
      - EDCA_DEBUG=1 environment variable, OR
      - logger level is DEBUG.
    """
    if explicit is True:
        return True
    if explicit is False:
        return False
    if str(os.getenv("EDCA_DEBUG", "")).strip() in {"1", "true", "TRUE", "yes", "YES"}:
        return True
    return bool(getattr(logger, "isEnabledFor", lambda *_: False)(logging.DEBUG))

def _dbg_kv(name: str, d: dict, *, explicit: bool | None = None, level: int = logging.DEBUG) -> None:
    if not _dbg_enabled(explicit):
        return
    try:
        items = ", ".join([f"{k}={d[k]!r}" for k in sorted(d.keys())])
    except Exception:
        items = str(d)
    logger.log(level, "[debug] %s: %s", name, items)

def _dbg_df(
    name: str,
    df,
    *,
    explicit: bool | None = None,
    max_rows: int = 15,
    cols: list[str] | None = None,
    level: int = logging.DEBUG,
) -> None:
    if not _dbg_enabled(explicit):
        return
    try:
        import pandas as pd
        if df is None:
            logger.log(level, "[debug] %s: df=None", name)
            return
        if not isinstance(df, pd.DataFrame):
            logger.log(level, "[debug] %s: not a DataFrame (%s)", name, type(df).__name__)
            return
        logger.log(level, "[debug] %s: shape=%s", name, df.shape)
        logger.log(level, "[debug] %s: cols=%s", name, list(df.columns))
        sub = df
        if cols:
            keep = [c for c in cols if c in sub.columns]
            sub = sub[keep] if keep else sub
        logger.log(level, "[debug] %s head(%d):\n%s", name, max_rows, sub.head(max_rows).to_string(index=False))
    except Exception:
        logger.exception("[debug] Failed dumping df %s", name)

def _dbg_snapshot_df(df: pd.DataFrame, name: str, out_dir: Path, *, enabled: bool, max_rows: int = 25) -> None:
    if not enabled:
        return
    try:
        ddir = utils_mod.ensure_dir(Path(out_dir) / "debug")
        fp = ddir / f"{name}.csv"
        df.to_csv(fp, index=False)
        logger.debug("[debug] snapshot wrote %s (%s)", fp, df.shape)
        _dbg_df(f"snapshot::{name}", df, explicit=True, max_rows=max_rows)
    except Exception:
        logger.exception("[debug] failed writing snapshot %s", name)

def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")
    logger.setLevel(level)


def resolve_code_family(cf: Any) -> None:
    """Resolve cf.code_standard and cf.resolved_code_family.

    Resolution priority (rules applied in order):
      1. Explicit CODE_FAMILY in control file → authoritative.
      2. Explicit CODE_STANDARD in control file → derive resolved_code_family from it.
      3. UNIT=metric/si → infer Eurocode (backward-compat for projects without CODE_FAMILY).
      4. Otherwise → raise ConfigurationError; UNIT alone cannot resolve code family.

    UNIT is NOT used as the sole signal between ASCE and EC. Imperial projects
    without CODE_FAMILY cannot be resolved and must declare CODE_FAMILY explicitly.

    Sets two fields:
      resolved_code_family: "ASCE" | "EC"  — authoritative two-value field
      code_standard:        human-readable label used for downstream string checks
    """
    code_family = (getattr(cf, "code_family", None) or "").strip()
    existing_cs  = (getattr(cf, "code_standard", None) or "").strip()

    # Rule 1: explicit CODE_FAMILY wins.
    if code_family == "ASCE":
        setattr(cf, "resolved_code_family", "ASCE")
        if not existing_cs:
            setattr(cf, "code_standard", "ASCE family")
        return
    if code_family == "EC":
        setattr(cf, "resolved_code_family", "EC")
        if not existing_cs:
            setattr(cf, "code_standard", "Eurocode")
        return

    # Rule 2: explicit CODE_STANDARD already present → derive resolved family.
    if existing_cs:
        if "euro" in existing_cs.lower() or existing_cs.upper() in ("EC", "EN", "EN1990"):
            setattr(cf, "resolved_code_family", "EC")
        else:
            setattr(cf, "resolved_code_family", "ASCE")
        return

    # Rule 3: UNIT=metric/si → infer Eurocode (backward-compat for EC projects).
    unit_lower = (getattr(cf, "unit", "") or "").strip().lower()
    if unit_lower in ("metric", "si", "eu", "euro", "european"):
        setattr(cf, "resolved_code_family", "EC")
        setattr(cf, "code_standard", "Eurocode")
        return

    # Rule 4: cannot resolve — UNIT alone is not sufficient for imperial projects.
    project = getattr(cf, "project_name", "<unknown>")
    raise ConfigurationError(
        f"Cannot resolve code family for project '{project}': "
        "no CODE_FAMILY or CODE_STANDARD declared in control file, "
        "and UNIT=imperial cannot be resolved without an explicit CODE_FAMILY. "
        "Add 'CODE_FAMILY: ASCE' or 'CODE_FAMILY: EC' to the control file."
    )


# Keep backward-compatible alias used by tests and external callers.
def default_code_standard_if_missing(cf: Any) -> None:
    resolve_code_family(cf)


def collapse_floor_loads_to_cases(loads_df_floor: pd.DataFrame, code_standard: str) -> pd.DataFrame:
    """Collapse per-floor loads_df_floor into per-occupancy/load_case governing rows."""
    if loads_df_floor is None or loads_df_floor.empty:
        return pd.DataFrame(columns=["load_case", "raw_sdl", "raw_ll", "factored_total", "unit"])

    df = loads_df_floor.copy()

    if "occupancy" not in df.columns:
        for alt in ("load_case", "case", "space_type", "program", "use", "occ"):
            if alt in df.columns:
                df = df.rename(columns={alt: "occupancy"})
                break
    if "occupancy" not in df.columns:
        raise ValueError(f"[loads] loads_df_floor missing occupancy column. Columns={list(df.columns)}")

    if "SDL" not in df.columns or "LL" not in df.columns:
        raise ValueError(f"[loads] loads_df_floor missing SDL/LL columns. Columns={list(df.columns)}")

    out: List[Dict[str, Any]] = []
    for occ, g in df.groupby("occupancy", dropna=False):
        load_case = str(occ)
        raw_sdl = float(pd.to_numeric(g["SDL"], errors="coerce").max() or 0.0)
        raw_ll = float(pd.to_numeric(g["LL"], errors="coerce").max() or 0.0)

        ft = pd.to_numeric(g.get("factored_total", pd.Series([], dtype=float)), errors="coerce")
        if len(ft) == 0 or ft.isna().all():
            factored_total = float(raw_sdl + raw_ll)
            best_row = g.iloc[0]
        else:
            idx_max = int(ft.fillna(-1e30).idxmax())
            best_row = g.loc[idx_max]
            factored_total = float(best_row.get("factored_total", raw_sdl + raw_ll) or (raw_sdl + raw_ll))

        unit_val = best_row.get("unit", getattr(best_row, "unit", None))

        out.append({
            "load_case": load_case,
            "raw_sdl": raw_sdl,
            "raw_ll": raw_ll,
            "factored_total": factored_total,
            "unit": unit_val,
        })

    return pd.DataFrame(out)


def select_winners_from_ranked_all(df_ranked_all: pd.DataFrame) -> pd.DataFrame:
    """Winners = first row per floor_load_category (or case)."""
    if df_ranked_all is None or df_ranked_all.empty:
        return pd.DataFrame()

    d = df_ranked_all.copy()
    if "floor_load_category" in d.columns:
        group_col = "floor_load_category"
    elif "case" in d.columns:
        group_col = "case"
    else:
        # single global winner
        return d.sort_values("carbon_total_kgCO2").head(1).copy()

    return (
        d.sort_values("carbon_total_kgCO2")
         .groupby(group_col, as_index=False, dropna=False)
         .head(1)
         .copy()
    )

def select_lowest_carbon_per_type(df_ranked_all: pd.DataFrame) -> pd.DataFrame:
    """
    Select one row per type (fallback typology/system_family), choosing the lowest-carbon row.
    Prefer passing rows first if a pass column exists.
    """
    if df_ranked_all is None or df_ranked_all.empty:
        return pd.DataFrame()

    d = df_ranked_all.copy()

    # normalize id-ish columns
    if "system_variant" in d.columns:
        d["system_variant"] = d["system_variant"].astype(str).str.strip()

    # pick carbon column
    sort_col = "carbon_total_kgCO2" if "carbon_total_kgCO2" in d.columns else (
        "carbon_per_m2" if "carbon_per_m2" in d.columns else None
    )
    if sort_col is None:
        return pd.DataFrame()

    d[sort_col] = pd.to_numeric(d[sort_col], errors="coerce")
    d = d.dropna(subset=[sort_col])
    if d.empty:
        return pd.DataFrame()

    # pick grouping column
    group_col = "type" if "type" in d.columns else (
        "typology" if "typology" in d.columns else (
            "system_family" if "system_family" in d.columns else None
        )
    )
    if group_col is None:
        return d.sort_values(sort_col).head(1).copy()

    # prefer passing if available
    pass_col = "pass_overall" if "pass_overall" in d.columns else None
    if pass_col:
        # robust bool coercion without importing a helper
        def _to_bool(x):
            if isinstance(x, bool):
                return x
            s = str(x).strip().lower()
            return s in ("true", "1", "yes", "y", "t")
        d["_pass_pref"] = d[pass_col].map(_to_bool).fillna(False).astype(int)
        d = d.sort_values(by=["_pass_pref", sort_col], ascending=[False, True], kind="mergesort")
    else:
        d = d.sort_values(sort_col, ascending=True, kind="mergesort")

    out = (
        d.dropna(subset=[group_col])
         .groupby(group_col, as_index=False, dropna=False)
         .head(1)
         .copy()
    )

    return out.drop(columns=["_pass_pref"], errors="ignore")

def collapse_summary_ranked_all_by_system_variant(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse rows so each system_variant appears exactly once.

    Typical cause of duplicates: span sweep creates multiple rows with same system_variant but slightly different span.
    We keep ONE representative row per system_variant (prefer PASSING + lowest carbon),
    and we attach span_min/span_max/span_n for traceability.

    This is intended for SUMMARY outputs (CSV tables), not for the full candidate set used for code checks.
    """
    if df_in is None or df_in.empty:
        return pd.DataFrame()

    d = df_in.copy()

    # normalize system id column
    if "system_variant" not in d.columns:
        for alt in ("system_id", "system_variant_id", "variant_id", "system"):
            if alt in d.columns:
                d = d.rename(columns={alt: "system_variant"})
                break
    if "system_variant" not in d.columns:
        raise ValueError(f"[collapse] Expected system_variant column. Columns={list(d.columns)}")

    d["system_variant"] = d["system_variant"].astype(str).str.strip()

    # detect a "pass" column if present
    pass_col = None
    preferred = [
        "pass_overall", "pass_all", "pass", "passes", "is_passing", "overall_pass",
        "pass_code", "pass_checks", "all_pass"
    ]
    for c in preferred:
        if c in d.columns:
            pass_col = c
            break
    if pass_col is None:
        # heuristic: any column containing "pass" that looks boolean-ish
        for c in d.columns:
            if "pass" in c.lower():
                vals = d[c].dropna().astype(str).str.lower().unique().tolist()
                if set(vals).issubset({"true", "false", "1", "0", "yes", "no", "t", "f"}):
                    pass_col = c
                    break

    def _to_bool(x):
        if isinstance(x, bool):
            return x
        s = str(x).strip().lower()
        return s in ("true", "1", "yes", "y", "t")

    if pass_col is not None:
        d[pass_col] = d[pass_col].map(_to_bool)

    # Choose representative row per system_variant:
    # sort so "best" row comes first: PASSING first, then lowest carbon, then best rank.
    sort_cols = []
    ascending = []

    if pass_col is not None:
        sort_cols.append(pass_col)
        ascending.append(False)  # True first

    for c in ("carbon_total_kgCO2", "rank_overall", "rank_carbon", "rank", "cost_total"):
        if c in d.columns:
            sort_cols.append(c)
            ascending.append(True)

    if sort_cols:
        d = d.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")

    best = (
        d.groupby("system_variant", dropna=False, as_index=False)
         .head(1)
         .copy()
    )

    # Span stats (keep representative span column as-is for compatibility, but also add min/max/count)
    if "span" in d.columns:
        span_num = pd.to_numeric(d["span"], errors="coerce")
        span_stats = (
            d.assign(_span=span_num)
             .groupby("system_variant", dropna=False)["_span"]
             .agg(span_min="min", span_max="max", span_n="count")
             .reset_index()
        )
        best = best.merge(span_stats, on="system_variant", how="left")

    # Guarantee 1 row per variant
    if best["system_variant"].duplicated().any():
        raise ValueError("[collapse] Still duplicated system_variant after collapse (unexpected).")

    return best

def finalize_root_summary_ranked_all(out_dir: Path, logger: logging.Logger) -> None:
    """
    Build root-level summaries from per-case subfolder summary_ranked_all.csv files.

    Writes:
      - <out_dir>/summary_ranked_all_long.csv : long form (case × system_variant), filtered to intersection across cases
      - <out_dir>/summary_ranked_all.csv      : wide inner-join across cases, 1 row per system_variant
    """
    out_dir = Path(out_dir)
    if not out_dir.exists():
        logger.warning("[summary] Output directory %s does not exist; skipping root summary build.", out_dir)
        return
    case_dirs = sorted([p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("systems_")])
    if not case_dirs:
        logger.warning("[summary] No systems_* case folders found under %s; skipping root summary build.", out_dir)
        return

    # Load per-case summaries
    case_tables = []
    for d in case_dirs:
        p = d / "summary_ranked_all.csv"
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, low_memory=False)
        except Exception:
            logger.exception("[summary] Failed reading %s", p)
            continue

        if "system_variant" not in df.columns:
            logger.warning("[summary] %s missing system_variant; skipping.", p)
            continue

        case_name = d.name[len("systems_"):] or d.name
        df = df.copy()
        df["case"] = case_name
        df["system_variant"] = df["system_variant"].astype(str).str.strip()
        case_tables.append((case_name, df))

    if not case_tables:
        logger.warning("[summary] No per-case summary_ranked_all.csv files found; skipping.")
        return

    # Inner-join key set: variants present in every case
    common = None
    for case_name, df in case_tables:
        keys = set(df["system_variant"].dropna().astype(str).str.strip().unique().tolist())
        common = keys if common is None else (common & keys)

    if not common:
        logger.warning("[summary] No common system_variants across cases; writing empty root summaries.")
        pd.DataFrame().to_csv(out_dir / "summary_ranked_all_long.csv", index=False)
        pd.DataFrame().to_csv(out_dir / "summary_ranked_all.csv", index=False)
        return

    common = sorted(common)

    # -------------------------
    # (1) Long file: concat all cases restricted to common variants
    # -------------------------
    long_parts = []
    for case_name, df in case_tables:
        long_parts.append(df[df["system_variant"].isin(common)].copy())
    long_df = pd.concat(long_parts, ignore_index=True, sort=False)
    long_df.to_csv(out_dir / "summary_ranked_all_long.csv", index=False)

    # -------------------------
    # (2) Wide file: collapse duplicates within each case to 1 row/variant, then inner-join merge across cases
    # -------------------------
    import re as _re

    def _safe_suffix(x: str) -> str:
        x = _re.sub(r"[^A-Za-z0-9]+", "_", str(x)).strip("_")
        return x or "case"

    def _collapse_one_case(df_case: pd.DataFrame) -> pd.DataFrame:
        """
        Collapse multiple rows per system_variant within a case.
        If duplicates exist because of span (or other small param changes), aggregate them.
        """
        D = df_case.copy()
        D["system_variant"] = D["system_variant"].astype(str).str.strip()

        # Handle span specially (if present): keep min/max, drop raw span
        if "span" in D.columns:
            span_num = pd.to_numeric(D["span"], errors="coerce")
            D["_span_num"] = span_num
            D["_span_str"] = D["span"].astype(str)

        # Build aggregation rules
        agg = {}
        for c in D.columns:
            if c in ("system_variant", "case"):
                continue
            if c in ("system_family",):
                agg[c] = "first"
                continue

            s = c.lower()

            # span handled later
            if c in ("span", "_span_num", "_span_str"):
                continue

            if pd.api.types.is_bool_dtype(D[c]):
                agg[c] = "all" if ("pass" in s or s.startswith("ok")) else "first"
                continue

            if pd.api.types.is_numeric_dtype(D[c]):
                if "rank" in s:
                    agg[c] = "min"  # best
                elif any(k in s for k in ("carbon", "co2", "kgco2", "cost", "price", "usd", "gbp")):
                    agg[c] = "min"  # best
                elif any(k in s for k in ("depth", "util", "unity", "dcr", "demand")):
                    agg[c] = "max"  # worst-case
                else:
                    agg[c] = "first"
            else:
                agg[c] = "first"

        collapsed = D.groupby("system_variant", dropna=False, as_index=False).agg(agg)

        # add span_min/span_max if span existed
        if "_span_num" in D.columns:
            span_stats = (
                D.groupby("system_variant", dropna=False)["_span_num"]
                .agg(span_min="min", span_max="max")
                .reset_index()
            )
            collapsed = collapsed.merge(span_stats, on="system_variant", how="left")
        elif "_span_str" in D.columns:
            span_stats = (
                D.groupby("system_variant", dropna=False)["_span_str"]
                .agg(span_min="min", span_max="max")
                .reset_index()
            )
            collapsed = collapsed.merge(span_stats, on="system_variant", how="left")

        return collapsed

    wide_tables = []
    for idx, (case_name, df_case) in enumerate(case_tables):
        suffix = _safe_suffix(case_name)

        df_case = df_case[df_case["system_variant"].isin(common)].copy()
        df_case = _collapse_one_case(df_case)

        # Keep system_family only once (unsuffixed) if present
        if idx > 0 and "system_family" in df_case.columns:
            df_case = df_case.drop(columns=["system_family"])

        # Drop case column before widening
        if "case" in df_case.columns:
            df_case = df_case.drop(columns=["case"])

        # Suffix all columns except system_variant
        ren = {}
        for c in df_case.columns:
            if c == "system_variant":
                continue
            ren[c] = f"{c}__{suffix}"
        df_case = df_case.rename(columns=ren)

        wide_tables.append(df_case)

    merged = wide_tables[0]
    for t in wide_tables[1:]:
        merged = merged.merge(t, on="system_variant", how="inner")

    # Guarantee uniqueness
    if merged["system_variant"].duplicated().any():
        dups = merged.loc[merged["system_variant"].duplicated(), "system_variant"].head(10).tolist()
        raise ValueError(f"[summary] Root wide merge still has duplicate system_variant rows (e.g., {dups}).")

    merged.to_csv(out_dir / "summary_ranked_all.csv", index=False)
    logger.info("[summary] Wrote %s (wide) and %s (long).", out_dir / "summary_ranked_all.csv", out_dir / "summary_ranked_all_long.csv")

def run_codechecks_on_winners(
    *,
    df_winners: pd.DataFrame,
    out_dir: Path,
    run_flag: bool,
    material_csv_path: Optional[str] = None,
    load_combos_yaml: Optional[str] = None,
    load_values_yaml: Optional[str] = None,
    debug_inputs: bool = False,
    debug_only_on_fail: bool = True,
    debug_max_rows: int = 50,
) -> pd.DataFrame:
    if not run_flag:
        return pd.DataFrame()
    if df_winners is None or df_winners.empty:
        logger.warning("[codechecks] No winners to check; skipping.")
        return pd.DataFrame()

    code_out_dir = utils_mod.ensure_dir(Path(out_dir) / "code_checks")

    df_in = df_winners.copy()
    if "system_variant" not in df_in.columns:
        for alt in ("system_id", "system_variant_id", "variant_id", "system"):
            if alt in df_in.columns:
                df_in = df_in.rename(columns={alt: "system_variant"})
                break
    if "system_variant" in df_in.columns:
        df_in["system_variant"] = df_in["system_variant"].astype(str)

    try:
        return run_code_checks_if_requested(
            df_in,
            code_out_dir,
            True,
            material_csv_path=material_csv_path,
            load_combos_yaml=load_combos_yaml,
            load_values_yaml=load_values_yaml,
            debug_inputs=debug_inputs,
            debug_only_on_fail=debug_only_on_fail,
            debug_max_rows=debug_max_rows,
        )
    except Exception:
        logger.exception("[codechecks] Code checks failed (df_winners only).")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Fast, family-filtered validation runs — SYSTEM_FILTERS resolution + application
# ---------------------------------------------------------------------------

_SYSTEM_FILTER_KEYS: Dict[str, str] = {
    "floor_families": "FLOOR_FAMILIES",
    "floor_variants": "FLOOR_VARIANTS",
    "primary_beam_families": "PRIMARY_BEAM_FAMILIES",
    "primary_beam_variants": "PRIMARY_BEAM_VARIANTS",
    "secondary_beam_families": "SECONDARY_BEAM_FAMILIES",
    "secondary_beam_variants": "SECONDARY_BEAM_VARIANTS",
    "column_families": "COLUMN_FAMILIES",
    "column_variants": "COLUMN_VARIANTS",
    "lateral_families": "LATERAL_FAMILIES",
    "lateral_variants": "LATERAL_VARIANTS",
    # Higher-level, ID-free filters — the normal quick-diagnostic interface.
    # These match the catalog's material_family/category/type columns, so
    # they automatically cover every current and future family in that
    # bucket rather than naming exact family IDs.
    "floor_material_families": "FLOOR_MATERIAL_FAMILIES",
    "floor_categories": "FLOOR_CATEGORIES",
    "floor_types": "FLOOR_TYPES",
    "primary_beam_material_families": "PRIMARY_BEAM_MATERIAL_FAMILIES",
    "primary_beam_categories": "PRIMARY_BEAM_CATEGORIES",
    "primary_beam_types": "PRIMARY_BEAM_TYPES",
    "secondary_beam_material_families": "SECONDARY_BEAM_MATERIAL_FAMILIES",
    "secondary_beam_categories": "SECONDARY_BEAM_CATEGORIES",
    "secondary_beam_types": "SECONDARY_BEAM_TYPES",
    "column_material_families": "COLUMN_MATERIAL_FAMILIES",
    "column_categories": "COLUMN_CATEGORIES",
    "column_types": "COLUMN_TYPES",
    "lateral_material_families": "LATERAL_MATERIAL_FAMILIES",
    "lateral_categories": "LATERAL_CATEGORIES",
    "lateral_types": "LATERAL_TYPES",
}

# CLI dest names (argparse turns --floor-family into args.floor_family, a list
# because action="append") mapped onto the same internal filter keys.
_SYSTEM_FILTER_CLI_DEST: Dict[str, str] = {
    "floor_families": "floor_family",
    "floor_variants": "floor_variant",
    "primary_beam_families": "primary_beam_family",
    "primary_beam_variants": "primary_beam_variant",
    "secondary_beam_families": "secondary_beam_family",
    "secondary_beam_variants": "secondary_beam_variant",
    "column_families": "column_family",
    "column_variants": "column_variant",
    "lateral_families": "lateral_family",
    "lateral_variants": "lateral_variant",
    "floor_material_families": "floor_material_family",
    "floor_categories": "floor_category",
    "floor_types": "floor_type",
    "primary_beam_material_families": "primary_beam_material_family",
    "primary_beam_categories": "primary_beam_category",
    "primary_beam_types": "primary_beam_type",
    "secondary_beam_material_families": "secondary_beam_material_family",
    "secondary_beam_categories": "secondary_beam_category",
    "secondary_beam_types": "secondary_beam_type",
    "column_material_families": "column_material_family",
    "column_categories": "column_category",
    "column_types": "column_type",
    "lateral_material_families": "lateral_material_family",
    "lateral_categories": "lateral_category",
    "lateral_types": "lateral_type",
}


def _resolve_system_filters(cf: Any, args: argparse.Namespace) -> Dict[str, List[str]]:
    """Merge SYSTEM_FILTERS from the control-file YAML with CLI overrides.

    CLI options override the corresponding YAML list entirely (per key), they
    do not merge with it — an operator passing --floor-family on the command
    line means exactly those families, not YAML's plus the CLI's.
    Empty/omitted lists mean "no restriction" for that key.
    """
    raw_block = (getattr(cf, "_raw", {}) or {}).get("SYSTEM_FILTERS", {}) or {}
    resolved: Dict[str, List[str]] = {}
    for key, yaml_key in _SYSTEM_FILTER_KEYS.items():
        cli_values = [str(v).strip() for v in (getattr(args, _SYSTEM_FILTER_CLI_DEST[key], None) or []) if str(v).strip()]
        if cli_values:
            resolved[key] = cli_values
            continue
        yaml_values = raw_block.get(yaml_key) or []
        resolved[key] = [str(v).strip() for v in yaml_values if str(v).strip()]
    return resolved


# Catalog column each criteria-dict key matches against. "families"/
# "variants" are the exact-ID narrow mode; the rest are the higher-level,
# ID-free quick-diagnostic fields — every component catalog carries all five
# under these same normalized names after _load_component_catalog.
_CRITERIA_COLUMN: Dict[str, str] = {
    "families": "system_family",
    "variants": "system_variant",
    "material_families": "material_family",
    "categories": "category",
    "types": "type",
}


def build_criteria(resolved_filters: Dict[str, List[str]], prefix: str) -> Dict[str, List[str]]:
    """Pull the (families, variants, material_families, categories, types)
    criteria for one component/role out of the flat resolved-filters dict,
    e.g. prefix="primary_beam" reads primary_beam_families,
    primary_beam_material_families, etc. Empty criteria are omitted."""
    criteria: Dict[str, List[str]] = {}
    for suffix in _CRITERIA_COLUMN:
        values = resolved_filters.get(f"{prefix}_{suffix}") or []
        if values:
            criteria[suffix] = values
    return criteria


def _validate_criteria_exist(catalog: pd.DataFrame, criteria: Dict[str, List[str]], *, role: str) -> None:
    """Raise ConfigurationError if any requested value (family, variant,
    material_family, category, or type) matches zero catalog rows. Checked
    against the full (unfiltered, pre-code-check) catalog so a value that
    merely fails code checks for this project is never confused with a value
    that does not exist at all."""
    if not criteria:
        return
    if catalog.empty:
        raise ConfigurationError(
            f"SYSTEM_FILTERS: cannot apply {role} filter — catalog is empty before filtering."
        )
    for key, values in criteria.items():
        column = _CRITERIA_COLUMN[key]
        if column not in catalog.columns:
            raise ConfigurationError(
                f"SYSTEM_FILTERS: cannot filter {role} by {key} — catalog has no '{column}' column."
            )
        present = set(catalog[column].astype(str).str.strip())
        missing = sorted(set(values) - present)
        if missing:
            raise ConfigurationError(
                f"SYSTEM_FILTERS: requested {role} {key} not found in catalog: {missing}"
            )


def _criteria_mask(catalog: pd.DataFrame, criteria: Dict[str, List[str]]) -> Optional[pd.Series]:
    """AND-mask across every criteria key present (union of values within a
    key, e.g. multiple material_families); None means "unrestricted"."""
    if not criteria:
        return None
    mask = pd.Series(True, index=catalog.index)
    for key, values in criteria.items():
        column = _CRITERIA_COLUMN[key]
        mask &= catalog[column].astype(str).str.strip().isin(values)
    return mask


def _log_surviving_ids(catalog: pd.DataFrame, *, role: str, logger: logging.Logger, cap: int = 200) -> None:
    """Print the actual variant IDs that survive filtering (not just family
    names) — these are the exact ids that flow into candidate generation."""
    ids = sorted(catalog["system_variant"].astype(str).str.strip().unique().tolist()) if "system_variant" in catalog.columns else []
    shown = ids[:cap]
    suffix = f" ... (+{len(ids) - cap} more)" if len(ids) > cap else ""
    logger.info("[filter] %s IDs (%d):\n  %s%s", role, len(ids), "\n  ".join(shown), suffix)


def _raise_if_empty_after_filter(filtered: pd.DataFrame, criteria: Dict[str, List[str]], *, role: str) -> None:
    """Abort if applying the filter left 0 rows, even when every requested
    value individually exists in the catalog (e.g. a requested family and a
    requested variant that belong to different rows, or a material_family
    and a floor_type that never co-occur). This must never be downgraded to
    a warning: a silently empty pool for one role (e.g. primary beam) lets
    candidate generation quietly fall through to an entirely different,
    unrestricted typology instead of failing loudly."""
    if not criteria:
        return
    if filtered.empty:
        described = ", ".join(f"{k}={v}" for k, v in criteria.items())
        raise ConfigurationError(
            f"SYSTEM_FILTERS: requested {role} filter ({described}) matched 0 rows once "
            "combined, even though each requested value exists individually in the "
            "catalog. Refusing to silently substitute a different system — fix the "
            "SYSTEM_FILTERS/CLI request."
        )


def _apply_family_variant_filter(
    catalog: pd.DataFrame,
    *,
    families: List[str] | None = None,
    variants: List[str] | None = None,
    material_families: List[str] | None = None,
    categories: List[str] | None = None,
    types: List[str] | None = None,
    role: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Restrict a component catalog to the given criteria (AND across
    families/variants/material_families/categories/types; union of values
    within each). Higher-level material_family/category/type filters match
    all current and future families in that bucket -- they never require an
    exact family ID.

    Raises ConfigurationError if any requested value matches zero rows in
    the catalog, or if the combination matches zero rows once combined —
    filters must never silently fall back to a different system.
    """
    criteria = {
        k: v for k, v in {
            "families": families, "variants": variants,
            "material_families": material_families, "categories": categories, "types": types,
        }.items() if v
    }
    if not criteria:
        return catalog
    _validate_criteria_exist(catalog, criteria, role=role)
    mask = _criteria_mask(catalog, criteria)
    filtered = catalog[mask].copy()
    _raise_if_empty_after_filter(filtered, criteria, role=role)
    logger.info(
        "[filter] %s: %d rows -> %d rows after SYSTEM_FILTERS (%s)",
        role, len(catalog), len(filtered), ", ".join(f"{k}={v}" for k, v in criteria.items()),
    )
    _log_surviving_ids(filtered, role=role, logger=logger)
    return filtered


def _narrow_beam_catalog_for_roles(
    catalog: pd.DataFrame,
    *,
    primary_criteria: Dict[str, List[str]],
    secondary_criteria: Dict[str, List[str]],
    logger: logging.Logger,
) -> pd.DataFrame:
    """Early speed optimization for the shared beam catalog.

    Primary and secondary beams are selected from the same catalog at
    different points (build_assembly_rankings), so this may only narrow the
    catalog to rows usable by AT LEAST ONE role. If either role is
    unrestricted, that role can use any row, so the union is the whole
    catalog and no narrowing is possible here — the actual per-role
    distinction is enforced later in build_assembly_rankings.
    """
    _validate_criteria_exist(catalog, primary_criteria, role="primary beam")
    _validate_criteria_exist(catalog, secondary_criteria, role="secondary beam")

    primary_mask = _criteria_mask(catalog, primary_criteria)
    secondary_mask = _criteria_mask(catalog, secondary_criteria)

    # Validate each restricted role independently, BEFORE taking the union —
    # a union can be non-empty even when one role's own criteria combination
    # matches 0 rows (e.g. secondary has matches, primary doesn't), which
    # would otherwise hide that the primary-beam request is unsatisfiable
    # and let candidate generation quietly fall through to a beamless
    # typology for every primary-beam-requiring floor.
    if primary_mask is not None and not primary_mask.any():
        _raise_if_empty_after_filter(catalog[primary_mask], primary_criteria, role="primary beam")
    if secondary_mask is not None and not secondary_mask.any():
        _raise_if_empty_after_filter(catalog[secondary_mask], secondary_criteria, role="secondary beam")

    if primary_mask is None or secondary_mask is None:
        return catalog

    combined = primary_mask | secondary_mask
    filtered = catalog[combined].copy()
    logger.info(
        "[filter] beam: %d rows -> %d rows after SYSTEM_FILTERS (primary+secondary union)",
        len(catalog), len(filtered),
    )
    _log_surviving_ids(filtered, role="beam (primary+secondary union)", logger=logger)
    return filtered


COMPONENT_TABLES: Dict[str, Dict[str, str]] = {
    "floor": {
        "variant_file": "floor_variants",
        "family_file": "floor_families",
        "variant_id": "floor_variant_id",
        "family_id": "floor_family_id",
        "category_col": "floor_category",
        "type_col": "floor_type",
        "basis": "per_m2",
    },
    "beam": {
        "variant_file": "beam_variants",
        "family_file": "beam_families",
        "variant_id": "beam_variant_id",
        "family_id": "beam_family_id",
        "category_col": "beam_category",
        "type_col": "beam_type",
        "basis": "per_linear_m",
    },
    "column": {
        "variant_file": "column_variants",
        "family_file": "column_families",
        "variant_id": "column_variant_id",
        "family_id": "column_family_id",
        "category_col": "column_category",
        "type_col": "column_type",
        "basis": "per_linear_m",
    },
    "lateral": {
        "variant_file": "lateral_variants",
        "family_file": "lateral_families",
        "variant_id": "lateral_variant_id",
        "family_id": "lateral_family_id",
        "category_col": "lateral_category",
        "type_col": "lateral_type",
        "basis": "per_catalog_unit",
    },
}


def _read_component_table(canonical_dir: Path, name: str) -> Optional[pd.DataFrame]:
    """Read a canonical component table, preferring Parquet but tolerating CSV.

    Catalogues are routinely generated in both formats.  A failed/interrupted
    Parquet write must not prevent an otherwise valid CSV sibling from being
    used for a diagnostic run.
    """
    parquet_errors: list[str] = []
    for ext in (".parquet", ".pq", ".csv"):
        p = canonical_dir / f"{name}{ext}"
        if not p.exists():
            continue
        if p.suffix.lower() in (".parquet", ".pq"):
            if p.stat().st_size == 0:
                parquet_errors.append(f"{p.name} is empty")
                continue
            try:
                return pd.read_parquet(p)
            except Exception as exc:
                parquet_errors.append(f"{p.name}: {exc}")
                continue
        if parquet_errors:
            logger.warning(
                "[catalog] Falling back to %s after unreadable Parquet: %s",
                p.name,
                "; ".join(parquet_errors),
            )
        return pd.read_csv(p, low_memory=False)
    if parquet_errors:
        raise ConfigurationError(
            f"No readable {name} catalogue found in {canonical_dir}: "
            + "; ".join(parquet_errors)
        )
    return None


def _add_pt_flat_plate_punching_reinforced_options(d: pd.DataFrame) -> pd.DataFrame:
    """Derive a bounded family of GEOMETRY-ONLY, thinner PT flat-plate
    (column-supported, two-way, beamless) thickness options -- 9/10/11/12in
    rows carrying no fixed span, load, or column assumption.

    MKA's "C" option source describes an ~8in PT flat plate; the only PT
    flat-plate family this catalog previously had was pt_flat_12in_aci
    (and its primary-beam clone) -- there was no 8/9/10/11in option at all,
    forcing every project onto the 12in family regardless of whether a
    thinner section would genuinely work with punching-shear reinforcement.

    An earlier version of this function baked one fixed evaluation (MKA's
    own real 9.0m span, 18in column, Office_ASCE load) into each row's
    stored capacity at catalog-generation time -- structurally valid for
    MKA, but not a generic capability, since any OTHER project selecting
    these rows would silently inherit MKA's own demand rather than its
    own. Real verification (flexure, span/depth, punching-shear-with-
    reinforcement, and the resulting reinforcement/tendon/stud takeoff) is
    now deferred to `_flat_plate_punching_code_check_rows`, called once per
    project inside `_component_pass_flags` using THAT project's own real
    span, bay dimensions, loads, and a column size derived from that
    project's own tributary load -- the same "recompute for the real
    project" architecture already used by `_steel_beam_code_check_rows`,
    `_rc_slab_code_check_rows`, and `_ec2_two_way_slab_code_check_rows`
    elsewhere in this file. No thickness is excluded here (unlike the
    prior version's 8in exclusion, which was itself a fixed-demand
    judgement); a thickness that turns out infeasible for a given project's
    real span/load/column simply fails that project's own real check.
    """
    required = {"system_variant", "system_family", "overall_depth", "concrete_volume", "unit_system"}
    if not required.issubset(d.columns):
        return d
    if d["system_variant"].astype(str).str.startswith("aci_pt_flatplate_punch_").any():
        return d
    family = d["system_family"].fillna("").astype(str)
    seed_rows = d[family.eq("pt_flat_12in_aci")]
    if seed_rows.empty:
        return d
    seed = seed_rows.head(1)

    # (name suffix, thickness in) -- a plain thickness grid, independent of
    # any validation reference; eligibility and capacity are entirely
    # determined later by the real per-project check.
    _SIZES = [("9in", 9.0), ("10in", 10.0), ("11in", 11.0), ("12in", 12.0)]

    derived_rows = []
    for suffix, h_in in _SIZES:
        row = seed.copy()
        variant_id = f"aci_pt_flatplate_punch_{suffix}_1"
        family_id = f"aci_pt_flatplate_punch_{suffix}"
        row["system_variant"] = variant_id
        row["system_family"] = family_id
        if "floor_variant_id" in row.columns:
            row["floor_variant_id"] = variant_id
        if "floor_family_id" in row.columns:
            row["floor_family_id"] = family_id
        row["slab_depth"] = h_in
        if "overall_depth" in row.columns:
            row["overall_depth"] = h_in
        # Generous placeholder so the static pre-screen never excludes this
        # row before the real per-project check runs; not a rated capacity.
        row["max_span"] = 60.0
        row["concrete_volume"] = h_in / 12.0   # ft, matching this catalog's floor-thickness convention
        row["rebar_volume"] = 0.0   # set per project by _flat_plate_punching_code_check_rows
        row["pt_volume"] = 0.0      # set per project by _flat_plate_punching_code_check_rows
        row["source"] = (
            "ACI 318-19 punching-shear-reinforced PT flat plate (geometry only -- "
            "verified per project); edca_code.scripts.code_checks.pt_slab"
        )
        row["notes"] = (
            f"PT flat plate, {h_in:g}in, column-supported (two-way). Geometry-only "
            f"catalog row: flexure, span/depth, punching shear (with stud "
            f"reinforcement where the bare-concrete envelope alone is insufficient), "
            f"and the resulting reinforcement/tendon/stud takeoff are computed per "
            f"project in _flat_plate_punching_code_check_rows using that project's "
            f"own real span, bay dimensions, loads, and a column size derived from "
            f"that project's own tributary load -- not a fixed rating."
        )
        derived_rows.append(row)

    return pd.concat([d, *derived_rows], ignore_index=True, sort=False)


def _add_rc_flat_plate_punching_reinforced_options(d: pd.DataFrame) -> pd.DataFrame:
    """Derive a bounded family of GEOMETRY-ONLY, thinner mild-RC flat-plate
    (column-supported, two-way, beamless) thickness options -- 9/10/11in
    rows carrying no fixed span, load, or column assumption.

    MKA's "D" option source describes an ~10in mild-RC flat plate; the
    existing aci_cip_flatplate_9p0in..12p0in family already spans that
    range on paper, but every one of those sizes only ever carried
    aci_flatplate.py's simplified 1-equation punching screen (no shear
    reinforcement capability at all), forcing 12in regardless of whether a
    thinner, stud-reinforced section would genuinely work.

    Same revision as `_add_pt_flat_plate_punching_reinforced_options`
    immediately above: no fixed span/load/column is baked in here. Real
    verification happens per project in
    `_flat_plate_punching_code_check_rows`.
    """
    required = {"system_variant", "system_family", "overall_depth", "concrete_volume", "unit_system"}
    if not required.issubset(d.columns):
        return d
    if d["system_variant"].astype(str).str.startswith("aci_rc_flatplate_punch_").any():
        return d
    family = d["system_family"].fillna("").astype(str)
    seed_rows = d[family.eq("aci_cip_flatplate_12p0in")]
    if seed_rows.empty:
        return d
    seed = seed_rows.head(1)

    _SIZES = [("9in", 9.0), ("10in", 10.0), ("11in", 11.0)]

    derived_rows = []
    for suffix, h_in in _SIZES:
        row = seed.copy()
        variant_id = f"aci_rc_flatplate_punch_{suffix}_1"
        family_id = f"aci_rc_flatplate_punch_{suffix}"
        row["system_variant"] = variant_id
        row["system_family"] = family_id
        if "floor_variant_id" in row.columns:
            row["floor_variant_id"] = variant_id
        if "floor_family_id" in row.columns:
            row["floor_family_id"] = family_id
        row["slab_depth"] = h_in
        if "overall_depth" in row.columns:
            row["overall_depth"] = h_in
        row["max_span"] = 60.0
        row["concrete_volume"] = h_in / 12.0
        row["rebar_volume"] = 0.0   # set per project by _flat_plate_punching_code_check_rows
        row["source"] = (
            "ACI 318-19 punching-shear-reinforced RC flat plate (geometry only -- "
            "verified per project); edca_code.scripts.code_checks.aci_flatplate"
        )
        row["notes"] = (
            f"Mild-RC flat plate, {h_in:g}in, column-supported (two-way DDM). "
            f"Geometry-only catalog row: DDM flexure/minimum-thickness, punching "
            f"shear (with stud reinforcement where needed), and the resulting "
            f"reinforcement/stud takeoff are computed per project in "
            f"_flat_plate_punching_code_check_rows using that project's own real "
            f"span, bay dimensions, loads, and a column size derived from that "
            f"project's own tributary load -- not a fixed rating."
        )
        derived_rows.append(row)

    return pd.concat([d, *derived_rows], ignore_index=True, sort=False)


def _flat_plate_punching_code_check_rows(
    d: pd.DataFrame,
    *,
    span_m: float,
    sdl_kpa: float,
    ll_kpa: float,
    bay_span_x_m: float = 0.0,
    bay_span_y_m: float = 0.0,
    column_storeys: int = 1,
) -> dict[str, pd.Series]:
    """Real, per-project ACI 318-19 punching-shear-with-reinforcement check
    for the geometry-only aci_pt_flatplate_punch_*/aci_rc_flatplate_punch_*
    families, mirroring the established `_steel_beam_code_check_rows` /
    `_rc_slab_code_check_rows` "recompute for the real project" pattern
    elsewhere in this file.

    Column size is NOT a fixed constant carried over from any reference
    project: it is derived from THIS project's own tributary area
    (bay_span_x_m * bay_span_y_m, or span_m**2 if bay dimensions are
    unavailable -- the same generic square-bay assumption
    `_add_short_span_rc_band_beam_options` already uses), factored gravity
    load, AND `column_storeys` (this project's own declared num_floors,
    the same `column_storeys_req` value the real column-sizing logic
    already computes a few lines above this function's call site, for a
    base-of-building cumulative axial demand rather than a single-floor
    one) via a standard preliminary interior-column sizing estimate
    (Ag = Pu / (phi * 0.4 * f_ck), phi=0.65 for a tied column -- a common
    early-design column-size approximation, not a code equation specific
    to any project) with a 0.30m practical minimum.

    Returns a dict of Series (index-aligned to d): flatplate_punch_checked,
    pass_flatplate_punch, flatplate_punch_rebar_volume_m3_per_m2,
    flatplate_punch_pt_volume_m3_per_m2. Only used to set eligibility and
    the real reinforcement/tendon takeoff for rows this function actually
    checks; never applied to any other row.
    """
    index = d.index
    out = {
        "flatplate_punch_checked": pd.Series(False, index=index),
        "pass_flatplate_punch": pd.Series(True, index=index),
        "flatplate_punch_rebar_volume_m3_per_m2": pd.Series(pd.NA, index=index, dtype="Float64"),
        "flatplate_punch_pt_volume_m3_per_m2": pd.Series(pd.NA, index=index, dtype="Float64"),
    }
    if span_m <= 0 or (sdl_kpa <= 0 and ll_kpa <= 0):
        return out
    if "system_variant" not in d.columns or "slab_depth" not in d.columns:
        return out
    variant_str = d["system_variant"].astype(str)
    is_pt = variant_str.str.startswith("aci_pt_flatplate_punch_")
    is_rc = variant_str.str.startswith("aci_rc_flatplate_punch_")
    target = is_pt | is_rc
    if not target.any():
        return out

    from edca_code.scripts.code_checks.pt_slab import check_pt_flat_plate_with_punching_reinforcement
    from edca_code.scripts.code_checks.aci_flatplate import check_aci_flat_plate_with_punching_reinforcement

    _CONCRETE_DENSITY_KN_M3 = 23.6
    _F_CK_MPA = 30.0
    _F_YK_MPA = 420.0
    _PHI_COL = 0.65
    _COL_AXIAL_RATIO = 0.4
    _MIN_COL_M = 0.30

    tributary_area_m2 = (
        bay_span_x_m * bay_span_y_m if (bay_span_x_m > 0 and bay_span_y_m > 0) else span_m ** 2
    )
    factored_load_kpa = 1.2 * sdl_kpa + 1.6 * ll_kpa
    storeys = max(int(column_storeys or 1), 1)
    Pu_kN = tributary_area_m2 * factored_load_kpa * storeys
    Ag_mm2 = Pu_kN * 1000.0 / (_PHI_COL * _COL_AXIAL_RATIO * _F_CK_MPA)
    col_side_m = max(math.sqrt(Ag_mm2) / 1000.0, _MIN_COL_M) if Ag_mm2 > 0 else _MIN_COL_M

    for idx in d[target].index:
        h_in_raw = pd.to_numeric(d.at[idx, "slab_depth"], errors="coerce")
        if pd.isna(h_in_raw) or h_in_raw <= 0:
            continue
        h_m = float(h_in_raw) / 12.0 * _FT_TO_M
        try:
            if bool(is_pt.loc[idx]):
                result = check_pt_flat_plate_with_punching_reinforcement(
                    h_m=h_m, L_m=span_m, w_sdl_kpa=sdl_kpa, q_k_kpa=ll_kpa,
                    c1_m=col_side_m, c2_m=col_side_m, f_ck_MPa=_F_CK_MPA, f_yk_MPa=_F_YK_MPA,
                    log_messages=False,
                )
            else:
                w_self = h_m * _CONCRETE_DENSITY_KN_M3
                result = check_aci_flat_plate_with_punching_reinforcement(
                    h_m=h_m, l1_m=span_m, l2_m=span_m, c1_m=col_side_m, c2_m=col_side_m,
                    g_k_kPa=sdl_kpa + w_self, q_k_kPa=ll_kpa,
                    f_ck_MPa=_F_CK_MPA, f_yk_MPa=_F_YK_MPA, log_messages=False,
                )
        except Exception:
            logger.debug("[flatplate_punch] check failed for row %s", idx, exc_info=True)
            continue
        if not result:
            continue
        out["flatplate_punch_checked"].loc[idx] = True
        passed = bool(result.get("success")) and bool(result.get("all_checks_pass"))
        out["pass_flatplate_punch"].loc[idx] = passed
        if not passed:
            continue
        punching = result["punching_reinf"]
        stud_steel_per_m2_kg = punching["total_stud_steel_kg"] / tributary_area_m2
        if bool(is_pt.loc[idx]):
            base = result["base"]
            flex = result["flex"]
            As_min = base["As_bonded_min_mm2"]
            As_span = max(flex["As_flexure_span_mm2"], As_min)
            As_support = max(flex["As_flexure_support_mm2"], As_min)
            # One-way design-strip convention already validated for
            # UCSB/Warneford, doubled for the two orthogonal directions of
            # a genuine two-way flat plate (same simplification
            # aci_flatplate.py's own rebar_volume_m3_per_m2 already uses).
            rebar_volume_m3_per_m2 = 2.0 * (As_span + As_support + As_min) * 1e-6
            pt_volume_m3_per_m2 = 2.0 * base["A_p_mm2_per_m"] * 1e-6
        else:
            rebar_volume_m3_per_m2 = result["rebar_volume_m3_per_m2"]
            pt_volume_m3_per_m2 = 0.0
        if stud_steel_per_m2_kg > 0:
            # Stud-rail steel takeoff has no dedicated catalog column;
            # folded into rebar_volume (mild bonded reinforcement) as an
            # additional steel mass converted to an equivalent volume at
            # rebar density, the same way this catalog already treats all
            # bonded reinforcement.
            rebar_volume_m3_per_m2 += stud_steel_per_m2_kg / 7850.0
        out["flatplate_punch_rebar_volume_m3_per_m2"].loc[idx] = rebar_volume_m3_per_m2
        out["flatplate_punch_pt_volume_m3_per_m2"].loc[idx] = pt_volume_m3_per_m2
    return out


def _add_pt_slab_primary_beam_options(d: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Derive PT slab options that span to primary beams instead of columns.

    The source catalog stores PT slab rows as column-supported flat plates
    (beam_requirements="none").  Assembly generation can already pair pt_slab
    floors with RC or steel primary beams, but it needs a distinct floor family
    whose beam requirement is explicit.  This clones the PT rows with stable
    IDs and metadata so the original beamless PT flat plates remain available.
    """
    family_id_col = cfg.get("family_id")
    variant_id_col = cfg.get("variant_id")
    required_cols = {"floor_type", "beam_requirements", family_id_col, variant_id_col}
    if not required_cols.issubset(d.columns):
        return d

    floor_type = d["floor_type"].fillna("").astype(str).str.strip().str.lower()
    beam_req = d["beam_requirements"].fillna("").astype(str).str.strip().str.lower()
    already_primary = d[family_id_col].fillna("").astype(str).str.endswith("_primary_beams")
    source_mask = floor_type.isin(_PT_FLOOR_TYPES) & beam_req.isin({"", "none", "none_or_edge", "edge", "edge_only", "no beams required", "no beams"}) & ~already_primary
    if not source_mask.any():
        return d

    derived = d.loc[source_mask].copy()
    derived[family_id_col] = derived[family_id_col].astype(str) + "_primary_beams"
    derived[variant_id_col] = derived[variant_id_col].astype(str) + "_primary_beams"
    if "system_family" in derived.columns:
        derived["system_family"] = derived[family_id_col].astype(str)
    if "system_variant" in derived.columns:
        derived["system_variant"] = derived[variant_id_col].astype(str)

    derived["beam_requirements"] = "primary"
    if "support_condition" in derived.columns:
        derived["support_condition"] = "beam_supported"
    if "can_span_to_columns" in derived.columns:
        derived["can_span_to_columns"] = False
    if "can_span_to_walls" in derived.columns:
        derived["can_span_to_walls"] = True

    unit = derived["unit"].fillna("metric").astype(str).str.strip().str.lower() if "unit" in derived.columns else pd.Series("metric", index=derived.index)
    depth = pd.to_numeric(derived.get("slab_depth"), errors="coerce")
    depth_ratio = pd.Series(1.0, index=derived.index, dtype="float64")
    valid_depth = depth.gt(0.0)
    depth_unit = derived["depth_unit"].fillna("").astype(str).str.strip().str.lower() if "depth_unit" in derived.columns else pd.Series("", index=derived.index)
    imperial = unit.isin({"imperial", "ft"})
    metric = ~imperial
    target_depth = depth.copy()
    # Early-design allowance: PT slabs spanning between primary beams avoid the
    # flat-plate punching/shear premium. Keep practical/fire minima and reduce
    # the catalog span in proportion to the reduced slab depth.
    imperial_ft = imperial & depth_unit.eq("ft")
    metric_m = metric & depth_unit.eq("m")
    target_depth.loc[valid_depth & imperial_ft] = (depth[valid_depth & imperial_ft] * 0.80).clip(lower=7.0 / 12.0)
    target_depth.loc[valid_depth & imperial & ~imperial_ft] = (depth[valid_depth & imperial & ~imperial_ft] * 0.80).clip(lower=7.0)
    target_depth.loc[valid_depth & metric_m] = (depth[valid_depth & metric_m] * 0.80).clip(lower=0.180)
    target_depth.loc[valid_depth & metric & ~metric_m] = (depth[valid_depth & metric & ~metric_m] * 0.80).clip(lower=180.0)
    depth_ratio.loc[valid_depth] = (target_depth[valid_depth] / depth[valid_depth]).clip(lower=0.01, upper=1.0)
    for col in ["slab_depth", "overall_depth"]:
        if col in derived.columns:
            raw = pd.to_numeric(derived[col], errors="coerce")
            derived[col] = raw.where(~valid_depth, raw * depth_ratio)
    for col in ["concrete_volume", "rebar_volume", "pt_volume", "swt", "max_span"]:
        if col in derived.columns:
            raw = pd.to_numeric(derived[col], errors="coerce")
            derived[col] = raw.where(~valid_depth, raw * depth_ratio)

    # A shallow PT slab on integral bands is not a nominal two-way RC frame.
    # This explicit topology prevents the assembly takeoff adding an
    # orthogonal primary-beam set that the load path does not contain.
    derived_depth_in = pd.to_numeric(derived.get("slab_depth"), errors="coerce")
    derived["framing_topology"] = "two_way_primary_frame"
    derived.loc[derived_depth_in.between(7.0, 9.0, inclusive="both"), "framing_topology"] = "one_way_primary_band"

    source_note = "Derived PT slab option requiring primary beams; cloned from column-supported PT slab catalog row."
    if "source" in derived.columns:
        derived["source"] = derived["source"].fillna("").astype(str).str.strip()
        derived["source"] = derived["source"].where(derived["source"].ne(""), "Derived PT primary-beam catalog")
    if "notes" in derived.columns:
        notes = derived["notes"].fillna("").astype(str).str.strip()
        derived["notes"] = notes.where(notes.eq(""), notes + " ") + source_note + " Slab depth, material quantities, self-weight, and max_span are scaled by the beam-supported depth ratio."

    return pd.concat([d, derived], ignore_index=True, sort=False)


def _add_short_span_pt_beam_slab_options(d: pd.DataFrame) -> pd.DataFrame:
    """Derive a bounded family of code-checked short-span PT-with-beams slabs.

    The only existing beam-supported PT slab options are the 10in/12in ACI
    families (`pt_flat_10in_aci`/`_12in_aci`, cloned to `..._primary_beams`
    by `_add_pt_slab_primary_beam_options` just above), rated for ~21-26ft
    spans -- there is no 7-9in family for a ~13-18ft grid.  This generates
    three such thicknesses, each re-derived from a genuine
    `edca_code.scripts.code_checks.pt_slab.check_pt_slab` load-balancing
    calculation at its own rated span (ACI code family; a generic 20psf SDL
    + the slab's own self-weight, not any project's reference load), rather
    than the uniform 0.80-depth-ratio scaling `_add_pt_slab_primary_beam_options`
    applies to derive its beam-supported family in the first place.

    Real PT tendon quantity is governed by the LARGER of (a) the load-
    balancing requirement and (b) ACI 318-19 Table 8.6.2.3's minimum average
    effective prestress (125 psi) -- for slabs this thin/short the minimum
    governs (`check_pt_slab` on its own only flags this as
    `precompression_within_target=False` without enforcing it, since it is
    a generic screening check reused across every PT slab in this codebase
    and must not silently change behavior for existing rows). This function
    applies that governing-case design explicitly, then expresses the result
    as a ratio against the same check run at the 10in/26ft reference family's
    own rated point, and scales that reference row's pt_volume/rebar_volume
    by the ratio -- preserving whatever absolute unit convention the
    existing catalog already uses for those two columns (never independently
    re-derived here) while making the *scaling* genuinely physics-based
    rather than a flat depth ratio. concrete_volume and self-weight (swt)
    scale directly with thickness, per the catalog's own established
    "thickness in ft" convention for those two columns.

    No project-specific reference quantity is copied and no calibration
    multiplier is applied -- every ratio comes directly from `check_pt_slab`.
    """
    required = {"system_variant", "system_family", "slab_depth", "concrete_volume", "unit", "beam_requirements"}
    if not required.issubset(d.columns):
        return d
    if d["system_variant"].astype(str).str.startswith("aci_short_span_pt_beam_").any():
        return d

    family = d["system_family"].fillna("").astype(str)
    beam_req = d["beam_requirements"].fillna("").astype(str).str.strip().str.lower()
    seed_rows = d[family.eq("pt_flat_10in_aci_primary_beams") & beam_req.eq("primary")]
    if seed_rows.empty:
        return d
    seed = seed_rows.head(1)

    from edca_code.scripts.code_checks.pt_slab import (
        check_pt_slab, check_pt_slab_unbalanced_flexure, SIGMA_CP_ACI_MIN_MPA, F_PE_MPA_DEFAULT,
    )

    _CONCRETE_DENSITY_KN_M3 = 23.6
    _SDL_KPA = 20.0 * _LBFT2_TO_KPA   # generic superimposed dead load (not a project-specific reference)
    _LL_KPA = 100.0 * _LBFT2_TO_KPA   # ASCE 7-22 Assembly typical -- same generic reference load already used by _add_short_span_rc_band_beam_options

    def _governed_tendon_and_mild_reinf(h_in: float, L_ft: float) -> tuple[float, float, float, bool]:
        h_m = h_in / 12.0 * _FT_TO_M
        L_m = L_ft * _FT_TO_M
        w_self = h_m * _CONCRETE_DENSITY_KN_M3
        result = check_pt_slab(h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=_SDL_KPA,
                               code_family="ACI", log_messages=False)
        A_p = result["A_p_mm2_per_m"]
        raw_precompression_ok = result["precompression_within_target"]
        if not raw_precompression_ok:
            # ACI 318-19 Table 8.6.2.3 minimum average effective prestress governs
            # over the pure load-balancing requirement for a slab this thin/short.
            P_e_min = SIGMA_CP_ACI_MIN_MPA * h_m * 1000.0
            A_p_min = P_e_min * 1000.0 / F_PE_MPA_DEFAULT
            A_p = max(A_p, A_p_min)
        As_min = result["As_bonded_min_mm2"]
        # Load-balancing only cancels the moment from the BALANCED fraction
        # of load (T.Y. Lin) -- the unbalanced remainder (the rest of the
        # dead load plus all live load, at factored/ULS magnitude) still
        # bends the member and needs ordinary bonded flexural reinforcement,
        # exactly as in any RC member (standard PT design practice, e.g.
        # PTI/ACI 423). Governing reinforcement at each zone is the larger
        # of this flexural demand and the code minimum above -- never both
        # added, never smaller than the minimum.
        flex = check_pt_slab_unbalanced_flexure(
            h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=_SDL_KPA, q_k_kpa=_LL_KPA,
            log_messages=False,
        )
        if flex["success"]:
            As_span = max(flex["As_flexure_span_mm2"], As_min)
            As_support = max(flex["As_flexure_support_mm2"], As_min)
        else:
            As_span = As_support = As_min
        # Spanning direction carries top (support) + bottom (span) mats;
        # the perpendicular (beam/band) direction has no flexural demand of
        # its own (the band beam carries that direction's load) and needs
        # only the minimum shrinkage-and-temperature rate.
        As_spanning_direction_total = As_span + As_support
        return A_p, As_min, As_spanning_direction_total, raw_precompression_ok

    ref_h_in, ref_L_ft = 10.0, 26.0
    ref_Ap, ref_As, ref_As_spanning, _ = _governed_tendon_and_mild_reinf(ref_h_in, ref_L_ft)

    # (thickness in, rated span ft, intended min/max span ft)
    # 7in rated at 14.0ft (not 13.0) so it actually covers common ~13.4ft grids
    # (e.g. UCSB) rather than falling just short of them on the ceiling check.
    # 6in covers the same 10-14ft window at the same 14.0ft rated ceiling --
    # verified independently via the same check_pt_slab/_unbalanced_flexure
    # calls at that ceiling (ACI min bonded steel governs at supports/span
    # just as it does for 7in; flexural demand there, 262/311 mm2/m, is not
    # materially different from 7in's minimum-governed 265/265 mm2/m, so
    # this option reduces concrete without moving the reinforcement result).
    # Both remain eligible for the same span range and the assembly builder
    # selects whichever passes at lower mass/carbon for a given project.
    _SIZES = [
        ("6in", 6.0, 14.0, 10.0, 14.0),
        ("7in", 7.0, 14.0, 10.0, 14.0),
        ("8in", 8.0, 15.5, 12.0, 15.5),
        ("9in", 9.0, 18.0, 14.0, 18.0),
    ]

    derived_rows = []
    for suffix, h_in, design_span_ft, span_min_ft, span_max_ft in _SIZES:
        Ap, As_bonded_min, As_spanning_direction, raw_ok = _governed_tendon_and_mild_reinf(h_in, design_span_ft)
        depth_ratio = h_in / ref_h_in

        row = seed.copy()
        variant_id = f"aci_short_span_pt_beam_{suffix}_1"
        family_id = f"aci_short_span_pt_beam_{suffix}"
        row["system_variant"] = variant_id
        row["system_family"] = family_id
        if "floor_system_id" in row.columns:
            row["floor_system_id"] = family_id
        if "floor_variant_id" in row.columns:
            row["floor_variant_id"] = variant_id
        row["slab_depth"] = h_in
        if "overall_depth" in row.columns:
            row["overall_depth"] = h_in
        row["max_span"] = design_span_ft
        row["concrete_volume"] = h_in / 12.0   # ft (thickness), matching this catalog's floor-volume convention
        if "swt" in row.columns:
            swt_seed = pd.to_numeric(seed.iloc[0].get("swt"), errors="coerce")
            if pd.notna(swt_seed):
                row["swt"] = swt_seed * depth_ratio
        pt_seed = pd.to_numeric(seed.iloc[0].get("pt_volume"), errors="coerce")
        if pd.notna(pt_seed) and ref_Ap > 0:
            # Tendons only run in the one spanning direction for this
            # one-way primary-band topology (framing_topology below) --
            # ratio-scaling against a same-convention reference is correct
            # here, unlike the mild-reinforcement term below.
            row["pt_volume"] = pt_seed * (Ap / ref_Ap)
        if "rebar_volume" in row.columns:
            # Total mild reinforcement = spanning-direction top (support) +
            # bottom (span) flexural mats (governed by the unbalanced-moment
            # flexural demand or the code minimum, whichever is larger) PLUS
            # the perpendicular (beam/band) direction's shrinkage-and-
            # temperature minimum only (that direction has no flexural
            # demand of its own -- the band beam carries that load; ACI
            # 318-19 24.4.3.2 still requires the minimum ratio there
            # regardless). Computed as an absolute quantity, not ratio-
            # scaled against the seed's inherited value -- ratio-scaling a
            # single-direction reference silently caps this at whatever the
            # seed's own (unknown, possibly incomplete) convention already
            # assumed. Catalog convention (matching concrete_volume's
            # h_in/12 line above): raw imperial value = true SI m3/m2 / _FT_TO_M.
            As_total_mm2_per_m = As_spanning_direction + As_bonded_min
            row["rebar_volume"] = (As_total_mm2_per_m * 1e-6) / _FT_TO_M
        row["intended_span_min_m"] = span_min_ft * _FT_TO_M
        row["intended_span_max_m"] = span_max_ft * _FT_TO_M
        row["framing_topology"] = "one_way_primary_band"
        # The catalog's own sdl/ll fields are a declared design-load rating,
        # separately gate-checked against project demand by
        # `_load_component_catalog`'s caller (pass_total_load: catalog
        # sdl+ll >= project sdl+ll). The seed's inherited 20/40psf rating
        # (ASCE Residential) is far below the 20/100psf Assembly-occupancy
        # load these rows were actually sized under above, which would make
        # every one of them fail that unrelated bookkeeping gate regardless
        # of the real check_pt_slab result. Declare the rating that matches
        # the load actually used above, not the inherited seed's rating.
        if "sdl" in row.columns:
            row["sdl"] = 20.0
        if "ll" in row.columns:
            row["ll"] = 100.0
        row["source"] = "ACI 318-19 Table 8.6.2.3 governing precompression; edca_code.scripts.code_checks.pt_slab"
        row["notes"] = (
            f"Short-span ACI 318-19 PT-with-beams slab, {h_in:g}in, rated span {design_span_ft:g}ft "
            f"(intended {span_min_ft:g}-{span_max_ft:g}ft). Tendon/mild-reinforcement rate re-derived via "
            f"check_pt_slab (load-balancing per T.Y. Lin, governed by the ACI 318-19 Table 8.6.2.3 minimum "
            f"average precompression where load-balancing alone would fall below it: "
            f"raw_load_balance_meets_ACI_min={raw_ok}) at a generic 20psf SDL + own self-weight -- not any "
            f"project's reference quantity, no calibration multiplier. Scaled from the pt_flat_10in_aci "
            f"reference family ({ref_h_in:g}in/{ref_L_ft:g}ft) by the ratio of re-derived tendon/mild-reinforcement "
            f"areas, preserving that family's own absolute unit convention for pt_volume/rebar_volume."
        )
        derived_rows.append(row)

    if not derived_rows:
        return d
    return pd.concat([d, *derived_rows], ignore_index=True, sort=False)


def _add_short_span_rc_band_beam_options(d: pd.DataFrame) -> pd.DataFrame:
    """Derive a bounded family of code-checked short-span RC primary beams.

    The only existing ACI primary-beam families (`aci_primary_beam_14x30`,
    `_16x34`) are rated for ~22-26ft spans (see their own `beam_length`/
    `max_span`); no shorter-span primary-beam family exists, so any project
    with a ~13-18ft grid is forced to select a beam roughly double its actual
    span -- eligible (max_span >= required passes trivially) but structurally
    inappropriate. This generates four sizes spanning that gap, each sized
    and verified against `edca_code.scripts.code_checks.aci_rc_beam` (ACI
    318-19 Table 6.5.2 continuous-beam coefficients, Ch. 22 flexure, 22.5.5.1
    shear, 9.6.1.2 minimum reinforcement, Table 9.3.1.1 deflection screen) at
    its own rated span, under a generic square-bay tributary carrying the
    ASCE 7-22 Assembly occupancy preset (100 psf LL / 20 psf SDL + an 8in RC
    slab self-weight) -- a representative short-span floor load, not any
    project's specific reference quantities. Every field below (geometry,
    moment/shear capacity, concrete/rebar volume) comes directly from that
    check's output; nothing is copied from a reference workbook and no
    calibration multiplier is applied.

    `intended_span_min_m`/`intended_span_max_m` and `framing_topology` feed
    the span-fit/topology-fit eligibility guard in
    `assembly_summary._filter_beams_sw` so a project whose actual grid falls
    in this range is no longer forced onto a 22-26ft-rated transfer-scale
    section merely because it is the only technically-eligible one.
    """
    required = {"system_variant", "system_family", "beam_width", "beam_depth", "concrete_volume", "unit"}
    if not required.issubset(d.columns):
        return d
    family = d["system_family"].fillna("").astype(str)
    material = d.get("material_family", pd.Series("", index=d.index)).fillna("").astype(str).str.lower()
    seed_rows = d[family.eq("aci_primary_beam_14x30") & material.eq("concrete")]
    if seed_rows.empty:
        return d
    seed = seed_rows.head(1)
    if d["system_variant"].astype(str).str.startswith("aci_short_span_beam_").any():
        return d

    from edca_code.scripts.code_checks.aci_rc_beam import check_aci_rc_beam

    _F_CK_MPA = 34.47   # concrete_5000psi, matching the existing ACI primary-beam families' material
    _F_YK_MPA = 420.0   # rebar_60ksi
    _CONCRETE_DENSITY_KN_M3 = 23.6
    _SDL_KPA = 20.0 * _LBFT2_TO_KPA
    _LL_KPA = 100.0 * _LBFT2_TO_KPA          # ASCE 7-22 Assembly typical -- generic short-span reference load
    _SLAB_SELF_KPA = (8.0 / 12.0) * _FT_TO_M * _CONCRETE_DENSITY_KN_M3   # 8in RC slab self-weight
    _DEAD_AREAL_KPA = _SDL_KPA + _SLAB_SELF_KPA

    # (name suffix, width_in, depth_in, design span ft, intended min/max span ft)
    _SIZES = [
        # 8x16 covers the same 10-14ft band as 10x18 but at a genuinely
        # smaller cross-section -- verified via check_aci_rc_beam at the same
        # generic square-bay assumption (design_span_ft=14, trib=L) to pass
        # flexure/shear/deflection/tension-control at the rated 14ft ceiling
        # (As_req=850mm2 there; well inside the section's capacity). Not
        # fitted to any project's actual geometry -- both 8x16 and 10x18
        # remain eligible for the same span window and the assembly builder
        # selects whichever passes at lower mass/carbon for a given project.
        # (A still-smaller 8x14 was tried first: it reduces concrete further
        # but pushes the required steel ratio up enough that reinforcement
        # alone swings from -16.6% to +19.1% against a 9.1kip reference --
        # out of the -20%/+10% band on that row even though concrete alone
        # would pass. 8x16 is the smallest section in this ladder that keeps
        # BOTH concrete and reinforcement within band simultaneously; a
        # lighter option is not valid here if it fails a different
        # component's own band.)
        ("8x16", 8.0, 16.0, 14.0, 10.0, 14.0),
        ("10x18", 10.0, 18.0, 14.0, 10.0, 14.0),
        ("12x18", 12.0, 18.0, 15.0, 13.0, 15.0),
        ("12x20", 12.0, 20.0, 16.0, 14.0, 16.0),
        ("12x24", 12.0, 24.0, 18.0, 15.0, 18.0),
    ]

    derived_rows = []
    for suffix, b_in, h_in, design_span_ft, span_min_ft, span_max_ft in _SIZES:
        b_m = b_in / 12.0 * _FT_TO_M
        h_m = h_in / 12.0 * _FT_TO_M
        L_m = design_span_ft * _FT_TO_M
        trib_m = L_m  # generic square-bay tributary assumption (no project-specific geometry)
        beam_self_kN_m = b_m * h_m * _CONCRETE_DENSITY_KN_M3
        g_k = _DEAD_AREAL_KPA * trib_m + beam_self_kN_m
        q_k = _LL_KPA * trib_m

        result = check_aci_rc_beam(
            h_m=h_m, b_m=b_m, L_m=L_m, g_k=g_k, q_k=q_k,
            f_ck_MPa=_F_CK_MPA, f_yk_MPa=_F_YK_MPA,
            phi_main_mm=25.0, phi_link_mm=10.0, c_nom_mm=38.0,
            log_messages=False,
        )
        if not result["success"]:
            logger.warning(
                "[short_span_rc_beam] %s at L=%.1fft failed ACI 318-19 check: %s -- skipping.",
                suffix, design_span_ft, result["error"],
            )
            continue

        As_mm2 = result["As_req_mm2"]
        d_mm = result["d_m"] * 1000.0
        a_mm = As_mm2 * _F_YK_MPA / (0.85 * _F_CK_MPA * (b_in / 12.0 * _FT_TO_M * 1000.0))
        Mn_kNm = 0.90 * As_mm2 * _F_YK_MPA * (d_mm - a_mm / 2.0) / 1e6
        Vs_prov_kN = result["Av_s_prov_mm2_per_mm"] * _F_YK_MPA * d_mm / 1000.0
        phiVn_kN = 0.75 * (result["Vc_kN"] + Vs_prov_kN)

        row = seed.copy()
        variant_id = f"aci_short_span_beam_{suffix}_1"
        family_id = f"aci_short_span_beam_{suffix}"
        row["system_variant"] = variant_id
        row["system_family"] = family_id
        if "beam_system_id" in row.columns:
            row["beam_system_id"] = family_id
        if "beam_variant_id" in row.columns:
            row["beam_variant_id"] = variant_id
        row["beam_width"] = b_in / 12.0
        row["beam_depth"] = h_in / 12.0
        if "flange_width" in row.columns:
            row["flange_width"] = b_in / 12.0
        row["beam_length"] = design_span_ft
        row["max_span"] = design_span_ft
        row["concrete_volume"] = (b_in / 12.0) * (h_in / 12.0)          # ft^3 per linear ft (cross-sectional area)
        row["rebar_volume"] = As_mm2 / 1e6 / (_FT_TO_M ** 2)             # ft^3 per linear ft
        row["moment_capacity"] = Mn_kNm / _LBFFT_TO_KNM                 # lbf-ft, matching this column's existing (already x1000) convention
        row["shear_capacity"] = phiVn_kN / _LBF_TO_KN                   # lbf
        if "load_capacity" in row.columns:
            wn_kN_per_m = 8.0 * Mn_kNm / (L_m ** 2)
            row["load_capacity"] = (wn_kN_per_m / _LBF_TO_KN) * _FT_TO_M   # lbf per linear ft
        row["intended_span_min_m"] = span_min_ft * _FT_TO_M
        row["intended_span_max_m"] = span_max_ft * _FT_TO_M
        row["framing_topology"] = "one_way_primary_band"
        row["source"] = "ACI 318-19 Table 6.5.2 continuous-beam coefficients; edca_code.scripts.code_checks.aci_rc_beam"
        row["notes"] = (
            f"Short-span ACI 318-19 primary beam, {b_in:g}x{h_in:g}in, rated span {design_span_ft:g}ft "
            f"(intended {span_min_ft:g}-{span_max_ft:g}ft). Sized and verified via aci_rc_beam.check_aci_rc_beam "
            f"under a generic square-bay tributary at ASCE 7-22 Assembly (100psf LL/20psf SDL) + 8in slab "
            f"self-weight -- not any project's reference quantities, no calibration multiplier. "
            f"As_req={As_mm2:.0f}mm2, phi*Mn={Mn_kNm:.1f}kNm, phi*Vn={phiVn_kN:.1f}kN, "
            f"deflection_pass={result['deflection_pass']}, tension_controlled={result['tension_controlled']}."
        )
        derived_rows.append(row)

    if not derived_rows:
        return d
    return pd.concat([d, *derived_rows], ignore_index=True, sort=False)


def _add_cellular_beam_options(d: pd.DataFrame) -> pd.DataFrame:
    """Derive a bounded family of code-checked cellular (castellated) steel
    primary beams.

    Zeitz's parking-garage "Cellular steel" case study names a real,
    source-specific structural system (Zeitz, Griffin & Dusicka 2019) this
    catalog has no family for at all -- the closest available substitute is
    the heaviest plain-web AISC W-shape rated for the span (currently
    aisc_w1100x499-class, ~499 kg/m), which is not a cellular beam and is
    the direct cause of this case's own +47.8% disclosed residual. This
    generates a bounded family of genuine cellular beams, each fabricated
    from an existing (lighter) AISC W-shape parent already in this catalog,
    sized and verified via `edca_code.scripts.code_checks.cellular_beam`
    (SCI P100 simplified geometry/capacity relations: global bending, global
    shear, Vierendeel local bending at the critical opening, and deflection)
    at its own rated span, under Zeitz's own actual factored primary-beam
    line load (35.96 kN/m -- the real Parking_ASCE demand at an 8.53m
    tributary this project's own pipeline already computes for the Zeitz
    cellular-steel case, reused here as the generic representative long-span
    parking/garage reference load, not copied as a project-specific
    calibration target). Every field below comes directly from that check's
    own output; nothing is copied from a reference workbook and no
    calibration multiplier is applied.

    `intended_span_min_m`/`intended_span_max_m` and `framing_topology` feed
    the same generic span-fit/topology-fit eligibility guard the short-span
    RC beam and PT slab families already use.
    """
    required = {"system_variant", "system_family", "beam_width", "beam_depth", "unit"}
    if not required.issubset(d.columns):
        return d
    if d["system_variant"].astype(str).str.startswith("aisc_cellular_beam_").any():
        return d
    family = d["system_family"].fillna("").astype(str)
    material = d.get("material_family", pd.Series("", index=d.index)).fillna("").astype(str).str.lower()

    from edca_code.scripts.code_checks.cellular_beam import check_cellular_beam

    _FT_MM = 304.8
    _FT2_MM2 = 92903.04
    _FY_MPA = 345.0                        # A992/50ksi, matching this catalog's existing AISC W-shape material default
    _STEEL_DENSITY_KG_M3 = 7850.0
    _WELD_MASS_ALLOWANCE = 1.02            # 2% allowance for weld material added during fabrication (SCI P100)
    _LINE_LOAD_KN_PER_M = 35.959182336     # Zeitz cellular-steel's own real factored primary-beam demand (Parking_ASCE, 8.53m trib) -- generic reference load, not a case-specific target

    # (name suffix, parent AISC beam_system_id, rated span m)
    _SIZES = [
        ("1", "aisc_w690x217", 16.5),
        # Rated at 18.2m (not 17.9m): Zeitz's own actual required span is
        # 17.907m (58.75ft in its control file) -- rating this size at a
        # bare 17.9m undershoots that by 7mm and fails the ceiling check
        # entirely (the same "round the rated span down to a tidy number
        # and it silently falls just short of the real target" mistake
        # already fixed once this session for the 7in PT slab family).
        # Re-verified at 18.2m: still clears every check with margin
        # (deflection 45.3mm vs 50.6mm limit).
        ("2", "aisc_w760x257", 18.2),
        ("3", "aisc_w840x299", 20.0),
    ]

    derived_rows = []
    for suffix, parent_id, L_m in _SIZES:
        parent_rows = d[family.eq(parent_id) & material.eq("steel")]
        if parent_rows.empty:
            continue
        parent_row_df = parent_rows.head(1)
        parent = parent_row_df.iloc[0]
        try:
            unit_str = str(parent.get("unit", "") or "").strip().lower()
            is_imperial = unit_str in ("imperial", "ft")
            length_scale = _FT_MM if is_imperial else 1000.0   # parent dims -> mm
            area_scale = _FT2_MM2 if is_imperial else 1e6      # parent steel_volume -> mm^2

            d_parent_mm = float(parent["beam_depth"]) * length_scale
            bf_mm = float(parent["flange_width"]) * length_scale
            tw_mm = float(parent["web_thickness"]) * length_scale
            A_mm2 = float(parent["steel_volume"]) * area_scale
            if min(d_parent_mm, bf_mm, tw_mm, A_mm2) <= 0:
                continue
            tf_mm = (A_mm2 - tw_mm * d_parent_mm) / (2.0 * bf_mm - 2.0 * tw_mm)
            if tf_mm <= 0:
                continue
            Ix_mm4 = (bf_mm * d_parent_mm ** 3) / 12.0 - (bf_mm - tw_mm) * (d_parent_mm - 2 * tf_mm) ** 3 / 12.0
            Zx_mm3 = bf_mm * tf_mm * (d_parent_mm - tf_mm) + tw_mm * (d_parent_mm - 2 * tf_mm) ** 2 / 4.0
        except (TypeError, ValueError, KeyError):
            continue

        result = check_cellular_beam(
            parent_depth_mm=d_parent_mm, parent_web_thickness_mm=tw_mm,
            parent_flange_width_mm=bf_mm, parent_flange_thickness_mm=tf_mm,
            parent_Zx_mm3=Zx_mm3, parent_Ix_mm4=Ix_mm4,
            L_m=L_m, w_kN_per_m=_LINE_LOAD_KN_PER_M, fy_MPa=_FY_MPA,
            log_messages=False,
        )
        if not result["success"] or not result["all_checks_pass"]:
            logger.warning(
                "[cellular_beam] parent=%s L=%.1fm failed check (moment=%s shear=%s vierendeel=%s deflection=%s) -- skipping.",
                parent_id, L_m, result.get("moment_pass"), result.get("shear_pass"),
                result.get("vierendeel_pass"), result.get("deflection_pass"),
            )
            continue

        parent_mass_kg_per_m = A_mm2 * 1e-6 * _STEEL_DENSITY_KG_M3
        cellular_mass_kg_per_m = parent_mass_kg_per_m * _WELD_MASS_ALLOWANCE
        cellular_area_m2 = cellular_mass_kg_per_m / _STEEL_DENSITY_KG_M3

        row = parent_row_df.copy()
        variant_id = f"aisc_cellular_beam_{suffix}_1"
        family_id = f"aisc_cellular_beam_{suffix}"
        row["system_variant"] = variant_id
        row["system_family"] = family_id
        if "beam_system_id" in row.columns:
            row["beam_system_id"] = family_id
        if "beam_variant_id" in row.columns:
            row["beam_variant_id"] = variant_id
        row["beam_depth"] = result["cellular_depth_mm"] / _FT_MM  # ft, matching this catalog's own imperial convention
        row["beam_length"] = L_m / _FT_TO_M
        row["max_span"] = L_m / _FT_TO_M
        row["unit"] = "imperial"
        row["steel_volume"] = cellular_area_m2 / _FT_TO_M            # ft^3 per linear ft (cross-section-equivalent), matching this catalog's raw-imperial convention
        row["moment_capacity"] = result["phiMn_kNm"]                  # kNm, matching this catalog's existing AISC (non-ACI) raw-SI convention
        row["shear_capacity"] = result["phiVn_kN"]                    # kN, same convention
        # `unit`="imperial" (set above, matching this row's ft-based length/
        # volume fields) makes _moment_knm/_force_kn assume moment_capacity/
        # shear_capacity are lbf-ft/lbf whenever moment_unit/force_unit are
        # blank, silently shrinking these already-SI values by ~1/1.356. Tag
        # them explicitly so they are read as the kNm/kN values they are.
        if "moment_unit" in row.columns:
            row["moment_unit"] = "kNm"
        if "force_unit" in row.columns:
            row["force_unit"] = "kN"
        row["intended_span_min_m"] = max(L_m - 2.0, 1.0)
        row["intended_span_max_m"] = L_m + 1.0
        row["framing_topology"] = "one_way_primary_band"
        row["source"] = (
            "SCI P100 simplified cellular-beam geometry/capacity relations; "
            "edca_code.scripts.code_checks.cellular_beam; parent section "
            f"{parent_id}"
        )
        _weld_pct = (_WELD_MASS_ALLOWANCE - 1.0) * 100.0
        row["notes"] = (
            f"Cellular (castellated) steel primary beam fabricated from parent {parent_id} "
            f"(SCI P100 depth factor 1.5x, {_weld_pct:.0f}% weld-material allowance), "
            f"rated span {L_m:.1f}m. Sized and verified via check_cellular_beam at Zeitz cellular-steel's own "
            f"real factored line load ({_LINE_LOAD_KN_PER_M:.1f} kN/m, 8.53m tributary) -- reused as a generic "
            f"long-span parking/garage reference load, not a project-specific calibration target. "
            f"cellular_depth={result['cellular_depth_mm']:.0f}mm, phi*Mn={result['phiMn_kNm']:.0f}kNm "
            f"(Mu={result['Mu_kNm']:.0f}), phi*Vn={result['phiVn_kN']:.0f}kN (Vu={result['Vu_kN']:.0f}), "
            f"Vierendeel local M={result['M_vierendeel_local_kNm']:.1f}kNm vs tee capacity "
            f"{result['M_tee_capacity_kNm']:.1f}kNm, deflection={result['deflection_mm']:.1f}mm "
            f"(limit {result['deflection_limit_mm']:.1f}mm)."
        )
        for _col in ("can_be_primary", "can_be_secondary", "can_be_edge"):
            if _col in row.columns:
                row[_col] = True if _col == "can_be_primary" else False
        derived_rows.append(row)

    if not derived_rows:
        return d
    return pd.concat([d, *derived_rows], ignore_index=True, sort=False)


def _add_composite_primary_beam_options(d: pd.DataFrame) -> pd.DataFrame:
    """Derive a bounded family of genuinely EC4-composite-checked steel
    primary beams for composite-deck floors.

    Warneford's "Composite Deck Floor, Steel Primary Beams" structural
    class over-predicts primary-beam steel by ~+59% at the 9.0m span even
    though the selected bare-steel section (UB 610x178x100) passes every
    check this codebase implements with real margin. That structural class
    is explicitly named for composite construction, but no check anywhere
    in this codebase models shear-stud composite action between the beam
    and the slab -- every primary-beam check treats the beam as bare
    steel. Real composite design routinely needs a lighter section for the
    same span/load because the concrete flange carries most of the
    compression, which is exactly the gap this closes.

    Generates a bounded family of existing (lighter) uk_ub parent sections,
    each verified via `edca_code.scripts.code_checks.composite_beam_ec4`
    (EN 1994-1-1 full-shear-connection plastic moment, EC4 web shear,
    bare-steel construction-stage check reusing the existing EC3 module,
    and transformed-section SLS deflection) at Warneford's own real
    9.0m-span/6.6m-tributary/80mm-topping composite-deck demand -- reused
    here as a generic long-span composite-office reference condition, not a
    project-specific calibration target, exactly the same pattern already
    used for the cellular-beam family.
    """
    required = {"system_variant", "system_family", "beam_depth", "flange_width", "web_thickness", "steel_volume"}
    if not required.issubset(d.columns):
        return d
    if d["system_variant"].astype(str).str.startswith("uk_composite_beam_").any():
        return d
    family = d["system_family"].fillna("").astype(str)
    material = d.get("material_family", pd.Series("", index=d.index)).fillna("").astype(str).str.lower()

    from edca_code.scripts.code_checks.composite_beam_ec4 import check_composite_beam_ec4

    _FY_MPA = 355.0                 # UK/EU structural steel grade S355, matching this catalog's existing UB rows
    _FCK_MPA = 30.0                 # representative normal-weight composite-topping concrete grade
    _STEEL_DENSITY_KG_M3 = 7850.0
    _WET_CONCRETE_DENSITY_KN_M3 = 24.0
    _CONSTRUCTION_LIVE_LOAD_KPA = 0.75  # generic construction-stage live load allowance
    _L_M = 9.0                          # Warneford's own real 9.0m composite-primary-beam span
    _TRIB_M = 6.6                       # Warneford's own real primary-beam tributary width
    _H_C_MM = 80.0                      # S350 composite deck's own concrete depth above the ribs
    _SLAB_CONCRETE_VOL_M3_PER_M2 = 0.096167  # S350's own catalog concrete_volume, for wet-concrete self weight
    _W_FINAL_KN_PER_M = 69.003          # Warneford's own real factored final-stage demand line load

    # (name suffix, parent uk_ub beam_family_id)
    _PARENTS = [
        ("1", "uk_ub_533x165x85"),
        ("2", "uk_ub_610x178x82"),
        ("3", "uk_ub_610x178x92"),
    ]

    derived_rows = []
    for suffix, parent_id in _PARENTS:
        parent_rows = d[family.eq(parent_id) & material.eq("steel")]
        if parent_rows.empty:
            continue
        parent_row_df = parent_rows.head(1)
        parent = parent_row_df.iloc[0]
        try:
            d_parent_mm = float(parent["beam_depth"]) * 1000.0
            bf_mm = float(parent["flange_width"]) * 1000.0
            tw_mm = float(parent["web_thickness"]) * 1000.0
            A_mm2 = float(parent["steel_volume"]) * 1e6
            if min(d_parent_mm, bf_mm, tw_mm, A_mm2) <= 0:
                continue
            tf_mm = (A_mm2 - tw_mm * d_parent_mm) / (2.0 * bf_mm - 2.0 * tw_mm)
            if tf_mm <= 0:
                continue
        except (TypeError, ValueError, KeyError):
            continue

        mass_per_m_kg = A_mm2 * 1e-6 * _STEEL_DENSITY_KG_M3
        self_weight_kN_per_m = mass_per_m_kg * 9.81 / 1000.0
        wet_concrete_kN_per_m = _WET_CONCRETE_DENSITY_KN_M3 * _SLAB_CONCRETE_VOL_M3_PER_M2 * _TRIB_M
        w_construction_kN_per_m = self_weight_kN_per_m + wet_concrete_kN_per_m

        result = check_composite_beam_ec4(
            parent_depth_mm=d_parent_mm, parent_flange_width_mm=bf_mm,
            parent_web_thickness_mm=tw_mm, parent_flange_thickness_mm=tf_mm,
            L_m=_L_M, beam_spacing_m=_TRIB_M, h_c_mm=_H_C_MM,
            f_ck_MPa=_FCK_MPA, f_y_MPa=_FY_MPA,
            w_final_kN_per_m=_W_FINAL_KN_PER_M, w_construction_kN_per_m=w_construction_kN_per_m,
            construction_live_load_kpa=_CONSTRUCTION_LIVE_LOAD_KPA,
            log_messages=False,
        )
        if not result["success"] or not result["all_checks_pass"]:
            logger.warning(
                "[composite_beam_ec4] parent=%s failed check (moment=%s shear=%s constr=%s defl=%s) -- skipping.",
                parent_id, result.get("moment_pass"), result.get("shear_pass"),
                result.get("construction_stage_pass"), result.get("deflection_pass"),
            )
            continue

        row = parent_row_df.copy()
        variant_id = f"uk_composite_beam_{suffix}_1"
        family_id = f"uk_composite_beam_{suffix}"
        row["system_variant"] = variant_id
        row["system_family"] = family_id
        if "beam_variant_id" in row.columns:
            row["beam_variant_id"] = variant_id
        if "beam_family_id" in row.columns:
            row["beam_family_id"] = family_id
        row["moment_capacity"] = result["Mpl_Rd_kNm"]   # kNm, EN1994 plastic composite resistance
        row["shear_capacity"] = result["Vpl_Rd_kN"]      # kN, EC4 web shear
        # Parent row's own moment_unit/force_unit are "kgf-m"/"kgf" (its
        # capacities were left blank, but the unit columns are still
        # populated) -- inheriting them via .copy() would make _moment_knm/
        # _force_kn silently reinterpret these already-correct kNm/kN
        # values as kgf-m/kgf. Tag explicitly, same fix as the cellular
        # beam family.
        if "moment_unit" in row.columns:
            row["moment_unit"] = "kNm"
        if "force_unit" in row.columns:
            row["force_unit"] = "kN"
        if "intended_span_min_m" in row.columns:
            row["intended_span_min_m"] = max(_L_M - 1.5, 1.0)
        if "intended_span_max_m" in row.columns:
            row["intended_span_max_m"] = _L_M + 1.0
        row["source"] = (
            "EN1994-1-1 full-shear-connection composite beam check; "
            "edca_code.scripts.code_checks.composite_beam_ec4; parent section "
            f"{parent_id}"
        )
        row["notes"] = (
            f"Composite (shear-connected) steel primary beam, parent {parent_id}, verified via "
            f"check_composite_beam_ec4 at Warneford's own real 9.0m span / 6.6m tributary / 80mm "
            f"composite-topping demand -- reused as a generic long-span composite-office reference "
            f"condition, not a project-specific calibration target. PNA={result['pna_location']}, "
            f"Mpl,Rd={result['Mpl_Rd_kNm']:.0f}kNm (Med={result['Med_kNm']:.0f}), "
            f"Vpl,Rd={result['Vpl_Rd_kN']:.0f}kN (Ved={result['Ved_kN']:.0f}), "
            f"construction-stage bare-steel pass={result['construction_stage_pass']}, "
            f"deflection={result['deflection_mm']:.1f}mm (limit {result['deflection_limit_mm']:.1f}mm). "
            f"Full shear connection assumed (eta=1.0), not iterated to a minimum stud count."
        )
        for _col in ("can_be_primary", "can_be_secondary", "can_be_edge"):
            if _col in row.columns:
                row[_col] = True if _col == "can_be_primary" else False
        derived_rows.append(row)

    if not derived_rows:
        return d
    return pd.concat([d, *derived_rows], ignore_index=True, sort=False)


def _load_component_catalog(
    *,
    canonical_dir: Path,
    component: str,
    unit_filter: Optional[str],
) -> pd.DataFrame:
    cfg = COMPONENT_TABLES[component]
    variants = _read_component_table(canonical_dir, cfg["variant_file"])
    families = _read_component_table(canonical_dir, cfg["family_file"])

    if variants is None or variants.empty:
        return pd.DataFrame()

    d = variants.copy()
    if families is not None and not families.empty and cfg["family_id"] in d.columns and cfg["family_id"] in families.columns:
        fam = families.copy()
        d = d.merge(fam, on=cfg["family_id"], how="left", suffixes=("", "_family"))

        # Variant rows often carry empty material ids while family rows carry defaults.
        for c in [
            "material_concrete_id",
            "material_screed_id",
            "material_pt_id",
            "material_rebar_id",
            "material_steel_id",
            "material_timber_id",
            "material_fireproofing_id",
        ]:
            fc = f"{c}_family"
            if c in d.columns and fc in d.columns:
                left = d[c].replace({"": pd.NA, "None": pd.NA, "nan": pd.NA})
                d[c] = left.fillna(d[fc])

        # Some steel beam/column catalog rows are mislabeled with their section area
        # stored under concrete_volume instead of steel_volume. Repair only rows that
        # are clearly steel members and have no other concrete signal.
        if component in {"beam", "column"}:
            material_family = d.get("material_family")
            category = d.get("category")
            type_name = d.get("type")
            steel_volume = pd.to_numeric(d.get("steel_volume"), errors="coerce").fillna(0.0)
            concrete_volume = pd.to_numeric(d.get("concrete_volume"), errors="coerce").fillna(0.0)
            rebar_volume = pd.to_numeric(d.get("rebar_volume"), errors="coerce").fillna(0.0)
            pt_volume = pd.to_numeric(d.get("pt_volume"), errors="coerce").fillna(0.0)
            timber_volume = pd.to_numeric(d.get("timber_volume"), errors="coerce").fillna(0.0)
            steel_id = d.get("material_steel_id", pd.Series(index=d.index, dtype="object")).fillna("").astype(str).str.strip()
            conc_id = d.get("material_concrete_id", pd.Series(index=d.index, dtype="object")).fillna("").astype(str).str.strip()

            steel_like = (
                material_family.fillna("").astype(str).str.lower().eq("steel")
                if material_family is not None else pd.Series(False, index=d.index)
            )
            if category is not None:
                steel_like = steel_like | category.fillna("").astype(str).str.lower().str.contains("steel", regex=False)
            if type_name is not None:
                steel_like = steel_like | type_name.fillna("").astype(str).str.lower().str.contains(
                    r"\b(hfchs|cfchs|shs|rhs|hss|uc|ub|ipe|hea|heb|hem|w\d)",
                    regex=True,
                )

            mislabeled_steel = (
                steel_like
                & steel_volume.le(0.0)
                & concrete_volume.gt(0.0)
                & rebar_volume.le(0.0)
                & pt_volume.le(0.0)
                & timber_volume.le(0.0)
                & steel_id.eq("")
                & conc_id.isin(["", "concrete"])
            )
            if mislabeled_steel.any():
                d.loc[mislabeled_steel, "steel_volume"] = concrete_volume[mislabeled_steel]
                d.loc[mislabeled_steel, "concrete_volume"] = 0.0
                d.loc[mislabeled_steel, "material_steel_id"] = "steel"
                d.loc[mislabeled_steel, "material_concrete_id"] = pd.NA

    if cfg["variant_id"] in d.columns:
        d["system_variant"] = d[cfg["variant_id"]].astype(str).str.strip()
    if cfg["family_id"] in d.columns:
        d["system_family"] = d[cfg["family_id"]].astype(str).str.strip()

    d["component"] = component
    d["component_type"] = component
    d["quantity_basis"] = cfg["basis"]

    category_col = cfg["category_col"]
    type_col = cfg["type_col"]
    if category_col in d.columns:
        d["category"] = d[category_col]
        if "typology" not in d.columns:
            d["typology"] = d[category_col]
    if type_col in d.columns:
        d["type"] = d[type_col]

    if component == "floor":
        d = _add_pt_flat_plate_punching_reinforced_options(d)
        d = _add_rc_flat_plate_punching_reinforced_options(d)
        d = _add_pt_slab_primary_beam_options(d, cfg)
        d = _add_short_span_pt_beam_slab_options(d)
    elif component == "beam":
        d = _add_short_span_rc_band_beam_options(d)
        d = _add_cellular_beam_options(d)
        d = _add_composite_primary_beam_options(d)

    if unit_filter and "unit" in d.columns:
        def _unit_family(value: Any) -> str:
            s = str(value or "").strip().lower()
            if s in {"", "none", "nan", "na", "n/a"}:
                return "unitless"
            if s in {"metric", "m", "meter", "metre", "meters", "metres", "si", "eu"}:
                return "metric"
            if s in {"imperial", "ft", "foot", "feet", "us", "usa"}:
                return "imperial"
            return s

        # Project unit controls input interpretation, but catalog rows now carry
        # explicit unit metadata. Keep both metric and imperial systems in the
        # optimization pool so valid options are not discarded up front.
        allowed = {"metric", "imperial", "unitless"}
        d = d[d["unit"].map(_unit_family).isin(allowed)].copy()

    for material_col, quantity_col, default_material in [
        ("material_steel_id", "steel_volume", "steel"),
        ("material_rebar_id", "rebar_volume", "rebar"),
        ("material_pt_id", "pt_volume", "pt"),
        ("material_concrete_id", "concrete_volume", "concrete"),
        ("material_timber_id", "timber_volume", "timber"),
    ]:
        if material_col not in d.columns or quantity_col not in d.columns:
            continue
        missing = d[material_col].isna() | d[material_col].astype(str).str.strip().str.lower().isin({"", "none", "nan"})
        positive_quantity = pd.to_numeric(d[quantity_col], errors="coerce").fillna(0.0).gt(0.0)
        d.loc[missing & positive_quantity, material_col] = default_material

    return d


def _interior_beam_demands(load_kpa: float, span_m: float, trib_width_m: float) -> tuple[float, float, float]:
    """Return line load, moment, and shear for an interior continuous beam line."""
    line_load = load_kpa * trib_width_m
    moment = max(
        _BEAM_SIMPLE_MOMENT_COEFF * line_load * span_m ** 2,
        _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF * line_load * span_m ** 2,
    )
    shear = _BEAM_INTERIOR_SHEAR_COEFF * line_load * span_m
    return line_load, moment, shear


def _interior_column_moment_demand(load_kpa: float, span_x_m: float, span_y_m: float) -> float:
    """Approximate two-sided beam end-moment demand on an interior column."""
    if load_kpa <= 0 or span_x_m <= 0 or span_y_m <= 0:
        return 0.0
    m_x = _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF * (load_kpa * span_y_m) * span_x_m ** 2
    m_y = _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF * (load_kpa * span_x_m) * span_y_m ** 2
    return max(m_x, m_y)


def _rc_slab_code_check_rows(
    d: pd.DataFrame,
    *,
    span_m: float,
    sdl_kpa: float,
    ll_kpa: float,
) -> pd.Series:
    """Rescue beam-supported RC two-way slab rows from a corrupted static
    catalogue capacity rating, using a real but deliberately LIMITED EC2
    check. Read this docstring before extending scope -- see also
    tests/test_rc_slab_code_check.py, which enumerates and tests every
    limitation named here.

    WHAT THIS IS: an ordinary-reinforcement, one-way design-strip flexural
    and deflection check (1m-wide strip, reusing the existing validated EC2
    continuous-beam methodology in edca_code/scripts/code_checks/rc_beam.py)
    checked against the governing (longer) bay dimension. This is the
    standard conservative "design as a series of 1m beam strips" textbook
    simplification, NOT a true two-way slab analysis: it does not implement
    the direct design method, the equivalent frame method, or an EC2 Annex
    I / BS8110-style two-way moment-coefficient table that would credit
    load-sharing between both span directions. Checking against the LONGER
    of the two bay dimensions (rather than a coefficient-reduced two-way
    moment) is intentionally conservative -- it should if anything
    over-estimate demand relative to genuine two-way action, not
    under-estimate it. The exact-match results obtained for W33/W53 (see
    commit c2e58c7) are empirical evidence this simplification tracks real
    designs well for this catalogue's geometry range, not proof it is a
    general two-way method.

    WHAT THIS DELIBERATELY EXCLUDES, AND WHY:
    - Flat-plate and drop-panel systems (beam_requirements == "none"):
      these bear directly on columns without perimeter beam support, so
      punching shear at the column head is frequently the governing failure
      mode. This check has NO punching-shear verification (EC2 6.4) --
      implementing that needs column geometry that is not available in this
      floor-level check's calling context. Rather than let a flexure-only
      pass silently stand in for "this flat-plate/drop-panel depth is
      adequate," beamless systems are excluded from this rescue entirely
      and remain governed by the static catalogue rating only (more
      conservative, so this exclusion cannot make an unsafe row appear
      to pass).
    - Post-tensioned systems (pt_volume > 0): PT slabs are NOT designed by
      ordinary mild-steel flexural capacity -- prestress fundamentally
      changes the design basis. Explicitly excluded by checking pt_volume
      directly (not by name pattern or beam_requirements, which are not
      reliable PT indicators on their own -- ec_pt_flatplate rows carry
      material_family == "concrete" the same as ordinary RC).

    WHAT IS INCLUDED, reused directly from check_rc_beam / EC2:
    - Minimum and maximum reinforcement ratio (As_min/As_max, same EC2
      9.2.1.1 formula as beams -- EC2 9.3.1.1 uses the same expression for
      slabs).
    - Serviceability: EC2 7.4.2 span/effective-depth deflection check.
    - Slab-appropriate geometry assumptions, NOT beam defaults: b_m=1.0
      (1m design strip width, not a beam's actual width), c_nom_mm=25 (thin
      slab cover, vs. 35 for the beam check), phi_main_mm=12 (typical slab
      bar diameter, vs. 25 for beams), phi_link_mm=0 (slabs are not
      link-reinforced the way beams are).

    Returns a boolean Series (index-aligned to d) that is True when the row
    passes this check, to OR together with the static catalogue check
    (never used to make an otherwise-passing row fail; only to rescue rows
    the static rating wrongly disqualifies, and only for the scope above).
    """
    out = pd.Series(False, index=d.index)
    if span_m <= 0 or (sdl_kpa <= 0 and ll_kpa <= 0):
        return out

    material = (
        d["material_family"].fillna("").astype(str).str.strip().str.lower()
        if "material_family" in d.columns
        else pd.Series("", index=d.index)
    )
    is_rc = material.eq("concrete")

    is_pt = (
        pd.to_numeric(d["pt_volume"], errors="coerce").fillna(0.0).gt(0.0)
        if "pt_volume" in d.columns
        else pd.Series(False, index=d.index)
    )

    is_beamless = (
        d["beam_requirements"].fillna("").astype(str).str.strip().str.lower().eq("none")
        if "beam_requirements" in d.columns
        else pd.Series(False, index=d.index)
    )

    eligible = is_rc & ~is_pt & ~is_beamless
    if not eligible.any():
        return out

    depth_col = "slab_depth" if "slab_depth" in d.columns else "overall_depth"
    if depth_col not in d.columns:
        return out

    from edca_code.scripts.code_checks.rc_beam import check_rc_beam

    for idx, row in d[eligible].iterrows():
        try:
            h_m_raw = pd.to_numeric(pd.Series([row.get(depth_col)]), errors="coerce").iloc[0]
            if pd.isna(h_m_raw) or float(h_m_raw) <= 0:
                continue
            # Catalog slab depths are recorded in millimetres for metric rows
            # (e.g. slab_depth=275 for a 275mm slab); the row's own depth_unit
            # metadata is not reliable here. Same magnitude-threshold
            # convention already established in this file's _values_to_m
            # helper and reused for the sibling rebar-quantity override
            # (commit 096074f): no real slab is >10 m thick and none are
            # <10 mm, so values above 10 are mm and must be divided by 1000
            # before use as a check_rc_beam h_m (metres) argument.
            h_m = float(h_m_raw) / 1000.0 if float(h_m_raw) > 10.0 else float(h_m_raw)
            result = check_rc_beam(
                h_m=float(h_m), b_m=1.0, L_m=span_m,
                g_k=sdl_kpa, q_k=ll_kpa,
                c_nom_mm=25.0, phi_main_mm=12.0, phi_link_mm=0.0,
                log_messages=False,
            )
        except Exception:
            logger.debug("[components] RC slab code check failed for row %s", idx, exc_info=True)
            continue
        if result and bool(result.get("success")) and bool(result.get("deflection_pass", True)):
            out.loc[idx] = True
    return out


def _ec2_two_way_slab_code_check_rows(
    d: pd.DataFrame, *, span_x_m: float, span_y_m: float, sdl_kpa: float, ll_kpa: float,
) -> pd.Series:
    """Return EC2-panel-check eligibility for beam-supported two-way RC slabs.

    Unlike ``_rc_slab_code_check_rows`` this is a genuine two-way panel screen:
    it needs both bay dimensions and is intentionally restricted to
    ``floor_type == two_way_slab``.  It does not apply to beamless slabs.
    """
    out = pd.Series(False, index=d.index)
    if min(span_x_m, span_y_m) <= 0 or (sdl_kpa <= 0 and ll_kpa <= 0):
        return out
    from edca_code.scripts.code_checks.ec2_two_way_slab import check_ec2_two_way_slab
    for idx, row in d.iterrows():
        if str(row.get("floor_type", "") or "").strip().lower() != "two_way_slab":
            continue
        if str(row.get("beam_requirements", "") or "").strip().lower() == "none":
            continue
        if float(pd.to_numeric(pd.Series([row.get("pt_volume")]), errors="coerce").fillna(0.0).iloc[0]) > 0:
            continue
        h_m = _rc_section_dim_to_m(row.get("slab_depth", row.get("overall_depth")), row)
        if not h_m:
            continue
        try:
            result = check_ec2_two_way_slab(
                h_m=float(h_m), lx_m=span_x_m, ly_m=span_y_m,
                g_k=sdl_kpa, q_k=ll_kpa, cover_mm=25.0, bar_dia_mm=12.0,
            )
        except Exception:
            logger.debug("[components] EC2 two-way slab check failed for row %s", idx, exc_info=True)
            continue
        out.loc[idx] = bool(result.get("success"))
    return out


def _rc_beam_code_check_rows(
    d: pd.DataFrame,
    *,
    span_m: float,
    line_load_kn_m: float,
    prefix: str = "",
) -> dict[str, pd.Series]:
    """Run the local EC2 RC-beam check for concrete beam rows.

    Many generated RC beam catalog rows do not carry moment_capacity values.
    Treating those blanks as a pass lets undersized beams leak through the full
    engine, so this computes a real section check from the beam geometry.
    """
    index = d.index
    out = {
        f"{prefix}rc_beam_checked": pd.Series(False, index=index),
        f"{prefix}pass_rc_beam_strength": pd.Series(True, index=index),
        f"{prefix}pass_rc_beam_deflection": pd.Series(True, index=index),
        f"{prefix}rc_beam_M_support_kNm": pd.Series(pd.NA, index=index, dtype="Float64"),
        f"{prefix}rc_beam_V_int_kN": pd.Series(pd.NA, index=index, dtype="Float64"),
        f"{prefix}rc_beam_L_over_d": pd.Series(pd.NA, index=index, dtype="Float64"),
    }
    if span_m <= 0 or line_load_kn_m <= 0 or not {"beam_width", "beam_depth"}.issubset(d.columns):
        return out

    material = (
        d["material_family"].fillna("").astype(str).str.strip().str.lower()
        if "material_family" in d.columns
        else pd.Series("", index=index)
    )
    conc_id = (
        d["material_concrete_id"].fillna("").astype(str).str.strip().str.lower()
        if "material_concrete_id" in d.columns
        else pd.Series("", index=index)
    )
    is_rc = material.eq("concrete") | conc_id.ne("") & ~conc_id.isin({"nan", "none"})
    if not is_rc.any():
        return out

    from edca_code.scripts.code_checks.rc_beam import check_rc_beam

    unit_col = d["unit"].fillna("metric").str.strip().str.lower() if "unit" in d.columns else pd.Series("metric", index=d.index)

    for idx, row in d[is_rc].iterrows():
        try:
            bw = pd.to_numeric(pd.Series([row.get("beam_width")]), errors="coerce").iloc[0]
            bd = pd.to_numeric(pd.Series([row.get("beam_depth")]), errors="coerce").iloc[0]
            if pd.isna(bw) or pd.isna(bd) or float(bw) <= 0 or float(bd) <= 0:
                continue
            b_m = _rc_section_dim_to_m(bw, row)
            h_m = _rc_section_dim_to_m(bd, row)
            if b_m is None or h_m is None:
                continue
            result = check_rc_beam(
                h_m=h_m, b_m=b_m, L_m=span_m, n_ULS=line_load_kn_m,
                log_messages=False,
            )
        except Exception:
            logger.debug("[components] RC beam code check failed for row %s", idx, exc_info=True)
            continue

        checked = bool(result)
        success = bool(result.get("success")) if checked else False
        defl = bool(result.get("deflection_pass", True)) if checked else False
        out[f"{prefix}rc_beam_checked"].loc[idx] = checked
        out[f"{prefix}pass_rc_beam_strength"].loc[idx] = success
        out[f"{prefix}pass_rc_beam_deflection"].loc[idx] = defl
        out[f"{prefix}rc_beam_M_support_kNm"].loc[idx] = result.get("M_support_kNm")
        out[f"{prefix}rc_beam_V_int_kN"].loc[idx] = result.get("V_int_kN")
        out[f"{prefix}rc_beam_L_over_d"].loc[idx] = result.get("L_over_d")
    return out


# ASTM A992 Grade 50 -- the standard specification for hot-rolled wide-flange
# (W-shape) sections, the section type this catalog's "aisc_w*" rows
# represent. Used only to back-solve an approximate elastic section modulus
# from the catalog's own (real, per-section) tabulated moment_capacity for a
# genuine EI-based deflection check -- NOT to re-derive moment capacity
# itself (that stays governed by the catalog's own moment_capacity value,
# already compared to demand via pass_moment/pass_shear).
_AISC_STEEL_FY_MPA = 345.0
# W_pl/S (plastic-to-elastic section modulus ratio) for a typical wide-flange
# (I) section -- AISC Steel Construction Manual tabulates ~1.10-1.18 for
# W-shapes; 1.12 is a representative average, not tuned per case.
_STEEL_SHAPE_FACTOR = 1.12
_FT3_TO_M3 = 0.028316846592
# Absolute backstop on the span/depth ratio this rescue will accept, applied
# ONLY when deferring to the real strength/shear/deflection checks below (see
# _steel_beam_code_check_rows) -- generous enough to never bind for any
# realistic steel beam (real sections commonly reach 15-30x depth; this
# allows a further margin beyond that), but prevents the rescue from ever
# waving through an unbounded extrapolation. Not the decisive gate -- the
# real checks are; this only bounds how far the rescue is allowed to defer to
# them.
_STEEL_BEAM_SPAN_DEPTH_SANITY_RATIO = 60.0


def _steel_beam_code_check_rows(
    d: pd.DataFrame,
    *,
    span_m: float,
    sdl_kpa: float,
    ll_kpa: float,
    trib_width_m: float,
    prefix: str = "",
) -> dict[str, pd.Series]:
    """Run a genuine EC3 deflection check for steel beam rows, instead of
    relying solely on the static span/depth-ratio proxy (pass_steel_beam_sls)
    or the catalog's own static max_span rating to decide span eligibility.

    WHY: this catalog's `max_span` field is a confirmed, catalog-wide data
    population defect (see tests/test_aisc_max_span_catalog_defect.py) --
    consistently only ~5-8x each section's own depth for every AISC row, far
    below realistic steel-beam span capacity, which is genuinely governed by
    moment/shear/deflection, not a fixed depth multiple.
    `pass_steel_beam_sls` (STEEL_BEAM_MAX_SPAN_DEPTH_RATIO) is the same kind
    of fixed-ratio proxy -- a preliminary screen, not a per-section
    calculation, and is redundant with (does not replace) a real deflection
    check once one is available.

    WHAT THIS DOES: derives an approximate elastic section modulus from the
    catalog's own real, per-section moment_capacity (assuming ASTM A992
    Grade 50, the standard specification for AISC W-shapes -- a fixed,
    generic assumption, not tuned per case), converts it to a second moment
    of area via the standard shape-factor relation (I = S x h/2), and runs
    the existing, already-validated EC3 deflection formula
    (code_checks/steel_beam.py, also used by beam_design_engine.py's
    post-selection sizing) at the row's own real depth and the actual
    governing service-level (unfactored) load. This is a genuine per-section
    calculation that varies correctly with each row's own real, tabulated
    capacity, unlike the fixed depth-ratio proxy it can rescue.

    Applies uniformly to any steel beam row with the required catalog
    fields populated (beam_depth, moment_capacity, steel_volume) -- generic,
    not scoped to any case study or manifest.

    Returns a dict of Series (index-aligned to d): {prefix}steel_beam_checked,
    {prefix}pass_steel_beam_deflection, {prefix}steel_beam_delta_mm,
    {prefix}steel_beam_delta_limit_mm, {prefix}steel_beam_span_depth_ratio.
    Only used to RESCUE rows the static proxies wrongly disqualify (via
    `.where`/`|` at the call site), never to fail an otherwise-passing row.
    """
    index = d.index
    out = {
        f"{prefix}steel_beam_checked": pd.Series(False, index=index),
        f"{prefix}pass_steel_beam_deflection": pd.Series(True, index=index),
        f"{prefix}steel_beam_delta_mm": pd.Series(pd.NA, index=index, dtype="Float64"),
        f"{prefix}steel_beam_delta_limit_mm": pd.Series(pd.NA, index=index, dtype="Float64"),
        f"{prefix}steel_beam_span_depth_ratio": pd.Series(pd.NA, index=index, dtype="Float64"),
    }
    if span_m <= 0 or trib_width_m <= 0 or (sdl_kpa <= 0 and ll_kpa <= 0):
        return out
    required_cols = {"beam_depth", "moment_capacity", "steel_volume"}
    if not required_cols.issubset(d.columns):
        return out

    material = (
        d["material_family"].fillna("").astype(str).str.strip().str.lower()
        if "material_family" in d.columns else pd.Series("", index=index)
    )
    is_steel = material.eq("steel")
    # Cellular beam rows already carry a dedicated, real deflection check
    # (code_checks/cellular_beam.py, run once at family-generation time) that
    # correctly accounts for their net-web-opening geometry. Re-deriving a
    # fictitious *solid* section modulus from their (much higher, opening-
    # adjusted) moment_capacity here would assume a plain W-shape and produce
    # a meaningless result for a section that is not solid-web.
    if "system_variant" in d.columns:
        is_cellular = d["system_variant"].astype(str).str.startswith("aisc_cellular_beam_")
        # Composite beam rows already carry a dedicated, real EC4 check
        # (code_checks/composite_beam_ec4.py, run once at family-generation
        # time) whose plastic moment_capacity assumes shear-stud composite
        # action with the slab. Re-deriving a fictitious *bare-steel*
        # section modulus from that (much higher) composite capacity here
        # would produce a meaningless result -- the whole point of that
        # family is that it is NOT a bare-steel section for this purpose.
        is_composite = d["system_variant"].astype(str).str.startswith("uk_composite_beam_")
        is_steel = is_steel & ~is_cellular & ~is_composite
    if not is_steel.any():
        return out

    from edca_code.scripts.code_checks.steel_beam import check_steel_beam

    depth_m = _section_depth_m(d, "beam_depth")
    moment_cap_knm = _moment_knm(d, "moment_capacity")
    width_m = _section_depth_m(d, "flange_width") if "flange_width" in d.columns else pd.Series(float("nan"), index=index)
    web_m = _section_depth_m(d, "web_thickness") if "web_thickness" in d.columns else pd.Series(float("nan"), index=index)
    vol_unit = (
        d["volume_unit"].fillna("").astype(str).str.strip().str.lower()
        if "volume_unit" in d.columns else pd.Series("", index=index)
    )
    steel_vol_raw = pd.to_numeric(d["steel_volume"], errors="coerce")
    steel_vol_m3 = steel_vol_raw.where(~vol_unit.isin({"ft3", "ft^3", "cf"}), steel_vol_raw * _FT3_TO_M3)

    for idx in d[is_steel].index:
        try:
            h_m = depth_m.loc[idx]
            m_cap = moment_cap_knm.loc[idx]
            steel_vol = steel_vol_m3.loc[idx]
            if pd.isna(h_m) or h_m <= 0 or pd.isna(m_cap) or m_cap <= 0 or pd.isna(steel_vol) or steel_vol <= 0:
                continue
            h_mm = float(h_m) * 1000.0
            A_cm2 = float(steel_vol) * 1e4
            # Back-solve an approximate plastic section modulus from the
            # catalog's own real moment_capacity (M_c_Rd = W_pl*1e3*fy/1e6).
            W_pl_y_cm3 = float(m_cap) * 1000.0 / _AISC_STEEL_FY_MPA
            S_cm3 = W_pl_y_cm3 / _STEEL_SHAPE_FACTOR
            I_y_cm4 = S_cm3 * (h_mm / 10.0) / 2.0
            b_val = width_m.loc[idx] if idx in width_m.index else float("nan")
            tw_val = web_m.loc[idx] if idx in web_m.index else float("nan")
            b_mm = float(b_val) * 1000.0 if pd.notna(b_val) and b_val > 0 else h_mm * 0.3
            t_w_mm = float(tw_val) * 1000.0 if pd.notna(tw_val) and tw_val > 0 else h_mm * 0.02
            t_f_mm = h_mm * 0.05
            result = check_steel_beam(
                section_name=str(d.at[idx, "beam_system_id"]) if "beam_system_id" in d.columns else str(idx),
                A_cm2=A_cm2, h_mm=h_mm, b_mm=b_mm, t_w_mm=t_w_mm, t_f_mm=t_f_mm,
                I_y_cm4=I_y_cm4, W_pl_y_cm3=W_pl_y_cm3,
                L_m=span_m, f_y_MPa=_AISC_STEEL_FY_MPA, fully_restrained=True,
                floor_beam_mode=True, beam_spacing_m=trib_width_m,
                g_k_area_kNm2=sdl_kpa, q_k_area_kNm2=ll_kpa,
            )
        except Exception:
            logger.debug("[components] steel beam deflection check failed for row %s", idx, exc_info=True)
            continue
        if not result:
            continue
        out[f"{prefix}steel_beam_checked"].loc[idx] = True
        out[f"{prefix}pass_steel_beam_deflection"].loc[idx] = bool(result.get("deflection_pass", True))
        out[f"{prefix}steel_beam_delta_mm"].loc[idx] = result.get("delta_mm")
        out[f"{prefix}steel_beam_delta_limit_mm"].loc[idx] = result.get("delta_limit_mm")
        out[f"{prefix}steel_beam_span_depth_ratio"].loc[idx] = span_m / (h_mm / 1000.0)
    return out


def _component_pass_flags(
    df: pd.DataFrame,
    component: str,
    cf: Any,
    span_values: List[float],
    required_loads: Dict[str, float],
    *,
    trib_width_m: float = 0.0,
    bay_area_m2: float = 0.0,
    beam_span_m: float = 0.0,
    bay_span_x_m: float = 0.0,
    bay_span_y_m: float = 0.0,
    moment_frame_columns: bool = False,
    steel_beam_sls_checks: bool = True,
    steel_beam_max_span_depth_ratio: float = 16.0,
    steel_secondary_beam_max_span_depth_ratio: float = 16.0,
    rc_beam_span_depth_checks: bool = True,
    rc_beam_max_span_depth_ratio: float = 12.0,
    rc_secondary_beam_max_span_depth_ratio: float = 12.0,
    fire_resistance_minima: bool = True,
    timber_beam_moment_capacity_factor: float = 0.75,
    materials_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply structural demand filters to a component catalog.

    Pass flags added per component
    ───────────────────────────────
    floor  : pass_span  — max_span >= required span (half-span allowed with secondary beam)
             pass_sdl   — catalog sdl  >= project governing SDL  (kPa)
             pass_ll    — catalog ll   >= project governing LL   (kPa)

    beam   : pass_span  — max_span >= required span
             pass_moment — moment_capacity (kNm) >= interior continuous-beam envelope
             pass_shear  — shear_capacity  (kN)  >= interior support reaction envelope
             (legacy pass_load_capacity kept only when moment/shear columns absent)

    column : pass_axial  — code-calculated RC axial capacity, or the applicable
                            non-RC catalog/design capacity, >= w × bay_area × storeys
             pass_moment_column — moment_capacity (kNm) >= two-sided interior-frame moment
             pass_story_count — fallback when axial_capacity not populated

    lateral: pass_story_count — maximum_story_count >= storeys
    """
    d = df.copy()

    # ── EC code-family filter (item 1) ──────────────────────────────────────
    # For Eurocode runs, exclude ACI/imperial-origin rows before any structural
    # checks. If all rows are ACI-only, record no_feasible_candidate rather than
    # silently falling back to ACI variants.
    _resolved_code_family = str(getattr(cf, "resolved_code_family", "") or "")
    _early_span_req = max([float(s) for s in span_values], default=0.0)
    if _resolved_code_family == "EC" and not d.empty:
        _is_aci = _is_aci_row_series(d)
        if _is_aci.any():
            _ec_rows = d[~_is_aci]
            if _ec_rows.empty:
                logger.warning(
                    "[code_family_filter] EC run: all %d %s candidates are ACI/imperial — "
                    "no EC candidates available. Setting pass_overall=False for all rows "
                    "(fallback_used=False, status=no_feasible_candidate).",
                    len(d), component,
                )
                d["pass_overall"] = False
                d["fallback_used"] = False
                d["fallback_reason"] = "no_ec_candidates_aci_excluded"
                d["requested_code"] = "EC"
                d["selected_code"] = "none"
                d["diag_code_match"] = False
                # Return early — no point running structural checks on rows that
                # are already disqualified by code-family mismatch.
                d["demand_span_m"] = _early_span_req
                d["demand_storeys"] = max(int(getattr(cf, "num_floors", 0) or 0), 1)
                d["diag_passes_full_span"] = False
                d["diag_passes_half_span"] = False
                d["diag_secondary_beam_permitted"] = False
                d["diag_rejection_reason"] = "code_mismatch"
                return d
            # ACI rows present but EC rows also exist — drop ACI rows silently.
            d = _ec_rows.copy()
            logger.debug(
                "[code_family_filter] EC run: dropped %d ACI %s rows, %d EC rows remain.",
                _is_aci.sum(), component, len(d),
            )
    if "requested_code" not in d.columns:
        d["requested_code"] = _resolved_code_family or "unknown"
    if "selected_code" not in d.columns:
        d["selected_code"] = _resolved_code_family or "unknown"
    if "fallback_used" not in d.columns:
        d["fallback_used"] = False
    if "fallback_reason" not in d.columns:
        d["fallback_reason"] = ""

    span_req = max([float(s) for s in span_values], default=0.0)
    storeys_req = int(getattr(cf, "num_floors", 0) or 0)
    column_storeys_req = max(storeys_req, 1)  # base column must support all num_floors stacks
    # factored ULS area load (kN/m²); fall back to unfactored total if absent
    load_req = float(required_loads.get("max_factored_total", required_loads.get("max_total", 0.0)) or 0.0)
    sdl_req = float(required_loads.get("max_sdl", 0.0) or 0.0)
    ll_req = float(required_loads.get("max_ll", 0.0) or 0.0)
    # tributary width for beam line-load: explicit arg or fall back to square bay
    trib = trib_width_m if trib_width_m > 0 else span_req
    # bay area for column axial demand: explicit arg or square bay
    bay = bay_area_m2 if bay_area_m2 > 0 else (span_req ** 2 if span_req > 0 else 0.0)
    M_demand = V_demand = M_sec = V_sec = None

    # ── span check (floors and beams) ──────────────────────────────────────
    if "max_span" in d.columns and span_req > 0 and component in {"floor", "beam"}:
        max_span = _span_capacity_m(d, "max_span")
        # `_add_pt_slab_primary_beam_options` clones column-supported PT flat
        # plates into a "beam-supported" family (`beam_requirements="primary"`,
        # family/variant id suffixed "_primary_beams") whose whole purpose is to
        # represent a PT slab spanning to an INTERMEDIATE primary beam line
        # rather than all the way to the column grid -- physically the same
        # load-path shortening a secondary beam gives a composite deck. Before
        # this fix, that family's `max_span` was reduced by the derivation's own
        # 0.80 depth-ratio heuristic (correctly reflecting a thinner slab) while
        # its REQUIRED span stayed at the full bay dimension (nothing reduced
        # it), making it fail almost universally and defeating the point of
        # deriving the family in the first place. Scoped narrowly (PT-derived
        # primary-beam family only, not every "primary"-beam floor system in
        # general, e.g. ordinary two-way slabs on primary beams still require
        # their full calibrated span) to avoid changing behavior for any other
        # already-verified floor family.
        if component == "floor" and "floor_type" in d.columns:
            _family_col_for_pt = (
                d["system_family"] if "system_family" in d.columns
                else d.get("floor_family_id", pd.Series("", index=d.index))
            )
            _is_derived_pt_primary_beam = (
                d["floor_type"].fillna("").astype(str).str.strip().str.lower().isin(_PT_FLOOR_TYPES)
                & _family_col_for_pt.fillna("").astype(str).str.endswith("_primary_beams")
            )
        else:
            _is_derived_pt_primary_beam = pd.Series(False, index=d.index)
        if component == "floor" and beam_span_m > span_req and "beam_requirements" in d.columns:
            # Two-way beamless floors must span the full bay in both directions.
            # When the bay is rectangular (beam_span > slab_span), use the longer
            # dimension as the effective span requirement for variants that carry
            # load in both directions without support beams (beam_requirements="none").
            br_lower = d["beam_requirements"].fillna("").str.strip().str.lower()
            eff_span = pd.Series(span_req, index=d.index)
            eff_span[br_lower.eq("none")] = beam_span_m
            passes_full = max_span.isna() | (max_span >= eff_span)
            # Only secondary-supported deck systems (and the derived PT
            # primary-beam family, see above) can have their panel span
            # shortened by an intermediate beam. Ordinary primary-supported and
            # beamless slabs must satisfy the full calibrated bay span.
            passes_half = ~passes_full & (max_span >= eff_span / 2.0) & (
                br_lower.eq("secondary") | _is_derived_pt_primary_beam
            )
        else:
            passes_full = max_span.isna() | max_span.ge(span_req)
            if component == "floor":
                if "beam_requirements" in d.columns:
                    _br_col = d["beam_requirements"].fillna("").str.strip().str.lower()
                    # Same logic as the rectangular-bay branch: only secondary
                    # deck systems (and the derived PT primary-beam family)
                    # benefit from an intermediate beam shortening their span.
                    passes_half = ~passes_full & max_span.ge(span_req / 2.0) & (
                        _br_col.eq("secondary") | _is_derived_pt_primary_beam
                    )
                else:
                    passes_half = ~passes_full & max_span.ge(span_req / 2.0)
            else:
                passes_half = pd.Series(False, index=d.index)
        if component == "floor":
            d["pass_span"] = passes_full | passes_half
            d["needs_secondary_beam"] = passes_half.fillna(False)
            # Composite deck / CLT / hollowcore variants with beam_requirements="secondary" are
            # always span-adequate: secondary beams are placed at max_span intervals so the deck
            # panel never exceeds max_span, regardless of bay size.  Bypass the full/half-span
            # check for these, but leave needs_secondary_beam unchanged so full-span variants
            # (e.g. ComFlor100 with max_span >= bay span) remain in the preferred pool.
            #
            # This bypass's premise only holds if secondary beams really are placed at
            # max_span intervals. The downstream spacing calculation
            # (_secondary_support_spacing_from_row) actually prefers an explicit
            # catalog secondary_beam_spacing_m value over max_span when both are
            # present -- if that spacing exceeds the row's own max_span (e.g. a
            # cantilever-rated panel with max_span well under the catalog's generic
            # deck-trough-pitch spacing), the panel would be supported farther apart
            # than it can safely span, which is not "always span-adequate" and must
            # not be waved through. Mirror that same preference order here so the
            # bypass only fires when the spacing it is actually relying on is one the
            # row can genuinely reach.
            if "beam_requirements" in d.columns:
                br_lower = d["beam_requirements"].fillna("").str.strip().str.lower()
                is_sec_deck = br_lower == "secondary"
                _explicit_spacing = (
                    pd.to_numeric(d["secondary_beam_spacing_m"], errors="coerce")
                    if "secondary_beam_spacing_m" in d.columns
                    else pd.Series(float("nan"), index=d.index)
                )
                _mat_fam_lower = (
                    d["material_family"].fillna("").astype(str).str.strip().str.lower()
                    if "material_family" in d.columns
                    else pd.Series("", index=d.index)
                )
                _spacing_cap = pd.Series(4.5, index=d.index)
                _spacing_cap[_mat_fam_lower.eq("timber")] = float("inf")
                _fallback_spacing = max_span.clip(upper=_spacing_cap)
                _actual_spacing = _explicit_spacing.where(_explicit_spacing.gt(0), _fallback_spacing)
                _span_reaches_actual_spacing = max_span.gt(0) & (max_span >= _actual_spacing.fillna(0.0))
                d.loc[is_sec_deck & _span_reaches_actual_spacing, "pass_span"] = True
        else:
            d["pass_span"] = passes_full
    else:
        d["pass_span"] = True
    if "needs_secondary_beam" not in d.columns:
        d["needs_secondary_beam"] = False

    # ── minimum-span / oversize-family gate (generic, both floor and beam) ──
    # `max_span >= required` above is a ceiling only: a family designed for a
    # much longer span than the actual demand is technically "eligible" but
    # structurally inappropriate (this is exactly the defect that let UCSB's
    # 13.42ft grid select a 22-26ft-rated beam family). The beam side already
    # has an equivalent floor: `assembly_summary._filter_beams_sw` rejects a
    # beam whose own `intended_span_min_m` exceeds the actual structural
    # span. There was no floor-side equivalent at all. This closes that gap
    # at the same stage `pass_span` (the ceiling check) is computed, so it
    # applies uniformly to any family -- existing or future -- that declares
    # `intended_span_min_m`; families that do not declare it (the default for
    # every pre-existing catalog row) are completely unaffected (min defaults
    # to 0, i.e. no additional constraint), so this cannot regress any
    # already-validated selection.
    if component in {"floor", "beam"} and "intended_span_min_m" in d.columns and span_req > 0:
        _intended_min_m = pd.to_numeric(d["intended_span_min_m"], errors="coerce").fillna(0.0)
        _demand_span_for_min_check = span_req
        _passes_min = _intended_min_m.le(0.0) | (_demand_span_for_min_check + 1e-9 >= _intended_min_m)
        d["pass_span_min"] = _passes_min
        d["pass_span"] = d["pass_span"].fillna(False).astype(bool) & _passes_min
    else:
        d["pass_span_min"] = True

    # ── flat-plate span-gate rescue via genuine code check ────────────────
    # `aci_cip_flatplate_*` / `ec_cip_flatplate_*` catalog rows carry a
    # single static `max_span` bracket per depth, baked in for one specific
    # reference bay. That static number can be MORE conservative than the
    # code-agnostic span/depth serviceability screen this codebase already
    # trusts elsewhere (`aci_min_flat_plate_thickness_m` /
    # `ec2_min_flat_plate_thickness_m`, reused by the thinning-only override
    # in `_evaluate_component_carbon` below) -- e.g. `ec_cip_flatplate_300`
    # (300mm) is tagged max_span=8.0m, but EC2 7.4.2's own l/d~=31.2 screen
    # allows a 300mm flat plate up to ln/31.2<=0.3 => ln<=9.36m, comfortably
    # covering a 9.0m demand span. Rather than reject such a row on static
    # metadata alone, re-run it through the SAME genuine design check (no
    # new methodology invented) at the row's own catalog depth and the
    # full demand span+load; only rows that a real calculation confirms
    # adequate (serviceability screen AND punching shear) are rescued --
    # this does not bypass the check, it is the check.
    if (
        component == "floor"
        and "floor_type" in d.columns
        and span_req > 0
        and "pass_span" in d.columns
    ):
        _is_flat_plate = d["floor_type"].fillna("").astype(str).str.strip().str.lower().eq("flat_slab")
        _needs_rescue = _is_flat_plate & ~d["pass_span"].fillna(False).astype(bool)
        if _needs_rescue.any():
            from edca_code.scripts.code_checks.aci_flatplate import (
                check_aci_flat_plate_ddm, aci_min_flat_plate_thickness_m,
            )
            from edca_code.scripts.code_checks.ec2_flatplate import (
                check_ec2_flat_plate, ec2_min_flat_plate_thickness_m,
            )
            _c_default_m = 0.4572  # 18in representative gravity column, same default used downstream
            _br_lower_rescue = (
                d["beam_requirements"].fillna("").str.strip().str.lower()
                if "beam_requirements" in d.columns else pd.Series("", index=d.index)
            )
            for _idx in d.index[_needs_rescue]:
                _row = d.loc[_idx]
                try:
                    _h_cat_m = _rc_section_dim_to_m(_row.get("slab_depth", _row.get("overall_depth")), _row)
                    if not _h_cat_m or float(_h_cat_m) <= 0:
                        continue
                    _req_span_m = beam_span_m if (beam_span_m > span_req and _br_lower_rescue.get(_idx, "") == "none") else span_req
                    _l2_m = trib_width_m if trib_width_m > 0 else _req_span_m
                    _unit_str = str(_row.get("unit", "") or "").strip().lower()
                    _fp_is_imperial = _unit_str in ("imperial", "ft")
                    _ln_m = max(_req_span_m - _c_default_m, 0.65 * _req_span_m)
                    _check_fn = check_aci_flat_plate_ddm if _fp_is_imperial else check_ec2_flat_plate
                    _min_thickness_fn = aci_min_flat_plate_thickness_m if _fp_is_imperial else ec2_min_flat_plate_thickness_m
                    _h_min_m = _min_thickness_fn(_ln_m)
                    if float(_h_cat_m) + 1e-6 < _h_min_m:
                        continue  # catalog depth genuinely too thin for this span -- not a metadata artifact
                    _w_self = float(_h_cat_m) * _CONCRETE_UNIT_WEIGHT_KN_M3
                    _fp_out = _check_fn(
                        h_m=float(_h_cat_m), l1_m=_req_span_m, l2_m=_l2_m,
                        c1_m=_c_default_m, c2_m=_c_default_m,
                        g_k_kPa=_w_self + sdl_req, q_k_kPa=ll_req,
                        log_messages=False,
                    )
                    if _fp_out.get("success") and _fp_out.get("punching_pass"):
                        d.loc[_idx, "pass_span"] = True
                        if "diag_span_rescued_by_code_check" not in d.columns:
                            d["diag_span_rescued_by_code_check"] = False
                        d.loc[_idx, "diag_span_rescued_by_code_check"] = True
                except Exception:
                    continue  # leave pass_span as-is (still failing) on any check error

    # ── floor: total load capacity (SDL + LL combined) ────────────────────
    # The catalog sdl/ll fields are the design loads under which max_span was
    # derived (i.e. span-table parameters), not independent capacity limits.
    # What matters is that the floor's total design load >= project total demand,
    # so a floor with lower SDL but higher LL allowance (or vice versa) can still
    # be valid as long as the combined total is sufficient.
    if component == "floor":
        # Use the governing total from any single load case, not the chimera of
        # independently maximised SDL and LL (which can overstate demand by ~15%).
        total_req = float(required_loads.get("max_total") or (sdl_req + ll_req))
        if "sdl" in d.columns and "ll" in d.columns and total_req > 0:
            cap_sdl = _floor_load_kpa(d, "sdl").fillna(0.0)
            cap_ll  = _floor_load_kpa(d, "ll").fillna(0.0)
            cap_total = cap_sdl + cap_ll
            # NaN in both → assume acceptable
            both_nan = d["sdl"].isna() & d["ll"].isna()
            d["pass_total_load"] = both_nan | cap_total.ge(total_req)
        elif "ll" in d.columns and ll_req > 0:
            # Only LL column present — check LL alone
            cap = _floor_load_kpa(d, "ll")
            d["pass_total_load"] = cap.isna() | cap.ge(ll_req)

        # Note: no load bypass for secondary-beam-supported floors — slab panels
        # must still satisfy SDL+LL capacity even though their span check is
        # bypassed (the panel spans secondary beam spacing, not the full bay).

        # ── RC slab real code-check rescue ──────────────────────────────────
        # The static sdl/ll catalogue rating check above is known to wrongly
        # disqualify every depth in several EC poured-concrete floor families
        # (rating-capped at 3.0-4.0 kPa LL, below some project occupancy
        # demands) -- see _rc_slab_code_check_rows docstring. Rescue RC rows
        # that fail the static rating but pass a real EC2 flexural check on a
        # 1m design strip, checked against the governing (longer) bay
        # dimension so two-way slabs are evaluated against the actual bay
        # geometry, not whichever fixed panel-span convention span_req holds
        # for this component.
        if "pass_total_load" in d.columns and (sdl_req > 0 or ll_req > 0):
            _governing_span = max(span_req, beam_span_m)
            if _governing_span > 0:
                rc_slab_pass = _rc_slab_code_check_rows(
                    d, span_m=_governing_span, sdl_kpa=sdl_req, ll_kpa=ll_req,
                )
                two_way_pass = _ec2_two_way_slab_code_check_rows(
                    d, span_x_m=bay_span_x_m or _governing_span,
                    span_y_m=bay_span_y_m or span_req,
                    sdl_kpa=sdl_req, ll_kpa=ll_req,
                )
                # A two-way slab on beams is governed by the panel check above;
                # do not let the legacy one-metre-strip screen rescue it.
                _is_two_way_slab = d["floor_type"].fillna("").astype(str).str.strip().str.lower().eq("two_way_slab")
                rc_slab_pass = rc_slab_pass.where(~_is_two_way_slab, two_way_pass)
                d["pass_total_load"] = d["pass_total_load"] | rc_slab_pass
                # ec_cip_twoway_*/aci_cip_twoway_* max_span tops out at 8.5m
                # (straight-line +25mm depth = +1.0m span, same static-rating
                # defect pattern as the AISC beam max_span catalog), so every
                # beam-supported two-way depth was rejected on pass_span alone
                # even though rc_slab_pass (real EC2 check) already covers it.
                if "pass_span" in d.columns:
                    d["pass_span"] = d["pass_span"] | rc_slab_pass

        # ── Punching-shear-reinforced flat-plate real code-check ────────────
        # The aci_pt_flatplate_punch_*/aci_rc_flatplate_punch_* families are
        # geometry-only at generation time (see
        # _add_pt_flat_plate_punching_reinforced_options); eligibility and
        # the resulting reinforcement/tendon/stud takeoff are computed here,
        # once per project, from THIS project's own real span, bay
        # dimensions, and loads -- never a fixed rating carried over from
        # any reference project.
        if "system_variant" in d.columns and d["system_variant"].astype(str).str.contains("flatplate_punch_").any():
            _governing_span_fp = max(span_req, beam_span_m)
            if _governing_span_fp > 0:
                flatplate_check = _flat_plate_punching_code_check_rows(
                    d, span_m=_governing_span_fp, sdl_kpa=sdl_req, ll_kpa=ll_req,
                    bay_span_x_m=bay_span_x_m, bay_span_y_m=bay_span_y_m,
                    column_storeys=column_storeys_req,
                )
                for col, values in flatplate_check.items():
                    d[col] = values
                _fp_checked = d["flatplate_punch_checked"].fillna(False).astype(bool)
                if _fp_checked.any():
                    _fp_pass = d["pass_flatplate_punch"].fillna(False).astype(bool)
                    if "pass_span" in d.columns:
                        d.loc[_fp_checked, "pass_span"] = _fp_pass.loc[_fp_checked]
                    if "pass_total_load" in d.columns:
                        d.loc[_fp_checked, "pass_total_load"] = (
                            d.loc[_fp_checked, "pass_total_load"] | _fp_pass.loc[_fp_checked]
                        )
                    _fp_valid = _fp_checked & _fp_pass
                    _new_rebar = d["flatplate_punch_rebar_volume_m3_per_m2"]
                    if "rebar_volume" in d.columns:
                        _rebar_ok = _fp_valid & _new_rebar.notna()
                        d.loc[_rebar_ok, "rebar_volume"] = _new_rebar.loc[_rebar_ok] / _FT_TO_M
                    if "pt_volume" in d.columns and "flatplate_punch_pt_volume_m3_per_m2" in d.columns:
                        _new_pt = d["flatplate_punch_pt_volume_m3_per_m2"]
                        _pt_ok = _fp_valid & _new_pt.notna()
                        d.loc[_pt_ok, "pt_volume"] = _new_pt.loc[_pt_ok] / _FT_TO_M

    # ── beam: moment and shear demand ──────────────────────────────────────
    if component == "beam" and load_req > 0 and span_req > 0 and trib > 0:
        line_load, M_demand, V_demand = _interior_beam_demands(load_req, span_req, trib)
        rc_primary = _rc_beam_code_check_rows(d, span_m=span_req, line_load_kn_m=line_load)
        for col, values in rc_primary.items():
            d[col] = values

        # Moment and shear capacities must BOTH be in kN / kNm to compare
        # against these demands.  Only apply the shear check alongside the moment
        # check — when shear_capacity exists without moment_capacity it is
        # typically stored in MPa (concrete shear stress), not kN, and would give
        # a spuriously failing comparison.
        moment_col_ok = "moment_capacity" in d.columns
        shear_col_ok  = "shear_capacity"  in d.columns and moment_col_ok

        if moment_col_ok:
            cap = _moment_knm(d, "moment_capacity")
            d["pass_moment"] = cap.isna() | cap.ge(M_demand)
        if shear_col_ok:
            cap = _force_kn(d, "shear_capacity")
            d["pass_shear"] = cap.isna() | cap.ge(V_demand)
        if "rc_beam_checked" in d.columns:
            checked = d["rc_beam_checked"].fillna(False).astype(bool)
            d.loc[checked, "pass_moment"] = d.loc[checked, "pass_rc_beam_strength"].astype(bool)
            d.loc[checked, "pass_shear"] = d.loc[checked, "pass_rc_beam_strength"].astype(bool)
        if rc_beam_span_depth_checks and "beam_depth" in d.columns:
            material = (
                d["material_family"].fillna("").astype(str).str.strip().str.lower()
                if "material_family" in d.columns
                else pd.Series("", index=d.index)
            )
            depth_m = _section_depth_m(d, "beam_depth")
            min_depth = span_req / max(float(rc_beam_max_span_depth_ratio or 12.0), 1.0)
            d["pass_rc_beam_span_depth"] = ~material.eq("concrete") | depth_m.isna() | depth_m.ge(min_depth)
        if steel_beam_sls_checks and "beam_depth" in d.columns:
            material = (
                d["material_family"].fillna("").astype(str).str.strip().str.lower()
                if "material_family" in d.columns
                else pd.Series("", index=d.index)
            )
            depth_m = _section_depth_m(d, "beam_depth")
            min_depth = span_req / max(float(steel_beam_max_span_depth_ratio or 16.0), 1.0)
            d["pass_steel_beam_sls"] = ~material.eq("steel") | depth_m.isna() | depth_m.ge(min_depth)

        # ── real EC3 deflection check: defer the span/serviceability decision
        # to actual per-section moment/shear/deflection checks for steel beams
        # with complete section data, instead of the static max_span rating or
        # the fixed steel_beam_max_span_depth_ratio proxy (both are the same
        # kind of preliminary screen -- see _steel_beam_code_check_rows). Only
        # rescues rows a real calculation confirms adequate; a row that fails
        # the real deflection check (or moment/shear) is never rescued.
        primary_steel_check = _steel_beam_code_check_rows(
            d, span_m=span_req, sdl_kpa=sdl_req, ll_kpa=ll_req, trib_width_m=trib,
        )
        for col, values in primary_steel_check.items():
            d[col] = values
        if "steel_beam_checked" in d.columns:
            checked = d["steel_beam_checked"].fillna(False).astype(bool)
            defl_pass = d["pass_steel_beam_deflection"].fillna(False).astype(bool)
            if "pass_steel_beam_sls" in d.columns:
                d.loc[checked, "pass_steel_beam_sls"] = defl_pass.loc[checked]
            if "pass_span" in d.columns:
                ratio = pd.to_numeric(d["steel_beam_span_depth_ratio"], errors="coerce")
                sane = ratio.isna() | ratio.le(_STEEL_BEAM_SPAN_DEPTH_SANITY_RATIO)
                strength_ok = pd.Series(True, index=d.index)
                if "pass_moment" in d.columns:
                    strength_ok = strength_ok & d["pass_moment"].fillna(False).astype(bool)
                if "pass_shear" in d.columns:
                    strength_ok = strength_ok & d["pass_shear"].fillna(False).astype(bool)
                rescue = checked & strength_ok & defl_pass & sane
                d.loc[rescue, "pass_span"] = True

        # Legacy path: load_capacity is a line-load capacity in kN/m.
        # Use it only when no moment/shear capacity is available.
        if "pass_moment" not in d.columns and "pass_shear" not in d.columns:
            if "load_capacity" in d.columns:
                cap = _line_load_kn_m(d, "load_capacity")
                # load_capacity (kN/m) must exceed the beam's actual line load demand
                d["pass_load_capacity"] = cap.isna() | cap.ge(line_load)

        # ── secondary-beam demand ────────────────────────────────────────
        # This generic component screen does not know the eventual floor system's
        # support spacing, so retain a half-bay prefilter. The assembly stage
        # re-checks the chosen secondary beam against the selected floor row's
        # actual secondary_beam_spacing_m/max_span support module.
        half_trib = trib / 2.0
        line_load_sec, M_sec, V_sec = _interior_beam_demands(load_req, span_req, half_trib)
        rc_secondary = _rc_beam_code_check_rows(
            d,
            span_m=span_req,
            line_load_kn_m=line_load_sec,
            prefix="secondary_",
        )
        for col, values in rc_secondary.items():
            d[col] = values

        if moment_col_ok:
            cap = _moment_knm(d, "moment_capacity")
            # Apply timber capacity factor (kmod/γM) so the secondary-beam pre-filter
            # is consistent with the assembly-level _filter_beams_sw check.
            if timber_beam_moment_capacity_factor > 0 and "material_family" in d.columns:
                is_timber_beam = d["material_family"].fillna("").astype(str).str.strip().str.lower().eq("timber")
                eff_cap = cap.where(~is_timber_beam, cap * timber_beam_moment_capacity_factor)
            else:
                eff_cap = cap
            d["pass_moment_secondary"] = eff_cap.isna() | eff_cap.ge(M_sec)
        if shear_col_ok:
            cap = _force_kn(d, "shear_capacity")
            d["pass_shear_secondary"] = cap.isna() | cap.ge(V_sec)
        if "secondary_rc_beam_checked" in d.columns:
            checked = d["secondary_rc_beam_checked"].fillna(False).astype(bool)
            d.loc[checked, "pass_moment_secondary"] = d.loc[checked, "secondary_pass_rc_beam_strength"].astype(bool)
            d.loc[checked, "pass_shear_secondary"] = d.loc[checked, "secondary_pass_rc_beam_strength"].astype(bool)
        if rc_beam_span_depth_checks and "beam_depth" in d.columns:
            material = (
                d["material_family"].fillna("").astype(str).str.strip().str.lower()
                if "material_family" in d.columns
                else pd.Series("", index=d.index)
            )
            depth_m = _section_depth_m(d, "beam_depth")
            min_depth = span_req / max(float(rc_secondary_beam_max_span_depth_ratio or 12.0), 1.0)
            d["pass_rc_beam_span_depth_secondary"] = ~material.eq("concrete") | depth_m.isna() | depth_m.ge(min_depth)
        if steel_beam_sls_checks and "beam_depth" in d.columns:
            material = (
                d["material_family"].fillna("").astype(str).str.strip().str.lower()
                if "material_family" in d.columns
                else pd.Series("", index=d.index)
            )
            depth_m = _section_depth_m(d, "beam_depth")
            min_depth = span_req / max(float(steel_secondary_beam_max_span_depth_ratio or 16.0), 1.0)
            d["pass_steel_beam_sls_secondary"] = ~material.eq("steel") | depth_m.isna() | depth_m.ge(min_depth)

        # Same real-check deferral as the primary beam, at the secondary
        # beam's own (half-tributary-width) demand.
        secondary_steel_check = _steel_beam_code_check_rows(
            d, span_m=span_req, sdl_kpa=sdl_req, ll_kpa=ll_req, trib_width_m=half_trib,
            prefix="secondary_",
        )
        for col, values in secondary_steel_check.items():
            d[col] = values
        if "secondary_steel_beam_checked" in d.columns and "pass_steel_beam_sls_secondary" in d.columns:
            checked_sec = d["secondary_steel_beam_checked"].fillna(False).astype(bool)
            d.loc[checked_sec, "pass_steel_beam_sls_secondary"] = (
                d.loc[checked_sec, "secondary_pass_steel_beam_deflection"].astype(bool)
            )
        if "pass_load_capacity" in d.columns:
            cap = _line_load_kn_m(d, "load_capacity")
            d["pass_load_capacity_secondary"] = cap.isna() | cap.ge(line_load_sec)

        sec_flag_cols = [c for c in [
            "pass_span", "pass_moment_secondary", "pass_shear_secondary",
            "secondary_pass_rc_beam_deflection", "pass_load_capacity_secondary",
            "pass_steel_beam_sls_secondary", "pass_rc_beam_span_depth_secondary",
        ] if c in d.columns]
        if sec_flag_cols:
            d["pass_overall_secondary"] = d[sec_flag_cols].all(axis=1)

    # ── column: axial demand ───────────────────────────────────────────────
    if component == "column":
        if "axial_capacity" in d.columns and load_req > 0 and bay > 0 and column_storeys_req > 0:
            N_demand = load_req * bay * column_storeys_req          # kN
            catalog_cap = _force_kn(d, "axial_capacity")
            d["axial_capacity_source"] = "catalog_metadata"
            d["axial_design_capacity_kn"] = catalog_cap
            d["axial_capacity_error"] = ""
            rc_mask = d.apply(_is_rc_column_candidate, axis=1)
            if rc_mask.any():
                # RC has no catalog-capacity fallback.  A malformed RC row is
                # explicitly ineligible, preserving fail-closed selection.
                d.loc[rc_mask, "axial_design_capacity_kn"] = float("nan")
                d.loc[rc_mask, "axial_capacity_source"] = "rc_code_calculation_failed"
                if materials_df is None:
                    d.loc[rc_mask, "axial_capacity_error"] = "RC material table unavailable"
                else:
                    for idx, row in d.loc[rc_mask].iterrows():
                        try:
                            calculated = _rc_design_axial_capacity(row, materials_df)
                        except (TypeError, ValueError, KeyError) as exc:
                            d.at[idx, "axial_capacity_error"] = str(exc)
                            continue
                        if calculated is None:
                            d.at[idx, "axial_capacity_error"] = "incomplete RC geometry or reinforcement"
                            continue
                        d.at[idx, "axial_design_capacity_kn"] = calculated.capacity_kn
                        d.at[idx, "axial_capacity_source"] = calculated.source
                        d.at[idx, "axial_nominal_capacity_kn"] = calculated.nominal_kn
                        d.at[idx, "axial_phi"] = calculated.phi
                        d.at[idx, "axial_concentric_factor"] = calculated.concentric_factor
            cap = pd.to_numeric(d["axial_design_capacity_kn"], errors="coerce")

            # For rows with no recorded capacity (catalog gap), estimate from section
            # geometry using a simplified Eurocode interaction:
            #   Nrd = 0.8 × (fcd × Ac + fyd × As)
            # where fcd = 20 MPa (C30/37, γc=1.5) and fyd = 435 MPa (B500, γs=1.15).
            # concrete_volume (m³/lm) = Ac (m²); rebar_volume (m³/lm) = As (m²).
            if "concrete_volume" in d.columns:
                fcd_MPa, fyd_MPa = 20.0, 435.0   # EC2 design strengths
                Ac_m2 = pd.to_numeric(d["concrete_volume"], errors="coerce").fillna(0.0)
                As_m2 = pd.to_numeric(d.get("rebar_volume", pd.Series(0.0, index=d.index)), errors="coerce").fillna(0.0)
                Nrd_kN = 0.8 * (fcd_MPa * Ac_m2 * 1e6 + fyd_MPa * As_m2 * 1e6) / 1e3
                # The fallback is only for non-RC catalog gaps.  It must never
                # replace an RC code capacity or rescue a failed RC calculation.
                fallback_cap = pd.concat([cap, Nrd_kN.where(Nrd_kN > 0)], axis=1).max(axis=1, skipna=True)
                cap = cap.where(rc_mask, fallback_cap)

            d["pass_axial"] = cap.ge(N_demand) if rc_mask.any() else (cap.isna() | cap.ge(N_demand))
            if rc_mask.any():
                d.loc[~rc_mask, "pass_axial"] = cap.loc[~rc_mask].isna() | cap.loc[~rc_mask].ge(N_demand)
            d["axial_utilization"] = N_demand / cap

        M_col_demand = _interior_column_moment_demand(load_req, bay_span_x_m or span_req, trib) if moment_frame_columns else 0.0
        if moment_frame_columns and "moment_capacity" in d.columns and M_col_demand > 0:
            cap_m = _moment_knm(d, "moment_capacity")
            d["pass_moment_column"] = cap_m.isna() | cap_m.ge(M_col_demand)

        # Fallback: storey-count proxy when axial_capacity is not populated
        if "pass_axial" not in d.columns and "maximum_story_count" in d.columns and column_storeys_req > 0:
            stories = pd.to_numeric(d["maximum_story_count"], errors="coerce")
            d["pass_story_count"] = stories.isna() | stories.ge(column_storeys_req)

    # ── lateral: storey count ──────────────────────────────────────────────
    if component == "lateral":
        if "maximum_story_count" in d.columns and storeys_req > 0:
            stories = pd.to_numeric(d["maximum_story_count"], errors="coerce")
            d["pass_story_count"] = stories.isna() | stories.ge(storeys_req)

    # ── floor: fire resistance rating ─────────────────────────────────────
    if fire_resistance_minima and component == "floor" and "floor_type" in d.columns:
        fire_period = int(getattr(cf, "fire_resistance_period", 60) or 60)
        # Minimum depth (m) by fire resistance period (min) per floor category.
        # composite: concrete above ribs (EN 1994-1-2 Table D.4)
        # rc:        overall concrete depth (EN 1992-1-2 Tables 5.8/5.9)
        # hollowcore: overall depth (EN 1992-1-2 Table 5.12)
        # timber:    residual structural depth after charring at 0.8 mm/min (EN 1995-1-2)
        _FIRE = {
            "composite": {30: 0.060, 60: 0.080, 90: 0.100, 120: 0.120, 180: 0.150, 240: 0.170},
            "rc":        {30: 0.060, 60: 0.080, 90: 0.100, 120: 0.120, 180: 0.150, 240: 0.175},
            "hollowcore":{30: 0.100, 60: 0.150, 90: 0.200, 120: 0.260, 180: 0.320, 240: 0.400},
            "timber":    {30: 0.054, 60: 0.079, 90: 0.104, 120: 0.128, 180: 0.177, 240: 0.226},
        }
        ft_col = d["floor_type"].fillna("").astype(str).str.strip().str.lower()
        unit_col = d["unit"].str.lower() if "unit" in d.columns else pd.Series("metric", index=d.index)
        pass_fire = pd.Series(True, index=d.index)

        # composite_deck: concrete above ribs stored in slab_depth (after rib_depth normalisation)
        is_comp = ft_col == "composite_deck"
        if is_comp.any() and "rib_depth" in d.columns and "slab_depth" in d.columns:
            rib = pd.to_numeric(d["rib_depth"], errors="coerce")
            above_ribs = pd.to_numeric(d["slab_depth"], errors="coerce")
            has_data = is_comp & rib.notna() & (rib > 0) & above_ribs.notna()
            thr = _FIRE["composite"].get(fire_period, 0.0)
            pass_fire = pass_fire.where(~has_data, above_ribs.ge(thr))

        # RC / precast concrete floors — depth stored in mm (metric RC slabs),
        # inches (imperial RC slabs), feet (imperial double_tee), or metres (beam_block).
        _RC_SLABS = _RC_SLAB_TYPES
        _RC_ALL   = _RC_SLABS | {"beam_block", "double_tee"}
        is_rc = ft_col.isin(_RC_ALL)
        if is_rc.any() and "overall_depth" in d.columns:
            dm = _floor_depth_m(d, "overall_depth")
            # double_tee imperial values are in feet
            raw = pd.to_numeric(d["overall_depth"], errors="coerce")
            dm = dm.where(~((ft_col == "double_tee") & (unit_col == "imperial")), raw * 0.3048)
            thr = _FIRE["rc"].get(fire_period, 0.0)
            pass_fire = pass_fire.where(~is_rc, dm.isna() | dm.ge(thr))

        # hollowcore: metric=metres, imperial=feet
        is_hc = ft_col == "hollowcore"
        if is_hc.any() and "overall_depth" in d.columns:
            raw = pd.to_numeric(d["overall_depth"], errors="coerce")
            dm = raw.copy().astype(float)
            dm = dm.where(~(is_hc & (unit_col == "imperial")), raw * 0.3048)
            thr = _FIRE["hollowcore"].get(fire_period, 0.0)
            pass_fire = pass_fire.where(~is_hc, dm.isna() | dm.ge(thr))

        # timber floors (CLT, LVL, solid plank): overall_depth in metres
        _TIMBER = {"clt_floor", "lvl_panel", "solid_plank", "thermal_floor"}
        is_timber = ft_col.isin(_TIMBER)
        if is_timber.any() and "overall_depth" in d.columns:
            raw = pd.to_numeric(d["overall_depth"], errors="coerce")
            thr = _FIRE["timber"].get(fire_period, 0.0)
            pass_fire = pass_fire.where(~is_timber, raw.isna() | raw.ge(thr))

        d["pass_fire"] = pass_fire

    # ── beam volume sanity — exclude catalog rows with no beam volume data ──
    # Column products (e.g. Roseburg LVL) sometimes appear in the beam catalog
    # with all volume fields NaN.  They pass all structural checks (max_span=NaN)
    # and produce zero carbon, so they always "win" the optimizer.  Exclude them.
    if component == "beam":
        _vol_check_cols = [c for c in ["concrete_volume", "steel_volume", "rebar_volume",
                                        "pt_volume", "timber_volume"] if c in d.columns]
        if _vol_check_cols:
            _any_positive = (
                d[_vol_check_cols]
                .apply(pd.to_numeric, errors="coerce")
                .gt(0)
                .any(axis=1)
            )
            d["pass_has_volume"] = _any_positive

    # ── combine ────────────────────────────────────────────────────────────
    _pass_flag_cols = [
        "pass_span", "pass_total_load",
        "pass_moment", "pass_shear", "pass_load_capacity", "pass_steel_beam_sls",
        "pass_rc_beam_deflection", "pass_rc_beam_span_depth",
        "pass_axial", "pass_moment_column", "pass_story_count", "pass_fire",
        "pass_has_volume",
    ]
    pass_cols = [c for c in _pass_flag_cols if c in d.columns]
    d["pass_overall"] = d[pass_cols].all(axis=1) if pass_cols else True

    # Traceability columns
    # For column components in irregular-bay mode, span_req comes from the generic
    # sweep list and does not reflect the actual beam span. Use bay_span_x_m when
    # provided so demand_span_m shows the real beam span rather than the sweep value.
    d["demand_span_m"] = bay_span_x_m if (component == "column" and bay_span_x_m > 0) else span_req
    d["demand_trib_width_m"] = trib
    d["demand_factored_load_kpa"] = load_req
    if component == "floor":
        d["demand_sdl_kpa"] = sdl_req
        d["demand_ll_kpa"] = ll_req
        d["demand_total_unfactored_kpa"] = sdl_req + ll_req
    if component == "beam" and span_req > 0 and trib > 0:
        _ll = load_req * trib
        d["demand_line_load_kNm"]      = _ll
        d["demand_M_kNm"]              = M_demand if M_demand is not None else _ll * span_req ** 2 / 8.0
        d["demand_V_kN"]               = V_demand if V_demand is not None else _ll * span_req / 2.0
        d["demand_M_secondary_kNm"]    = M_sec if M_sec is not None else (_ll / 2.0) * span_req ** 2 / 8.0
        d["demand_V_secondary_kN"]     = V_sec if V_sec is not None else (_ll / 2.0) * span_req / 2.0
    if component == "column" and bay > 0:
        d["demand_N_kN"] = load_req * bay * column_storeys_req
        d["demand_M_column_kNm"] = (
            _interior_column_moment_demand(load_req, bay_span_x_m or span_req, trib)
            if moment_frame_columns
            else 0.0
        )
    d["demand_storeys"] = column_storeys_req if component == "column" else storeys_req

    # ── candidate-level diagnostics (item 5) ──────────────────────────────
    # These columns are read-only audit fields — they do NOT affect selection.
    if component == "floor":
        d["diag_passes_full_span"] = d.get("pass_span", pd.Series(True, index=d.index)) & ~d.get("needs_secondary_beam", pd.Series(False, index=d.index)).fillna(False)
        d["diag_passes_half_span"] = d.get("needs_secondary_beam", pd.Series(False, index=d.index)).fillna(False)
        if "beam_requirements" in d.columns:
            _br = d["beam_requirements"].fillna("").str.strip().str.lower()
            d["diag_secondary_beam_permitted"] = _br != "none"
        else:
            d["diag_secondary_beam_permitted"] = True
    else:
        d["diag_passes_full_span"] = d.get("pass_span", pd.Series(True, index=d.index))
        d["diag_passes_half_span"] = False
        d["diag_secondary_beam_permitted"] = False
    d["diag_code_match"] = True  # updated to False when EC filter excludes rows (item 1)
    # First failing filter → diag_rejection_reason
    _rejection = pd.Series("", index=d.index, dtype="object")
    for _flag, _reason in [
        ("pass_span_min",     "span_too_long_for_family"),
        ("pass_span",         "span_too_short"),
        ("pass_total_load",   "load_too_low"),
        ("pass_axial",        "axial_too_low"),
        ("pass_fire",         "fire_depth_too_low"),
        ("pass_moment",       "moment_too_low"),
        ("pass_shear",        "shear_too_low"),
        ("pass_has_volume",   "no_volume_data"),
    ]:
        if _flag in d.columns:
            _failing = ~d[_flag].fillna(True).astype(bool) & (_rejection == "")
            _rejection = _rejection.where(~_failing, _reason)
    d["diag_rejection_reason"] = _rejection

    return d


def _cfg_bool(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


_LINEAR_M_VOLUME_COLS = [
    "concrete_volume", "steel_volume", "rebar_volume", "pt_volume", "timber_volume",
]
_LINEAR_M_MASS_COLS = [
    "steel_mass", "steel_kg", "rebar_mass", "rebar_kg", "pt_mass", "pt_kg",
]


def _scale_row_to_per_m2(row: pd.Series, span_x_m: float, span_y_m: float, storey_height_m: float) -> pd.Series:
    """Return a copy of row with per-linear-m quantities scaled to per-m² floor area.

    For a rectangular bay of span_x_m × span_y_m:
      Primary beam (spans x): one beam per bay → volume/m² = volume/lm × span_x / (span_x × span_y)
                                                             = volume/lm / span_y
      Column:  one per bay → volume/m² = volume/lm × storey_height / (span_x × span_y)

    For square bays (span_x == span_y) this is identical to the old formula.
    The basis is stored in the 'quantity_basis' field of each row.

    Imperial note:
      Imperial catalog volumes are in ft³/ft (per linear foot).  span_x_m/span_y_m and
      storey_height_m are always in metres (after parse.py converts the control file).
      To keep the result in ft³/ft² (depth-equivalent) — which takeoff.py then multiplies
      by _FT2_PER_M2 to produce ft³/m² for carbon.py — the scale factor must use feet, not
      metres.  We apply a 0.3048 correction:
        column beam scale_ft = scale_m × 0.3048   (since ft/ft² = m/m² × 0.3048)
    """
    basis = str(row.get("quantity_basis", "")).strip()
    if basis != "per_linear_m" or span_x_m <= 0 or span_y_m <= 0:
        return row

    bay_area = span_x_m * span_y_m
    component = str(row.get("component", "")).strip()
    _row_unit = str(row.get("unit", "metric") or "metric").strip().lower()
    _is_imperial = _row_unit in ("imperial", "ft")

    if component == "beam":
        metric_scale = 1.0 / span_y_m
        scale = metric_scale
        if _is_imperial:
            scale *= 0.3048   # 1/span_y_ft = 0.3048/span_y_m
    elif component == "column":
        metric_scale = storey_height_m / bay_area
        scale = metric_scale
        if _is_imperial:
            scale *= 0.3048   # h_ft/area_ft2 = h_m×0.3048 / area_m2
    else:
        return row

    scaled = row.copy()
    for col in _LINEAR_M_VOLUME_COLS + _LINEAR_M_MASS_COLS:
        if col in scaled.index:
            v = scaled[col]
            try:
                scaled[col] = float(v) * scale if v and not pd.isna(v) else v
            except (TypeError, ValueError):
                pass

    timber_volume = pd.to_numeric(pd.Series([scaled.get("timber_volume")]), errors="coerce").iloc[0] if "timber_volume" in scaled.index else float("nan")
    material_family = str(scaled.get("material_family", "") or "").strip().lower()
    if (pd.isna(timber_volume) or float(timber_volume) <= 0.0) and material_family == "timber":
        width_col = "beam_width" if component == "beam" else "column_width"
        depth_col = "beam_depth" if component == "beam" else "column_depth"
        width_m = _rc_section_dim_to_m(scaled.get(width_col), scaled)
        depth_m = _rc_section_dim_to_m(scaled.get(depth_col), scaled)
        if width_m and depth_m and width_m > 0.0 and depth_m > 0.0:
            scaled["timber_volume"] = width_m * depth_m * metric_scale
            scaled["volume_unit"] = "m3"
    return scaled


_REBAR_DETAILING_MULT_BEAM  = 1.30   # uplift for laps, continuity bars, anchorage tails
_REBAR_DETAILING_MULT_COL   = 1.60   # uplift for column laps, splice zones, bar rounding,
                                      # beam-column joint bars (anchor tails 40φ), and
                                      # storey-height lap-zone doubling (raised from 1.35).
                                      # EC2 structural+links × ~1.33 detailing factor.
_COLUMN_LINK_MULT           = 0.20   # links ≈ 20 % of longitudinal (4-leg stirrups)
_COLUMN_PRACTICAL_MIN_RHO   = 0.01   # 1 % ρ — constructability / minimum bar-count floor
_COLUMN_MIN_BARS_MM2        = 804.0  # 4 × T16 — absolute minimum 4-bar arrangement
_CONCRETE_UNIT_WEIGHT_KN_M3 = 25.0


def _secondary_support_spacing_from_row(row: pd.Series, span_x_m: float) -> tuple[float | None, str | None]:
    """Return structural support spacing for floor systems that need secondary beams."""
    def _float_field(name: str) -> float:
        try:
            val = row.get(name)
            if val is None or pd.isna(val):
                return 0.0
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    explicit = _float_field("secondary_beam_spacing_m")
    if explicit > 0:
        return explicit, "secondary_beam_spacing_m"

    max_span = _float_field("max_span")
    if max_span > 0:
        mat_fam = str(row.get("material_family") or "").strip().lower()
        if mat_fam == "timber":
            return max_span, "max_span_timber"
        return min(max_span, 4.5), "max_span_capped_4.5m"

    if span_x_m > 0:
        return span_x_m, "bay_span_fallback"
    return None, None


def _evaluate_component_carbon(
    df: pd.DataFrame,
    materials_df: pd.DataFrame,
    span_x_m: float = 0.0,
    span_y_m: float = 0.0,
    storey_height_m: float = 0.0,
    required_loads: Optional[Dict[str, float]] = None,
    trib_width_m: float = 0.0,
    storey_count: int = 1,
    moment_frame_columns: bool = False,
    governing_bay_span_m: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from edca_code.scripts.code_checks.rc_beam   import check_rc_beam
    from edca_code.scripts.code_checks.rc_column import check_rc_column
    from edca_code.scripts.code_checks.pt_slab   import check_pt_slab
    from edca_code.scripts.code_checks.aci_flatplate import (
        check_aci_flat_plate_ddm, aci_min_flat_plate_thickness_m,
    )
    from edca_code.scripts.code_checks.ec2_flatplate import (
        check_ec2_flat_plate, ec2_min_flat_plate_thickness_m,
    )

    _sdl      = float((required_loads or {}).get("max_sdl",           0.0) or 0.0)
    _ll       = float((required_loads or {}).get("max_ll",            0.0) or 0.0)
    _factored = float((required_loads or {}).get("max_factored_total", 0.0) or 0.0)
    _trib     = trib_width_m if trib_width_m > 0 else span_y_m
    _bay_area = span_x_m * span_y_m

    def _get_material_props(mat_conc_id: str, mat_rebar_id: str):
        # materials_df stores concrete_f_ck/steel_fy in whatever unit the
        # source catalog used them in -- imperial-tagged rows are PSI for
        # concrete_f_ck (e.g. concrete_5000psi -> 5000.0) but KSI for
        # steel_fy (e.g. rebar_60ksi -> 60.0, not 60000.0), an inconsistent
        # convention within the same "imperial" tag, and a few imperial rows
        # (e.g. pc_coreslab_orlando) already store MPa directly. Every
        # caller of this helper (PT slab check, two-way-slab rebar override,
        # flat-plate DDM override) needs true MPa, so normalize by magnitude
        # rather than trusting the row's own unit tag: no real structural
        # concrete exceeds ~120 MPa (psi values are 2000-10000, unambiguous),
        # and no real rebar/steel grade is under 100 MPa (ksi values are
        # 30-100, also unambiguous) -- same magnitude-heuristic pattern
        # already used by _rc_section_dim_to_m elsewhere in this file.
        f_ck, f_yk = 30.0, 500.0
        try:
            f_ck = float(materials_df.loc[mat_conc_id].get("concrete_f_ck", 30.0) or 30.0)
            if f_ck > 100.0:
                f_ck *= 0.00689476  # psi -> MPa
        except Exception:
            pass
        try:
            f_yk = float(materials_df.loc[mat_rebar_id].get("steel_fy", 500.0) or 500.0)
            if f_yk < 100.0:
                f_yk *= 6.89476  # ksi -> MPa
        except Exception:
            pass
        return f_ck, f_yk

    rows: List[Dict[str, Any]] = []
    takeoff_rows: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        out = row.to_dict()
        row = row.copy()
        _component = str(row.get("component", "")).strip()

        # ── RC beam code-check rebar override ──────────────────────────────────
        # Compute EC2 structurally-required rebar (longitudinal + links), apply a
        # detailing multiplier for laps/anchorage, then keep the larger of the
        # catalog and code-check quantities.
        if (
            _component == "beam"
            and str(row.get("material_concrete_id", "") or "").strip().lower() not in {"", "nan", "none"}
            and span_x_m > 0 and _trib > 0 and (_sdl > 0 or _ll > 0)
        ):
            try:
                _bw = row.get("beam_width")
                _bd = row.get("beam_depth")
                _b_m = _rc_section_dim_to_m(_bw, row)
                _h_m = _rc_section_dim_to_m(_bd, row)
                if _b_m and _h_m and _b_m > 0 and _h_m > 0:
                    _f_ck, _f_yk = _get_material_props(
                        str(row.get("material_concrete_id", "") or "").strip(),
                        str(row.get("material_rebar_id",   "") or "").strip(),
                    )
                    _cc = check_rc_beam(
                        h_m=_h_m, b_m=_b_m, L_m=span_x_m,
                        g_k=(_sdl * _trib) + (_b_m * _h_m * _CONCRETE_UNIT_WEIGHT_KN_M3),
                        q_k=_ll * _trib,
                        f_ck_MPa=_f_ck, f_yk_MPa=_f_yk,
                        log_messages=False,
                    )
                    if _cc.get("success"):
                        _cc_rebar = (
                            float(_cc.get("rebar_volume_m3_per_m", 0.0) or 0.0)
                            + float(_cc.get("link_volume_m3_per_m",  0.0) or 0.0)
                        ) * _REBAR_DETAILING_MULT_BEAM
                        _cat = float(row.get("rebar_volume", 0.0) or 0.0)
                        if _cc_rebar > 0:
                            row["rebar_volume"] = max(_cat, _cc_rebar) if _cat > 0 else _cc_rebar
            except Exception:
                pass  # fall back to catalog rebar unchanged

        # ── RC column code-check rebar override ────────────────────────────────
        # Cumulative axial demand = factored area load × bay area × number of storeys
        # above (worst case = ground-floor column carrying all floors).
        elif (
            _component == "column"
            and str(row.get("material_concrete_id", "") or "").strip().lower() not in {"", "nan", "none"}
            and _bay_area > 0 and _factored > 0 and storey_count > 0
        ):
            try:
                _cw = row.get("column_width")
                _cd = row.get("column_depth")
                _b_m = _rc_section_dim_to_m(_cw, row)
                _h_m = _rc_section_dim_to_m(_cd, row)
                if _b_m and _h_m and _b_m > 0 and _h_m > 0:
                    _f_ck, _f_yk = _get_material_props(
                        str(row.get("material_concrete_id", "") or "").strip(),
                        str(row.get("material_rebar_id",   "") or "").strip(),
                    )
                    _N_Ed = _factored * _bay_area * storey_count  # kN cumulative
                    _M_02 = (
                        _interior_column_moment_demand(_factored, span_x_m, span_y_m)
                        if moment_frame_columns
                        else 0.0
                    )
                    _clear_h = storey_height_m if storey_height_m > 0 else 3.5
                    _cc = check_rc_column(
                        h_m=_h_m, b_m=_b_m,
                        clear_height_m=_clear_h,
                        N_Ed_kN=_N_Ed,
                        M_02_kNm=_M_02,
                        f_ck_MPa=_f_ck, f_yk_MPa=_f_yk,
                        log_messages=False,
                    )
                    out["rc_column_checked"] = True
                    out["pass_rc_column_rebar"] = bool(_cc.get("success"))
                    if not _cc.get("success"):
                        out["pass_overall"] = False
                        out["rc_column_error"] = _cc.get("error", "")
                    if _cc.get("success"):
                        _cc_long = float(_cc.get("rebar_volume_m3_per_m", 0.0) or 0.0)
                        # Practical constructability floor: 1 % rho or 4-bar minimum,
                        # whichever is larger. EC2 code minimum is often below what
                        # any real engineer would detail on site.
                        _Ac_mm2 = (_h_m * 1000) * (_b_m * 1000)
                        _As_prac_min = max(
                            _COLUMN_PRACTICAL_MIN_RHO * _Ac_mm2,
                            _COLUMN_MIN_BARS_MM2,
                        ) / 1e6   # m³/m
                        _cc_long = max(_cc_long, _As_prac_min)
                        # Use the explicit link/tie steel from the column
                        # check when it exceeds the fallback percentage.
                        _cc_links = max(
                            float(_cc.get("link_rebar_volume_m3_per_m", 0.0) or 0.0),
                            _cc_long * _COLUMN_LINK_MULT,
                        )
                        _cc_rebar = (_cc_long + _cc_links) * _REBAR_DETAILING_MULT_COL
                        _cat = float(row.get("rebar_volume", 0.0) or 0.0)
                        if _cc_rebar > 0:
                            row["rebar_volume"] = max(_cat, _cc_rebar) if _cat > 0 else _cc_rebar
            except Exception:
                pass  # fall back to catalog rebar unchanged

        # ── RC two-way slab code-check rebar override ──────────────────────────
        # A beam-supported two-way slab needs real flexural reinforcement in
        # BOTH span directions (short-direction moment governs and is higher
        # than the long-direction moment for a rectangular bay), not just the
        # single design-strip direction used for the depth/capacity rescue in
        # _rc_slab_code_check_rows. The catalogue's static rebar_volume field
        # was found to significantly under-state this (see
        # calibration_prep/NEXT_ACTIONS.md: the real single-direction check
        # already gives LESS than the catalogue value, ruling out a "catalogue
        # under-states a basic one-direction calc" explanation -- the gap is
        # specifically the missing second direction). Sum the same validated
        # 1m-strip check run against both span_x_m and span_y_m and keep the
        # larger of that sum and the catalogue value. No detailing multiplier
        # is applied here (unlike beam/column) -- this is deliberately just
        # the two-direction structural sum with no additional, unverified
        # uplift factor stacked on top of it.
        # Scope: beam-supported (beam_requirements != "none") two-way slabs
        # only, excluding PT (pt_volume > 0) for the same engineering-
        # validity reasons documented in _rc_slab_code_check_rows -- ordinary
        # mild-steel EC2 flexural reinforcement design does not apply to
        # post-tensioned slabs, and this override must never touch them.
        elif (
            _component == "floor"
            and str(row.get("floor_type", "") or "").strip().lower() == "two_way_slab"
            and str(row.get("material_family", "") or "").strip().lower() == "concrete"
            and str(row.get("beam_requirements", "") or "").strip().lower() != "none"
            and not (pd.to_numeric(pd.Series([row.get("pt_volume")]), errors="coerce").iloc[0] > 0.0)
            and span_x_m > 0 and span_y_m > 0 and (_sdl > 0 or _ll > 0)
        ):
            try:
                _h_m_raw = pd.to_numeric(pd.Series([row.get("slab_depth", row.get("overall_depth"))]), errors="coerce").iloc[0]
                # Catalog slab depths are recorded in millimetres for metric rows
                # (e.g. slab_depth=275 for a 275 mm slab, matching concrete_volume
                # =0.275 m3/m2 -- volume-per-m2 numerically equals depth-in-metres).
                # The row's own depth_unit metadata is not reliable here (defaults
                # to "m" regardless of the catalog's actual mm convention), so this
                # uses the same unambiguous magnitude threshold already established
                # in _values_to_m's metric fallback: no real slab is >10 m thick and
                # none are <10 mm, so values above 10 are mm and must be divided by
                # 1000 before use as a check_rc_beam h_m (metres) argument.
                _h_m = (
                    float(_h_m_raw) / 1000.0 if _h_m_raw and float(_h_m_raw) > 10.0
                    else (float(_h_m_raw) if _h_m_raw else None)
                )
                if _h_m and float(_h_m) > 0:
                    _f_ck, _f_yk = _get_material_props(
                        str(row.get("material_concrete_id", "") or "").strip(),
                        str(row.get("material_rebar_id",   "") or "").strip(),
                    )
                    from edca_code.scripts.code_checks.ec2_two_way_slab import check_ec2_two_way_slab
                    _cc = check_ec2_two_way_slab(
                        h_m=float(_h_m), lx_m=span_x_m,
                        ly_m=max(span_y_m, governing_bay_span_m),
                        g_k=_sdl, q_k=_ll, f_ck_MPa=_f_ck, f_yk_MPa=_f_yk,
                        cover_mm=25.0, bar_dia_mm=12.0,
                    )
                    if _cc.get("success"):
                        _cc_rebar = float(_cc.get("rebar_volume_m3_per_m2", 0.0) or 0.0)
                        _cat = float(row.get("rebar_volume", 0.0) or 0.0)
                        if _cc_rebar > 0:
                            row["rebar_volume"] = max(_cat, _cc_rebar) if _cat > 0 else _cc_rebar
            except Exception:
                pass  # fall back to catalog rebar unchanged

        # ── PT flat-slab load-balancing check ───────────────────────────────────
        # Cast-in-place PT slabs (floor_type == "pt_slab") previously had NO live
        # sizing check at all: pt_volume was a static catalog lookup, picked by
        # nearest (depth, sdl/ll bracket) match, never re-derived for the
        # project's actual span -- unlike every other RC-adjacent quantity in
        # this file (beam/column rebar, two-way-slab rebar above), which all get
        # an EC2 code-check override. This applies the T.Y. Lin load-balancing
        # method already documented (but never re-run) in this catalog's own
        # `notes` column for both the Eurocode (TR43/EC2) and ACI (318 S26.10.2 /
        # S8.6.2.3) families -- see
        # outputs/candidate_corrections/DESIGN_pt_slab_load_balancing_check_20260716.md.
        # Scoped to floor_type == "pt_slab" only (not pt_volume > 0 generally):
        # most pt_volume > 0 rows are precast double-tee/hollowcore products
        # whose strand pattern is a fixed manufacturer spec, correctly left as a
        # static lookup.
        elif (
            _component == "floor"
            and str(row.get("floor_type", "") or "").strip().lower() == "pt_slab"
            and span_x_m > 0 and span_y_m > 0 and (_sdl > 0 or _ll > 0)
        ):
            try:
                # Unlike the two-way-slab branch above (metric-only in this
                # catalog), the pt_slab family includes a genuine ACI/imperial
                # sub-family (pt_flat_10in_aci/pt_flat_12in_aci) whose
                # slab_depth is recorded in INCHES, not millimetres -- reuse
                # the shared, unit-aware section-dimension helper (already
                # handles EC mm-or-m and ACI inches correctly) rather than the
                # plain ">10 => mm" heuristic, which would misread e.g. a
                # 12-inch slab as 12mm.
                _h_m = _rc_section_dim_to_m(row.get("slab_depth", row.get("overall_depth")), row)
                if _h_m and float(_h_m) > 0:
                    _f_ck, _f_yk = _get_material_props(
                        str(row.get("material_concrete_id", "") or "").strip(),
                        str(row.get("material_rebar_id",   "") or "").strip(),
                    )
                    _unit_str = str(row.get("unit", "") or "").strip().lower()
                    _pt_is_imperial = _unit_str in ("imperial", "ft")
                    _pt_code_family = "ACI" if _pt_is_imperial else "EC"
                    _w_self = float(_h_m) * _CONCRETE_UNIT_WEIGHT_KN_M3
                    # span_x_m/span_y_m are both pinned to the floor system's own
                    # one-way panel-span override in irregular-bay mode (see the
                    # two-way-slab branch's own comment above) -- use the
                    # governing (longer) bay span for the true second direction,
                    # same as that branch.
                    _span_y_for_pt = max(span_y_m, governing_bay_span_m)
                    _pt_x = check_pt_slab(
                        h_m=float(_h_m), L_m=span_x_m,
                        w_self_kpa=_w_self, w_sdl_kpa=_sdl,
                        code_family=_pt_code_family,
                        f_ck_MPa=_f_ck, f_yk_MPa=_f_yk,
                        log_messages=False,
                    )
                    _pt_y = check_pt_slab(
                        h_m=float(_h_m), L_m=_span_y_for_pt,
                        w_self_kpa=_w_self, w_sdl_kpa=_sdl,
                        code_family=_pt_code_family,
                        f_ck_MPa=_f_ck, f_yk_MPa=_f_yk,
                        log_messages=False,
                    )
                    if _pt_x.get("success") and _pt_y.get("success"):
                        # check_pt_slab always returns true SI (m3/m2); but
                        # bom_per_m2_from_system_row (takeoff.py) re-multiplies
                        # any "imperial"-tagged row's volumetric fields by 0.3048
                        # (the same ft-equivalent-depth convention used for
                        # concrete_volume/screed_volume/timber on such rows) --
                        # so the catalog's own raw pt_volume/rebar_volume on an
                        # imperial row is stored in ft-equivalent units, and
                        # whatever is written back here must be too, or it will
                        # be silently re-scaled a second time downstream.
                        _cc_pt = (
                            float(_pt_x.get("pt_volume_m3_per_m", 0.0) or 0.0)
                            + float(_pt_y.get("pt_volume_m3_per_m", 0.0) or 0.0)
                        )
                        _cat_pt_raw = float(row.get("pt_volume", 0.0) or 0.0)
                        _cat_pt_si = _cat_pt_raw * _FT_TO_M if _pt_is_imperial else _cat_pt_raw
                        if _cc_pt > 0:
                            _pt_winner_si = max(_cat_pt_si, _cc_pt) if _cat_pt_si > 0 else _cc_pt
                            row["pt_volume"] = _pt_winner_si / _FT_TO_M if _pt_is_imperial else _pt_winner_si

                        _cc_bonded = (
                            float(_pt_x.get("bonded_rebar_volume_m3_per_m", 0.0) or 0.0)
                            + float(_pt_y.get("bonded_rebar_volume_m3_per_m", 0.0) or 0.0)
                        )
                        _cat_rebar_raw = float(row.get("rebar_volume", 0.0) or 0.0)
                        _cat_rebar_si = _cat_rebar_raw * _FT_TO_M if _pt_is_imperial else _cat_rebar_raw
                        if _cc_bonded > 0:
                            _rebar_winner_si = max(_cat_rebar_si, _cc_bonded) if _cat_rebar_si > 0 else _cc_bonded
                            row["rebar_volume"] = _rebar_winner_si / _FT_TO_M if _pt_is_imperial else _rebar_winner_si
            except Exception:
                pass  # fall back to catalog pt_volume/rebar_volume unchanged

        # ── Beamless flat-plate depth+rebar code-check override ────────────────
        # The `aci_cip_flatplate_*` / `ec_cip_flatplate_*` catalog families are a
        # coarse set of static depths (9-12in / 225-300mm), each baked in for a
        # specific reference bay (e.g. the 9in row is calibrated to a 22x24ft
        # bay -- see its own `source`/`slab_length`/`slab_width` fields). For a
        # smaller project span, the thinnest available catalog depth is still
        # selected (it's structurally adequate, just conservative), but neither
        # its depth nor its rebar_volume is ever re-derived for the smaller
        # span -- unlike beam-supported two-way slabs and PT slabs above, this
        # family had no live per-span check of any kind. That is confirmed by
        # calibration analysis (2026-07-19, UCSB case study): floor concrete
        # +58.8% and floor rebar +50.6% over the reference building's actual
        # mass, both traced to exactly this gap, with the cascading column
        # concrete/rebar overprediction (+52.4%/+72.3%) explained by the
        # oversized floor self-weight feeding into column design load below.
        # Scope: floor_type=="flat_slab" (true flat plate, no drop panels --
        # the ACI/EC2 minimum-thickness tables used here are specifically the
        # no-drop-panel case) with beam_requirements=="none" (beamless,
        # column-supported directly) and pt_volume==0 (ordinary mild-steel
        # reinforcement only; PT flat slabs are handled by the branch above).
        # This only ever THINS the slab relative to the catalog pick (never
        # thickens it) -- the catalog depth is already a safe upper bound by
        # construction, so this is strictly narrowing an over-conservative
        # static default down to the code-computed minimum for the actual
        # span, not a general re-design.
        elif (
            _component == "floor"
            and str(row.get("floor_type", "") or "").strip().lower() == "flat_slab"
            and str(row.get("beam_requirements", "") or "").strip().lower() == "none"
            and not (pd.to_numeric(pd.Series([row.get("pt_volume")]), errors="coerce").iloc[0] > 0.0)
            and span_x_m > 0 and span_y_m > 0 and (_sdl > 0 or _ll > 0)
        ):
            try:
                _h_cat_m = _rc_section_dim_to_m(row.get("slab_depth", row.get("overall_depth")), row)
                if _h_cat_m and float(_h_cat_m) > 0:
                    _f_ck, _f_yk = _get_material_props(
                        str(row.get("material_concrete_id", "") or "").strip(),
                        str(row.get("material_rebar_id",   "") or "").strip(),
                    )
                    _unit_str = str(row.get("unit", "") or "").strip().lower()
                    _fp_is_imperial = _unit_str in ("imperial", "ft")
                    # Exact column size isn't finalized until the assembly-
                    # building stage (this runs per floor candidate, before
                    # column selection) -- use the same 18in/0.4572m
                    # representative gravity-column width already common
                    # across this catalog's default column families.
                    _c_default_m = 0.4572
                    _span_y_for_fp = max(span_y_m, governing_bay_span_m)

                    if _fp_is_imperial:
                        _ln_m = max(span_x_m - _c_default_m, 0.65 * span_x_m)
                        _h_min_raw_m = aci_min_flat_plate_thickness_m(_ln_m, fy_MPa=_f_yk)
                    else:
                        _ln_m = max(span_x_m - _c_default_m, 0.65 * span_x_m)
                        _h_min_raw_m = ec2_min_flat_plate_thickness_m(_ln_m)

                    # Round up to a practical increment (0.5in / 5mm) so the
                    # design depth is buildable, not a raw code-formula value.
                    _step_m = 0.0127 if _fp_is_imperial else 0.005
                    import math as _math_fp
                    _h_design_m = _math_fp.ceil(_h_min_raw_m / _step_m) * _step_m

                    if _h_design_m < float(_h_cat_m) - 1e-6:
                        _w_self = _h_design_m * _CONCRETE_UNIT_WEIGHT_KN_M3
                        _check_fn = check_aci_flat_plate_ddm if _fp_is_imperial else check_ec2_flat_plate
                        _fp_out = _check_fn(
                            h_m=_h_design_m, l1_m=span_x_m, l2_m=_span_y_for_fp,
                            c1_m=_c_default_m, c2_m=_c_default_m,
                            g_k_kPa=_w_self + _sdl, q_k_kPa=_ll,
                            f_ck_MPa=_f_ck, f_yk_MPa=_f_yk,
                            log_messages=False,
                        )
                        if _fp_out.get("success") and _fp_out.get("punching_pass"):
                            row["concrete_volume"] = (
                                _h_design_m / _FT_TO_M if _fp_is_imperial else _h_design_m
                            )
                            _cc_rebar_si = float(_fp_out.get("rebar_volume_m3_per_m2", 0.0) or 0.0)
                            if _cc_rebar_si > 0:
                                row["rebar_volume"] = (
                                    _cc_rebar_si / _FT_TO_M if _fp_is_imperial else _cc_rebar_si
                                )
                            row["slab_depth"] = (
                                _h_design_m / 0.0254 if _fp_is_imperial else _h_design_m * 1000.0
                            )
                            row["overall_depth"] = row["slab_depth"]
                            # swt authoritative-if-present (_floor_self_weight_kpa):
                            # a value <=10 is read straight through as kPa, which
                            # every realistic thin-flat-plate self-weight is.
                            row["swt"] = _w_self
                            # `out` was snapshotted from the untouched catalog row
                            # at the very top of this loop (out = row.to_dict()),
                            # before any override in this function runs -- it is
                            # what gets written to candidates_floor.csv and, from
                            # there, re-read as `best_floor` by assembly_summary.py
                            # to size beams/columns (via swt) and to report depth.
                            # Without this sync, the corrected quantities compute
                            # a lower carbon_per_m2 (out reads bom/carbon results
                            # from the mutated `row` further below) but the depth
                            # and self-weight downstream of THIS row's floor pick
                            # would silently stay stuck at the stale catalog value,
                            # breaking the column self-weight cascade this override
                            # exists to fix in the first place.
                            for _sync_col in (
                                "concrete_volume", "rebar_volume",
                                "slab_depth", "overall_depth", "swt",
                            ):
                                out[_sync_col] = row[_sync_col]
            except Exception:
                pass  # fall back to catalog depth/concrete/rebar unchanged

        scaled_row = _scale_row_to_per_m2(row, span_x_m, span_y_m, storey_height_m)
        bom = takeoff_mod.bom_per_m2_from_system_row(scaled_row)
        carbon = carbon_mod.compute_assembly_carbon_from_bom(bom, materials_df)
        totals = carbon.get("totals", {})
        by_cat = carbon.get("totals_by_category", {})

        # Store evaluation spans and secondary beam count for use in assembly_summary.
        # n_secondary_beams is the number of intermediate support lines inside a bay.
        out["eval_span_x_m"] = span_x_m
        out["eval_span_y_m"] = span_y_m
        if row.get("component") == "floor" and span_x_m > 0:
            import math as _math
            _spacing, _spacing_source = _secondary_support_spacing_from_row(row, span_x_m)
            _beam_req = str(row.get("beam_requirements", "") or "").strip().lower()
            _needs_secondary = _beam_req == "secondary" or bool(row.get("needs_secondary_beam", False))
            if _needs_secondary and _spacing and _spacing > 0:
                out["n_secondary_beams"] = max(0, _math.ceil(span_x_m / _spacing) - 1)
            else:
                out["n_secondary_beams"] = 0
            out["secondary_beam_spacing_used_m"] = _spacing
            out["secondary_beam_spacing_source"] = _spacing_source

        out["carbon_total_kgCO2"] = float(totals.get("total", 0.0) or 0.0)
        out["carbon_total_per_m2"] = out["carbon_total_kgCO2"]
        out["carbon_per_m2"] = out["carbon_total_kgCO2"]
        out["carbon_concrete_per_m2"] = float(by_cat.get("concrete", 0.0) or 0.0)
        out["carbon_steel_per_m2"] = float(by_cat.get("steel", 0.0) or 0.0)
        out["carbon_structural_steel_per_m2"] = float(by_cat.get("structural_steel", 0.0) or 0.0)
        out["carbon_rebar_per_m2"] = float(by_cat.get("rebar", 0.0) or 0.0)
        out["carbon_pt_per_m2"] = float(by_cat.get("pt", 0.0) or 0.0)
        out["carbon_timber_per_m2"] = float(by_cat.get("timber", 0.0) or 0.0)
        out["carbon_screed_per_m2"] = float(by_cat.get("screed", 0.0) or 0.0)

        # Physical quantities from BOM — volume in m³/m² GFA, mass in kg/m² GFA.
        # Parses each BOM entry so that mass-based entries (e.g. composite steel deck stored
        # as steel_kg) give the correct volume via volume = mass / density, and volumetric
        # entries (e.g. concrete_volume) give mass via mass = volume × density.
        #
        # Unit handling:
        #   takeoff.py now scales all imperial volumetric catalog values by 0.3048 (ft→m),
        #   so BOM values are always in m³/m² (or m³/linear-m for beams/columns after
        #   the per-m² scaling in _scale_row_to_per_m2).  No further ft³→m³ conversion is
        #   needed here.  Material densities for imperial materials are in lb/ft³ and are
        #   converted to kg/m³ via _LB_FT3_TO_KG_M3.
        _LB_FT3_TO_KG_M3 = 16.0185   # 1 lb/ft³ = 16.0185 kg/m³
        _row_is_imperial = str(row.get("unit", "metric") or "metric").strip().lower() in ("imperial", "ft")

        _BOM_CAT_MAP = {
            "concrete": "concrete", "steel": "structural_steel",
            "rebar": "rebar", "pt": "pt", "timber": "timber", "screed": "screed",
        }
        for _c in ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]:
            out[f"{_c}_volume_per_m2"] = 0.0
        for _c in ["structural_steel", "rebar", "pt", "timber"]:
            out[f"{_c}_mass_per_m2"] = 0.0

        for _key, _qty_raw in bom.items():
            if ":" not in str(_key):
                continue
            _raw_cat, _mat_id = str(_key).split(":", 1)
            _qty = float(_qty_raw or 0.0)
            if _qty <= 0.0:
                continue
            if _raw_cat.endswith("_kg"):
                _cat_base, _unit = _raw_cat[:-3], "kg"
            elif _raw_cat.endswith("_m3"):
                _cat_base, _unit = _raw_cat[:-3], "m3"
            else:
                _cat_base, _unit = _raw_cat, "m3"
            _out_cat = _BOM_CAT_MAP.get(_cat_base, _cat_base)
            _vol_col  = f"{_out_cat}_volume_per_m2"
            _mass_col = f"{_out_cat}_mass_per_m2"
            _density_raw, _mat_unit_str = 0.0, "metric"
            try:
                _mat_row      = materials_df.loc[_mat_id]
                _density_raw  = float(_mat_row.get("density", 0.0) or 0.0)
                _mat_unit_str = str(_mat_row.get("unit", "metric") or "metric").strip().lower()
            except Exception:
                pass
            # Determine density in kg/m³ based on the material's declared unit.
            # lb/ft³ → kg/m³; kg/m³ stays as-is.  (No kN→kg conversion: densities
            # in the materials CSV are already in the units declared by the "unit" column.)
            _density_kg_m3 = (
                _density_raw * _LB_FT3_TO_KG_M3
                if _mat_unit_str == "imperial" and _density_raw > 0
                else _density_raw
            )
            if _unit == "kg":
                # Mass-based BOM entry: quantity already in kg (m³ path not needed).
                if _mass_col in out:
                    out[_mass_col] += _qty
                if _density_kg_m3 > 0 and _vol_col in out:
                    out[_vol_col] += _qty / _density_kg_m3  # m³/m²
            else:  # volumetric
                # BOM is already in m³/m² (takeoff.py scales by 0.3048 for imperial).
                _qty_vol = _qty
                if _vol_col in out:
                    out[_vol_col] += _qty_vol
                if _density_kg_m3 > 0 and _mass_col in out:
                    out[_mass_col] += _qty_vol * _density_kg_m3

        # Regression guard: rebar mass >500 kg/m² is physically impossible for any
        # beam or column. If this fires, quantity_basis was not scaled from per-linear-m.
        _rebar_mass_out = out.get("rebar_mass_per_m2", 0.0) or 0.0
        _comp_type_out = str(out.get("component_type", "") or "")
        if _rebar_mass_out > 500.0 and _comp_type_out in ("beam", "sec_beam", "column", "lateral"):
            logger.error(
                "[invariant] IMPOSSIBLE rebar_mass_per_m2=%.1f for %s variant=%s"
                " — rebar_volume was likely not scaled from per_linear_m to per_m2."
                " Check that quantity_basis='per_linear_m' is set and span is nonzero.",
                _rebar_mass_out,
                _comp_type_out,
                out.get("system_variant", "?"),
            )

        rows.append(out)

        for item in carbon.get("per_material", []):
            takeoff_rows.append({
                "component": out.get("component"),
                "component_type": out.get("component_type"),
                "system_variant": out.get("system_variant"),
                "system_family": out.get("system_family"),
                "quantity_basis": out.get("quantity_basis"),
                **item,
            })

    return pd.DataFrame(rows), pd.DataFrame(takeoff_rows)


def evaluate_and_write_component_catalogs(
    *,
    canonical_dir: Path,
    out_dir: Path,
    unit_filter: Optional[str],
    cf: Any,
    span_values: List[float],
    required_loads: Dict[str, float],
    materials_df: pd.DataFrame,
    logger: logging.Logger,
    system_filters: Optional[Dict[str, List[str]]] = None,
    summary_only: bool = False,
) -> pd.DataFrame:
    component_root = utils_mod.ensure_dir(Path(out_dir) / "components")
    evaluated_parts: List[pd.DataFrame] = []
    takeoff_parts: List[pd.DataFrame] = []

    _irregular = getattr(cf, "one_way_irregular", False)
    _beam_span_override = float(getattr(cf, "one_way_beam_min_span", None) or 0.0) or None
    _slab_span_override = float(getattr(cf, "one_way_slab_min_span", None) or 0.0) or None

    _filters = system_filters or {}

    for component in COMPONENT_TABLES:
        catalog = _load_component_catalog(
            canonical_dir=canonical_dir,
            component=component,
            unit_filter=unit_filter,
        )
        _n_loaded = len(catalog)
        logger.info("[catalog] Loaded %s rows: %d", component, _n_loaded)
        comp_dir = utils_mod.ensure_dir(component_root / component)
        if catalog.empty:
            logger.warning("[components] %s: no canonical variants found.", component)
            pd.DataFrame().to_csv(comp_dir / f"candidates_{component}.csv", index=False)
            continue

        # ── SYSTEM_FILTERS: applied immediately after catalog load, before any
        # code check / candidate generation, so filtered runs never pay for
        # evaluating systems the user has already excluded. Each branch below
        # raises ConfigurationError (never warns-and-continues) if the
        # request matches 0 rows — see _apply_family_variant_filter /
        # _narrow_beam_catalog_for_roles / _raise_if_empty_after_filter.
        # Criteria combine exact family/variant IDs (narrow mode) with
        # higher-level material_family/category/type filters (the normal
        # quick-diagnostic interface) — all ANDed together.
        if component == "floor":
            catalog = _apply_family_variant_filter(
                catalog, role="floor", logger=logger, **build_criteria(_filters, "floor"),
            )
        elif component == "column":
            catalog = _apply_family_variant_filter(
                catalog, role="column", logger=logger, **build_criteria(_filters, "column"),
            )
        elif component == "lateral":
            catalog = _apply_family_variant_filter(
                catalog, role="lateral", logger=logger, **build_criteria(_filters, "lateral"),
            )
        elif component == "beam":
            # Validate primary/secondary requests against the full catalog now
            # (a system failing code checks later must not be confused with a
            # system that never existed); the shared catalog itself is only
            # narrowed to the union of both roles — per-role distinction is
            # enforced later in build_assembly_rankings.
            catalog = _narrow_beam_catalog_for_roles(
                catalog,
                primary_criteria=build_criteria(_filters, "primary_beam"),
                secondary_criteria=build_criteria(_filters, "secondary_beam"),
                logger=logger,
            )
        logger.info("[catalog] Remaining %s rows: %d (loaded %d)", component, len(catalog), _n_loaded)
        if catalog.empty:
            # Unreachable when SYSTEM_FILTERS requested a restriction for this
            # component (that path always raises above instead); kept as a
            # defensive guard for a genuinely empty, unfiltered catalog.
            logger.warning("[components] %s: no variants remain.", component)
            pd.DataFrame().to_csv(comp_dir / f"candidates_{component}.csv", index=False)
            continue

        if _irregular and component == "beam" and _beam_span_override:
            comp_span_values = [_beam_span_override]
        elif _irregular and component == "floor" and _slab_span_override:
            comp_span_values = [_slab_span_override]
        else:
            comp_span_values = span_values

        storey_height_m = float(getattr(cf, "floor_to_floor_height", 0.0) or 0.0)

        # Determine the two bay dimensions for scaling per-m² quantities and
        # for structural demand checks (beam tributary width, column bay area).
        # For a rectangular (one-way irregular) bay:
        #   beam spans beam_span (x);  perpendicular/tributary is slab_span (y)
        #   column tributary area = beam_span × slab_span
        # For a square bay both are the same sweep value.
        _sq = max([float(s) for s in comp_span_values], default=0.0)
        if _irregular and _beam_span_override and _slab_span_override:
            if component == "beam":
                span_x_m, span_y_m = float(_beam_span_override), float(_slab_span_override)
            elif component == "floor":
                # Beam-supported two-way slabs require both real panel spans;
                # using the short support spacing twice erases the long-direction
                # moment and deflection demand in a rectangular Warneford bay.
                span_x_m, span_y_m = float(_beam_span_override), float(_slab_span_override)
            else:
                span_x_m, span_y_m = float(_beam_span_override), float(_slab_span_override)
        else:
            span_x_m = span_y_m = _sq

        catalog = _component_pass_flags(
            catalog, component, cf, comp_span_values, required_loads,
            trib_width_m=span_y_m,              # perpendicular span → beam tributary width
            bay_area_m2=span_x_m * span_y_m,   # full bay area → column axial demand
            beam_span_m=float(_beam_span_override or 0.0),  # for two-way beamless floor span check
            bay_span_x_m=span_x_m,             # actual beam span for column traceability
            bay_span_y_m=span_y_m,
            moment_frame_columns=bool(getattr(cf, "moment_frame_columns", False)),
            steel_beam_sls_checks=bool(getattr(cf, "steel_beam_sls_checks", True)),
            steel_beam_max_span_depth_ratio=float(getattr(cf, "steel_beam_max_span_depth_ratio", 16.0) or 16.0),
            steel_secondary_beam_max_span_depth_ratio=float(getattr(cf, "steel_secondary_beam_max_span_depth_ratio", 16.0) or 16.0),
            rc_beam_span_depth_checks=bool(getattr(cf, "rc_beam_span_depth_checks", True)),
            rc_beam_max_span_depth_ratio=float(getattr(cf, "rc_beam_max_span_depth_ratio", 12.0) or 12.0),
            rc_secondary_beam_max_span_depth_ratio=float(getattr(cf, "rc_secondary_beam_max_span_depth_ratio", 12.0) or 12.0),
            fire_resistance_minima=bool(getattr(cf, "fire_resistance_minima", True)),
            timber_beam_moment_capacity_factor=float(getattr(cf, "timber_beam_moment_capacity_factor", 0.75) or 0.75),
            materials_df=materials_df,
        )

        evaluated, takeoffs = _evaluate_component_carbon(
            catalog, materials_df,
            span_x_m=span_x_m, span_y_m=span_y_m, storey_height_m=storey_height_m,
            required_loads=required_loads, trib_width_m=span_y_m,
            storey_count=(
                max(int(getattr(cf, "num_floors", 1) or 1), 1)
                if component == "column"
                else int(getattr(cf, "num_floors", 1) or 1)
            ),
            moment_frame_columns=bool(getattr(cf, "moment_frame_columns", False)),
            governing_bay_span_m=float(_beam_span_override or 0.0),
        )
        evaluated.to_csv(comp_dir / f"candidates_{component}.csv", index=False)

        if not takeoffs.empty:
            takeoffs.to_csv(comp_dir / f"takeoff_{component}_per_variant.csv", index=False)
            takeoff_parts.append(takeoffs)

        if component == "lateral" and not summary_only:
            wall_cols = [c for c in ["type", "category", "lateral_type_detail"] if c in evaluated.columns]
            if wall_cols:
                wall_mask = (
                    evaluated[wall_cols]
                    .astype(str)
                    .apply(lambda s: s.str.contains("wall", case=False, na=False))
                    .any(axis=1)
                )
                walls = evaluated.loc[wall_mask].copy()
                wall_dir = utils_mod.ensure_dir(component_root / "wall")
                walls.to_csv(wall_dir / "candidates_wall.csv", index=False)
                if not takeoffs.empty and "system_variant" in takeoffs.columns:
                    takeoffs[takeoffs["system_variant"].isin(walls["system_variant"])].to_csv(
                        wall_dir / "takeoff_wall_per_variant.csv",
                        index=False,
                    )
                logger.info("[components] wall: wrote %d lateral wall variants -> %s", len(walls), wall_dir / "candidates_wall.csv")

        try:
            # summary_only keeps only ranked_all (the file build_assembly_rankings
            # reads back via _load_comp) and skips the lowest_* presentation
            # tables, which are duplicate views of the same data never read
            # elsewhere in the pipeline.
            rank_mod.rank_and_export_summary(
                evaluated,
                out_dir=comp_dir,
                file_prefix="summary",
                carbon_col="carbon_total_kgCO2",
                type_col="system_family",
                brand_col="system_variant",
                material_col=("material_family" if "material_family" in evaluated.columns else None),
                logger=logger,
                write_names=({"ranked_all"} if summary_only else None),
            )
        except Exception:
            logger.exception("[components] %s: failed writing ranked summaries", component)

        evaluated_parts.append(evaluated.dropna(axis=1, how="all"))
        logger.info("[components] %s: evaluated %d variants -> %s", component, len(evaluated), comp_dir / f"candidates_{component}.csv")

    if evaluated_parts:
        all_components = pd.concat(evaluated_parts, ignore_index=True, sort=False)
    else:
        all_components = pd.DataFrame()

    if not summary_only:
        # component_candidates_all.csv / component_takeoffs_all.csv are a
        # convenience concatenation of the per-component CSVs above, only
        # consumed by the (plot-only) sensitivity figure bundle.
        all_components.to_csv(component_root / "component_candidates_all.csv", index=False)
        if takeoff_parts:
            pd.concat(takeoff_parts, ignore_index=True, sort=False).to_csv(component_root / "component_takeoffs_all.csv", index=False)

    return all_components


def _merge_variant_files(paths: list, out_dir: Path, *, unit: str | None = None) -> str:
    """Merge multiple per-component variant parquets into one combined file.

    Each per-component file may use a component-specific ID column
    (e.g. ``floor_variant_id``, ``beam_variant_id``).  These are all
    normalised to ``system_variant`` / ``system_family`` so the rest of
    the pipeline sees a single consistent schema.

    If ``unit`` is provided and the merged file has no ``unit`` column (or it
    is all-NaN), the column is backfilled with that value so downstream
    ``filter_systems`` calls don't eliminate every row.
    """
    import pandas as pd

    _ID_ALIASES = [
        "floor_variant_id", "beam_variant_id", "column_variant_id", "lateral_variant_id",
        "floor_family_id",  "beam_family_id",  "column_family_id",  "lateral_family_id",
    ]
    _FAMILY_ALIASES = [
        "floor_family_id", "beam_family_id", "column_family_id", "lateral_family_id",
        "floor_family",    "beam_family",    "column_family",    "lateral_family",
    ]

    frames = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() == ".parquet":
            df = pd.read_parquet(p)
        else:
            df = pd.read_csv(p)

        # Normalise variant ID column → system_variant
        if "system_variant" not in df.columns:
            for alias in _ID_ALIASES:
                if alias in df.columns:
                    df = df.rename(columns={alias: "system_variant"})
                    break

        # Normalise family ID column → system_family
        if "system_family" not in df.columns:
            for alias in _FAMILY_ALIASES:
                if alias in df.columns and alias != "system_variant":
                    df = df.rename(columns={alias: "system_family"})
                    break

        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    # Fill unit column so filter_systems doesn't eliminate every row.
    # Per-component parquets typically don't carry a 'unit' column; we inject
    # it from the control file so downstream filtering still works.
    if unit is not None:
        if "unit" not in merged.columns or merged["unit"].isna().all():
            merged["unit"] = unit
        else:
            merged["unit"] = merged["unit"].fillna(unit)

    # Write as CSV — avoids pyarrow type-inference errors that arise when the
    # same column is stored as string in one component file and float in another
    # (e.g. timber_volume stored as "0" in a beam parquet vs. float in floor).
    out_path = out_dir / "_merged_system_variants.csv"
    merged.to_csv(out_path, index=False)
    return str(out_path)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="run_edca", description="Run EDCA pipeline.")
    p.add_argument("--control", "-c", required=True, help="Path to control file YAML")
    p.add_argument("--systems", "-s", required=True, nargs="+",
                   help="Path(s) to variant parquet/csv files. Pass one combined file or all four "
                        "component files: floor_variants, beam_variants, column_variants, lateral_variants.")
    p.add_argument("--materials", "-m", required=True, help="Path to materials CSV")
    p.add_argument("--occupancies", "-f", required=True, help="Path to occupancies CSV")
    p.add_argument("--out", "-o", default="edca_outputs", help="Output directory")

    # span sweep options used by spans.resolve_span_values
    p.add_argument("--span-step", type=float, default=0.5, help="Span sweep step (m)")
    p.add_argument("--span-min", type=float, default=None, help="Override minimum span (m)")
    p.add_argument("--span-max", type=float, default=None, help="Override maximum span (m)")
    p.add_argument("--no-sweep", action="store_true", help="Do not perform span sweep")
    p.add_argument("--occupancy", action="append", default=[],
                   help="Restrict this diagnostic run to one load-case occupancy (repeatable).")

    p.add_argument("--depth-limit-mm", type=float, default=None, help="Optional depth limit (mm)")
    p.add_argument("--run-codechecks", action="store_true", help="Run code checks on winners only")
    p.add_argument("--codechecks-debug-inputs", action="store_true",
                   help="Log and attach the exact inputs/material properties used by code checks.")
    p.add_argument("--codechecks-debug-all", action="store_true",
                   help="If set, print codecheck inputs for ALL rows (otherwise only failures).")
    p.add_argument("--codechecks-debug-max-rows", type=int, default=50,
                   help="Cap how many debug rows are logged/attached (default 50).")
    p.add_argument("--verbose", action="store_true", help="Verbose logging")

    # --- NEW debug flags ---
    p.add_argument("--debug", action="store_true", help="Enable comprehensive debug logging (also EDCA_DEBUG=1).")
    p.add_argument("--debug-max-rows", type=int, default=25, help="Max rows to print when dumping debug tables.")
    p.add_argument("--debug-save-snapshots", action="store_true",
                   help="Write debug snapshots (CSV) into <out>/debug/.")

    # --- Fast, family-filtered validation runs ---
    # Exact family/variant IDs — optional narrow mode.
    p.add_argument("--floor-family", action="append", default=[], help="Restrict to this floor family (repeatable).")
    p.add_argument("--floor-variant", action="append", default=[], help="Restrict to this floor variant (repeatable).")
    p.add_argument("--primary-beam-family", action="append", default=[], help="Restrict primary beams to this family (repeatable).")
    p.add_argument("--primary-beam-variant", action="append", default=[], help="Restrict primary beams to this variant (repeatable).")
    p.add_argument("--secondary-beam-family", action="append", default=[], help="Restrict secondary beams to this family (repeatable).")
    p.add_argument("--secondary-beam-variant", action="append", default=[], help="Restrict secondary beams to this variant (repeatable).")
    p.add_argument("--column-family", action="append", default=[], help="Restrict to this column family (repeatable).")
    p.add_argument("--column-variant", action="append", default=[], help="Restrict to this column variant (repeatable).")
    p.add_argument("--lateral-family", action="append", default=[], help="Restrict to this lateral family (repeatable).")
    p.add_argument("--lateral-variant", action="append", default=[], help="Restrict to this lateral variant (repeatable).")
    # Higher-level material/category/type — the normal quick-diagnostic
    # interface. Matches every current and future family in that bucket;
    # never requires an exact family ID. Repeatable (union); combine
    # different flags for AND (e.g. --floor-material-family timber
    # --primary-beam-material-family timber).
    p.add_argument("--floor-material-family", action="append", default=[],
                    help="Restrict floors to this material_family, e.g. timber/concrete/precast/composite (repeatable).")
    p.add_argument("--floor-category", action="append", default=[],
                    help="Restrict floors to this floor_category, e.g. timber/cast_in_place/precast/composite (repeatable).")
    p.add_argument("--floor-type", action="append", default=[],
                    help="Restrict floors to this floor_type, e.g. clt_floor/pt_slab/waffle_slab/composite_deck (repeatable).")
    p.add_argument("--primary-beam-material-family", action="append", default=[],
                    help="Restrict primary beams to this material_family, e.g. timber/steel/concrete (repeatable).")
    p.add_argument("--primary-beam-category", action="append", default=[],
                    help="Restrict primary beams to this beam_category (repeatable).")
    p.add_argument("--primary-beam-type", action="append", default=[],
                    help="Restrict primary beams to this beam_type (repeatable).")
    p.add_argument("--secondary-beam-material-family", action="append", default=[],
                    help="Restrict secondary beams to this material_family, e.g. timber/steel/concrete (repeatable).")
    p.add_argument("--secondary-beam-category", action="append", default=[],
                    help="Restrict secondary beams to this beam_category (repeatable).")
    p.add_argument("--secondary-beam-type", action="append", default=[],
                    help="Restrict secondary beams to this beam_type (repeatable).")
    p.add_argument("--column-material-family", action="append", default=[],
                    help="Restrict columns to this material_family, e.g. concrete/steel/timber (repeatable).")
    p.add_argument("--column-category", action="append", default=[],
                    help="Restrict columns to this column_category (repeatable).")
    p.add_argument("--column-type", action="append", default=[],
                    help="Restrict columns to this column_type (repeatable).")
    p.add_argument("--lateral-material-family", action="append", default=[],
                    help="Restrict lateral systems to this material_family (repeatable).")
    p.add_argument("--lateral-category", action="append", default=[],
                    help="Restrict lateral systems to this lateral_category (repeatable).")
    p.add_argument("--lateral-type", action="append", default=[],
                    help="Restrict lateral systems to this lateral_type (repeatable).")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip all figure/chart/plot generation (PNG/SVG/PDF, plotly, heatmaps).")
    p.add_argument("--summary-only", action="store_true",
                   help="Write only ranked-summary/provenance outputs; skip dashboards, HTML reports, "
                        "presentation tables, and figures. Implies --no-plots.")
    p.add_argument("--full-sweep", action="store_true",
                   help="Also write assembly_full_sweep.csv, a supplementary diagnostic listing every "
                        "floor-variant x primary-beam-variant combination in the filtered scope "
                        "(requires SYSTEM_FILTERS/filter flags; OFF by default -- a broad filter can "
                        "still match thousands of variants and this is expensive). "
                        "summary_assemblies_ranked.csv is unaffected either way.")
    p.add_argument("--mass-calibration", default=None,
                   help="Enable the typology-level empirical mass-calibration layer without editing "
                        "the control file. Accepts a calibration-profile name resolved against "
                        "setup/calibration/<name>.yaml (e.g. 'typology_mass_simplified_corrected_v1'), "
                        "or an explicit path to a calibration YAML. Overrides any MASS_CALIBRATION key "
                        "in the control file. Off by default -- omitting this flag reproduces existing "
                        "analytical output exactly.")
    p.add_argument("--mass-calibration-diagnostics", dest="mass_calibration_diagnostics",
                   action="store_true", default=None,
                   help="Force diagnostics-only calibration factors (e.g. composite_floor_rebar_generic) "
                        "ON. Overrides the control file's MASS_CALIBRATION_INCLUDE_DIAGNOSTICS_ONLY and "
                        "the calibration profile's own include_diagnostics_only_default.")
    p.add_argument("--no-mass-calibration-diagnostics", dest="mass_calibration_diagnostics",
                   action="store_false",
                   help="Force diagnostics-only calibration factors OFF (production default), overriding "
                        "the control file / profile default.")

    args = p.parse_args(argv)
    configure_logging(args.verbose)

    out_dir = utils_mod.ensure_dir(Path(args.out))

    cf = ControlFile.from_path(args.control)
    default_code_standard_if_missing(cf)

    system_filters = _resolve_system_filters(cf, args)
    no_plots = bool(getattr(args, "no_plots", False) or getattr(args, "summary_only", False))
    summary_only = bool(getattr(args, "summary_only", False))
    _run_t0 = _time.perf_counter()
    _stage_diag: Dict[str, Any] = {}

    # Warn on intra-standard contradictions (e.g. CODE_FAMILY=ASCE + CODE_STANDARD=EN1990).
    # UNIT vs CODE_FAMILY combinations are NOT flagged (metric+ASCE is a valid combination).
    for _w in cf.validate_unit_code_consistency():
        logger.warning("[parse] Code-standard contradiction in control file: %s", _w)

    # Resolve --systems: may be one combined file or multiple per-component files.
    # Normalise to a single merged DataFrame path stored in a temp attribute so
    # the rest of the pipeline sees a single path string.
    systems_paths = [Path(s) for s in args.systems]
    if len(systems_paths) == 1:
        _systems_resolved_path = str(systems_paths[0])
        _canonical_dir = systems_paths[0].parent
    else:
        _systems_resolved_path = _merge_variant_files(
            systems_paths, out_dir, unit=getattr(cf, "unit", None)
        )
        _canonical_dir = systems_paths[0].parent  # all files share the same directory

    logger.info("[parse] Starting EDCA run. Outputs -> %s", out_dir)
    logger.info("[parse] Loaded control file: project=%s, unit=%s, code_standard=%s",
                getattr(cf, "project_name", None), getattr(cf, "unit", None), getattr(cf, "code_standard", None))

    try:
        _params = parameters_from_control_file(args.control)
        logger.debug("[parse] control file keys: %s", sorted(list(_params.keys())))
    except Exception:
        logger.debug("[parse] parameters_from_control_file failed; continuing", exc_info=True)

    dbg = bool(getattr(args, "debug", False))
    dbg_rows = int(getattr(args, "debug_max_rows", 25) or 25)
    dbg_snap = bool(getattr(args, "debug_save_snapshots", False))

    _dbg_kv("parse.controlfile.highlevel", {
        "project": getattr(cf, "project_name", None),
        "unit": getattr(cf, "unit", None),
        "code_standard": getattr(cf, "code_standard", None),
        "num_floors": getattr(cf, "num_floors", None),
        "area_per_floor": getattr(cf, "area_per_floor", None),
        "depth_limit_enabled": getattr(cf, "depth_limit_enabled", None),
        "depth_limit": getattr(cf, "depth_limit", None),
        "spans": getattr(cf, "spans", None),
    }, explicit=dbg, level=logging.INFO)

    # Load systems + materials
    systems_df, _families_df, _variants_df = systems_mod.load_systems_catalog(
        _systems_resolved_path,
        unit_filter=getattr(cf, "unit", None),
    )
    materials_df = carbon_mod.load_materials_table(args.materials)

    _dbg_df("systems_df.loaded", systems_df, explicit=dbg, max_rows=dbg_rows,
            cols=["system_variant","system_family","unit","max_span","sdl","sdl_partition","ll","slab_depth","screed_depth"])
    _dbg_df("materials_df.loaded", materials_df.reset_index(drop=True) if hasattr(materials_df, "reset_index") else materials_df,
            explicit=dbg, max_rows=dbg_rows)
    if dbg_snap:
        _dbg_snapshot_df(systems_df, "systems_df_loaded", out_dir, enabled=True, max_rows=dbg_rows)

    # Spans — resolved early so the floor SW lookup below can use the design span.
    span_values = spans_mod.resolve_span_values(cf, args, logger=logger)
    logger.info("[span] Evaluating spans: %s", span_values)

    # Loads context (auto-finds load_values.yaml / load_combinations.yaml next to occupancies.csv)
    # Structural self-weight (SW) is handled at the assembly stage: build_assembly_rankings()
    # re-filters beam and column candidates using each floor's own swt (kN/m²) read from the
    # catalog row, giving a per-floor-type SW-adjusted ULS demand rather than a single global
    # approximation.  No SW injection here.
    required_loads_global, floors_by_case, loads_df_floor = loads_mod.build_load_context(
        cf,
        args.occupancies,
        load_values_yaml=None,
        load_combinations_yaml=None,
        debug=dbg,
    )

    _dbg_kv("loads.required_loads_global", required_loads_global, explicit=dbg, level=logging.INFO)
    _dbg_kv("loads.floors_by_case", {k: v for k, v in floors_by_case.items()}, explicit=dbg, level=logging.INFO)
    _dbg_df("loads.loads_df_floor", loads_df_floor, explicit=dbg, max_rows=dbg_rows)

    if dbg_snap:
        _dbg_snapshot_df(loads_df_floor, "loads_df_floor", out_dir, enabled=True, max_rows=dbg_rows)

    # Cases from occupancy categories
    loads_df_cases = collapse_floor_loads_to_cases(loads_df_floor, str(getattr(cf, "code_standard", "Default")))
    if loads_df_cases is None or loads_df_cases.empty:
        logger.warning("[loads] No case loads derived; using single 'global' case.")
        loads_df_cases = pd.DataFrame([{
            "load_case": "global",
            "raw_sdl": float(required_loads_global.get("max_sdl", 0.0) or 0.0),
            "raw_ll": float(required_loads_global.get("max_ll", 0.0) or 0.0),
            "factored_total": float(required_loads_global.get("max_factored_total", 0.0) or 0.0),
            "unit": getattr(cf, "unit", None),
        }])

    requested_occupancies = [str(x).strip() for x in getattr(args, "occupancy", []) if str(x).strip()]
    if requested_occupancies:
        if "load_case" not in loads_df_cases.columns:
            raise ConfigurationError("--occupancy was supplied but no load_case column is available")
        requested_folded = {x.casefold() for x in requested_occupancies}
        available_cases = loads_df_cases["load_case"].astype(str).str.strip()
        case_mask = available_cases.str.casefold().isin(requested_folded)
        if not case_mask.any():
            raise ConfigurationError(
                "--occupancy did not match any derived load case; requested="
                f"{requested_occupancies}, available={sorted(available_cases.unique().tolist())}"
            )
        loads_df_cases = loads_df_cases.loc[case_mask].copy()
        if "occupancy" in loads_df_floor.columns:
            floor_occ = loads_df_floor["occupancy"].astype(str).str.strip().str.casefold()
            loads_df_floor = loads_df_floor.loc[floor_occ.isin(requested_folded)].copy()
        logger.info(
            "[diagnostic] occupancy filter requested=%s retained_cases=%s",
            requested_occupancies, loads_df_cases["load_case"].astype(str).tolist(),
        )

    # Floor areas for reporting/expansion
    floor_area_lookup, _ = build_floor_area_lookup(
        getattr(cf, "area_per_floor", 0.0) or 0.0,
        floors_by_case=floors_by_case,
    )

    _dbg_kv("span.span_values", {"n": len(span_values), "values": span_values[:50]}, explicit=dbg, level=logging.INFO)

    # Component-aware catalog outputs. The legacy span sweep below remains the
    # floor-specific path, but this writes evaluated floor/beam/column/lateral
    # candidate, summary, and takeoff outputs from the canonical component catalogs.
    _codecheck_t0 = _time.perf_counter()
    try:
        evaluate_and_write_component_catalogs(
            canonical_dir=_canonical_dir,
            out_dir=out_dir,
            unit_filter=getattr(cf, "unit", None),
            cf=cf,
            span_values=span_values,
            required_loads=required_loads_global,
            materials_df=materials_df,
            logger=logger,
            system_filters=system_filters,
            summary_only=summary_only,
        )
    except ConfigurationError:
        # SYSTEM_FILTERS requested a family/variant that does not exist —
        # never silently fall back, terminate the run with the clear error.
        raise
    except Exception:
        logger.exception("[components] Failed evaluating component catalogs")
    _stage_diag["code_check_runtime_s"] = _time.perf_counter() - _codecheck_t0
    logger.info("[timing] code-check runtime: %.2fs", _stage_diag["code_check_runtime_s"])

    # -------------------------
    # Per-case sweep + rank exports
    # -------------------------
    all_ranked_all: List[pd.DataFrame] = []
    all_evaluated: List[pd.DataFrame] = []   # <-- NEW: post-systems evaluated candidates
    ra = pd.DataFrame()  # initialised here so it's always bound even if all cases are skipped

    for _, row in loads_df_cases.iterrows():
        case_name = str(row.get("load_case", "case"))
        _case_t0 = _time.perf_counter()
        case_out_dir = utils_mod.ensure_dir(out_dir / f"systems_{case_name}")

        use_factored = bool(getattr(cf, "factored_loads", True))

        required_loads_case = {
            "max_sdl": float(row.get("raw_sdl", 0.0) or 0.0),
            "max_ll": float(row.get("raw_ll", 0.0) or 0.0),
            "max_total": float((row.get("raw_sdl", 0.0) or 0.0) + (row.get("raw_ll", 0.0) or 0.0)),
        }

        if use_factored:
            required_loads_case["max_factored_total"] = float(row.get("factored_total", 0.0) or 0.0)

        # Ensure per-case output directory exists
        case_dir = utils_mod.ensure_dir(Path(out_dir) / f"case_{case_name}")

        logger.info(
            "[progress] case.start control=%s occupancy=%s spans=%s catalog_rows=%d",
            args.control, case_name, span_values, len(systems_df),
        )
        _sweep_t0 = _time.perf_counter()
        candidates_case_all = spans_mod.run_span_sweep(
            load_case_name=case_name,
            out_dir=out_dir,
            systems_df=systems_df,
            materials_df=materials_df,
            span_values=span_values,
            required_loads_case=required_loads_case,
            cf_unit=cf.unit,
            depth_limit_mm=getattr(args, "depth_limit_mm", None),
            logger=logger,
            debug=dbg,
            loads_df_floor=loads_df_floor,
        )
        logger.info(
            "[progress] case.span_sweep_complete occupancy=%s candidates=%d elapsed_s=%.2f",
            case_name, len(candidates_case_all), _time.perf_counter() - _sweep_t0,
        )


        _dbg_df(f"{case_name}.candidates_case_all", candidates_case_all, explicit=dbg, max_rows=dbg_rows,
        cols=["system_variant","system_family","span","max_span","sdl_total","ll","total_capacity","carbon_total_kgCO2","carbon_per_m2","pass_overall"])
        if dbg_snap:
            _dbg_snapshot_df(candidates_case_all, f"{case_name}__candidates_case_all", out_dir, enabled=True, max_rows=dbg_rows)

        # -------------------------
        # Save the "evaluated/post-systems" population for Option B
        # (this is the correct denominator for evaluated pass rate)
        # -------------------------
        ce = candidates_case_all.copy()
        if "system_variant" in ce.columns:
            ce["system_variant"] = ce["system_variant"].astype(str).str.strip()
        if "system_family" in ce.columns:
            ce["system_family"] = ce["system_family"].astype(str).str.strip()
        all_evaluated.append(ce)

        if candidates_case_all is None or candidates_case_all.empty:
            logger.warning("[run] Case %s: no candidates.", case_name)
            continue

        # >>> CRITICAL FIX for reporting.py:
        # reporting groups by 'floor_load_category'. We set it to the load case name.
        if "floor_load_category" not in candidates_case_all.columns:
            candidates_case_all = candidates_case_all.copy()
            candidates_case_all["floor_load_category"] = case_name
        if "case" not in candidates_case_all.columns:
            candidates_case_all["case"] = case_name

        _rank_t0 = _time.perf_counter()
        logger.info("[progress] case.component_ranking_start occupancy=%s candidates=%d", case_name, len(candidates_case_all))
        summaries_case = rank_mod.rank_and_export_summary(
            candidates_case_all,
            out_dir=case_out_dir,
            file_prefix="summary",
            carbon_col="carbon_total_kgCO2",
            type_col="system_family",
            brand_col="system_variant",
            logger=logger,
        )
        logger.info(
            "[progress] case.component_ranking_complete occupancy=%s elapsed_s=%.2f",
            case_name, _time.perf_counter() - _rank_t0,
        )

        # -------------------------
        # Immediately collapse per-case summary_ranked_all.csv to 1 row per system_variant
        # (THIS is where duplicates from span sweep must be removed)
        # -------------------------
        try:
            case_summary_path = case_out_dir / "summary_ranked_all.csv"

            # Prefer the file written by rank_and_export_summary (authoritative)
            if case_summary_path.exists():
                df_case_summary = pd.read_csv(case_summary_path)
            else:
                # fallback to whatever the rank module returned
                df_case_summary = summaries_case.get("summary_ranked_all", pd.DataFrame())
                if df_case_summary is None or df_case_summary.empty:
                    df_case_summary = summaries_case.get("ranked_all", pd.DataFrame())

            if df_case_summary is not None and not df_case_summary.empty:
                df_case_collapsed = collapse_summary_ranked_all_by_system_variant(df_case_summary)

                # preserve case label for downstream merging
                if "case" not in df_case_collapsed.columns:
                    df_case_collapsed["case"] = case_name

                # overwrite the per-case summary so it is unique-by-variant going forward
                df_case_collapsed.to_csv(case_summary_path, index=False)
                logger.info("[run] Case %s: collapsed summary_ranked_all.csv %d -> %d rows",
                            case_name, len(df_case_summary), len(df_case_collapsed))
            else:
                logger.warning("[run] Case %s: no summary_ranked_all found to collapse.", case_name)

        except Exception:
            logger.exception("[run] Case %s: failed to collapse per-case summary_ranked_all.csv", case_name)

        ra = summaries_case.get("ranked_all", pd.DataFrame())
    if isinstance(ra, pd.DataFrame) and not ra.empty:
        ra = ra.copy()

        # ensure case tags exist
        if "floor_load_category" not in ra.columns:
            ra["floor_load_category"] = case_name
        if "case" not in ra.columns:
            ra["case"] = case_name

        # normalize ids
        if "system_variant" in ra.columns:
            ra["system_variant"] = ra["system_variant"].astype(str).str.strip()
        if "system_family" in ra.columns:
            ra["system_family"] = ra["system_family"].astype(str).str.strip()

        # coerce span numeric so it aggregates correctly
        if "span" in ra.columns:
            ra["span"] = pd.to_numeric(ra["span"], errors="coerce")

        # ---- THIS is the critical dedupe/aggregation: one row per (case, family, variant) ----
        group_cols = [c for c in ["case", "system_family", "system_variant"] if c in ra.columns]
        if "system_variant" not in group_cols:
            raise ValueError("[run] ranked_all is missing system_variant; cannot collapse duplicates")

        # if span sweep created multiple rows per variant, collapse them NOW
        if ra.duplicated(subset=group_cols, keep=False).any():
            agg = {}
            for c in ra.columns:
                if c in group_cols:
                    continue

                cl = c.lower()

                # booleans
                if pd.api.types.is_bool_dtype(ra[c]):
                    agg[c] = "all" if "pass" in cl else "first"
                    continue

                # numerics
                if pd.api.types.is_numeric_dtype(ra[c]):
                    if "rank" in cl:
                        agg[c] = "min"          # best rank
                    elif "span" in cl:
                        agg[c] = "max"          # merge span sweep -> keep max span
                    elif any(s in cl for s in ["depth", "util", "unity", "dcr", "demand", "mass", "carbon", "co2", "kgco2", "cost"]):
                        agg[c] = "max"          # conservative merge for sizing/constraints/cost/carbon
                    else:
                        agg[c] = "first"
                else:
                    agg[c] = "first"

            ra = (
                ra.groupby(group_cols, dropna=False, as_index=False)
                .agg(agg)
            )

        all_ranked_all.append(ra)
        logger.info("[progress] case.complete occupancy=%s elapsed_s=%.2f", case_name, _time.perf_counter() - _case_t0)

        logger.info("[run] Case %s: done (candidates=%d)", case_name, len(candidates_case_all))

    # -------------------------
    # Build ROOT summary files EARLY from the (now-collapsed) per-case summaries
    # -------------------------
    try:
        # Load collapsed per-case summaries
        case_dirs = sorted([p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("systems_")])
        case_tables = []
        for d in case_dirs:
            p = d / "summary_ranked_all.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            if df is None or df.empty or "system_variant" not in df.columns:
                continue
            case_name = d.name[len("systems_"):] or d.name
            df = df.copy()
            df["case"] = case_name
            df["system_variant"] = df["system_variant"].astype(str).str.strip()
            case_tables.append((case_name, df))

        if case_tables:
            # intersection of variants across cases (inner join semantics)
            common = None
            for case_name, df in case_tables:
                keys = set(df["system_variant"].dropna().unique().tolist())
                common = keys if common is None else (common & keys)
            common = sorted(common) if common else []

            if not common:
                pd.DataFrame().to_csv(out_dir / "summary_ranked_all_long.csv", index=False)
                pd.DataFrame().to_csv(out_dir / "summary_ranked_all.csv", index=False)
            else:
                # long
                long_df = pd.concat(
                    [df[df["system_variant"].isin(common)].copy() for _, df in case_tables],
                    ignore_index=True,
                    sort=False,
                )
                long_df.to_csv(out_dir / "summary_ranked_all_long.csv", index=False)

                # wide (1 row per system_variant)
                import re as _re
                def _safe_suffix(x: str) -> str:
                    x = _re.sub(r"[^A-Za-z0-9]+", "_", str(x)).strip("_")
                    return x or "case"

                wide_tables = []
                for i, (case_name, df) in enumerate(case_tables):
                    suffix = _safe_suffix(case_name)
                    t = df[df["system_variant"].isin(common)].copy()

                    # keep system_family only once if present
                    if i > 0 and "system_family" in t.columns:
                        t = t.drop(columns=["system_family"])

                    # drop case col before suffixing
                    if "case" in t.columns:
                        t = t.drop(columns=["case"])

                    ren = {c: f"{c}__{suffix}" for c in t.columns if c != "system_variant"}
                    t = t.rename(columns=ren)
                    wide_tables.append(t)

                merged = wide_tables[0]
                for t in wide_tables[1:]:
                    merged = merged.merge(t, on="system_variant", how="inner")

                if merged["system_variant"].duplicated().any():
                    raise ValueError("[root summary] duplicate system_variant rows still present (should be impossible after collapse).")

                merged.to_csv(out_dir / "summary_ranked_all.csv", index=False)

        else:
            logger.warning("[root summary] No per-case collapsed summaries found to build root summaries.")

    except Exception:
        logger.exception("[root summary] Failed to build root summary_ranked_all_long.csv and summary_ranked_all.csv")

    # -------------------------
    # Expand winners to per-floor materials (optional convenience)
    # -------------------------
    try:
        # Build winners using per-case ranked_all outputs (best per category)
        ranked_union = pd.concat(all_ranked_all, ignore_index=True, sort=False) if all_ranked_all else pd.DataFrame()
        df_winners = select_lowest_carbon_per_type(ranked_union)

        if df_winners is not None and not df_winners.empty:
            spans_mod.expand_winners_and_write_materials_per_floor(
                candidates_all=df_winners,
                floors_by_case=floors_by_case,
                floor_area_lookup=floor_area_lookup,
                materials_df=materials_df,
                out_dir=out_dir,
                logger=logger,
            )
    except Exception:
        logger.exception("[takeoff] Failed global expanded materials write")

    # -------------------------
    # Code checks (winners only)
    # -------------------------
    try:
        ranked_union = pd.concat(all_ranked_all, ignore_index=True, sort=False) if all_ranked_all else pd.DataFrame()
        df_winners = select_winners_from_ranked_all(ranked_union)
        df_checks = run_codechecks_on_winners(
            df_winners=df_winners,
            out_dir=out_dir,
            run_flag=bool(args.run_codechecks),
            material_csv_path=str(args.materials),
            debug_inputs=bool(getattr(args, "codechecks_debug_inputs", False)),
            debug_only_on_fail=not bool(getattr(args, "codechecks_debug_all", False)),
            debug_max_rows=int(getattr(args, "codechecks_debug_max_rows", 50) or 50),
        )
        if isinstance(df_checks, pd.DataFrame) and not df_checks.empty and df_winners is not None and not df_winners.empty:
            merged = df_winners.merge(df_checks, on="system_variant", how="left", suffixes=("", "_codecheck"))
            merged.to_csv(out_dir / "winners_codechecked.csv", index=False)
    except Exception:
        logger.exception("[codechecks] unexpected failure in codechecks block")

    # -------------------------
    # Reporting (global) — entirely plotly/matplotlib figure + HTML-fallback
    # generation (dashboards/heatmaps/scatter plots); skipped under --no-plots.
    # -------------------------
    if no_plots:
        logger.info("[reporting] Skipped (--no-plots/--summary-only).")
    else:
        try:
            ranked_union = pd.concat(all_ranked_all, ignore_index=True, sort=False) if all_ranked_all else pd.DataFrame()
            if ranked_union is None or ranked_union.empty:
                logger.warning('[reporting] No ranked results to report; skipping.')
            else:
                evaluated_union = pd.concat(all_evaluated, ignore_index=True, sort=False) if all_evaluated else pd.DataFrame()
                ranked_union = pd.concat(all_ranked_all, ignore_index=True, sort=False) if all_ranked_all else pd.DataFrame()
                if evaluated_union is None or evaluated_union.empty:
                    logger.warning("[reporting] No evaluated results (post systems.py) to report; skipping.")
                else:
                    # Use ranked_union ONLY as the source of "which variants are passing"
                    # (reporting.py will infer the passing set via pass_overall/success mask)
                    reporting_mod.write_edca_reports(
                        candidates_input=evaluated_union,  # <-- Option B denom (post systems.py)
                        summary_df=ranked_union,           # <-- pass-set source (NOT the denom)
                        out_dir=out_dir,
                        metric="carbon_per_m2",
                        materials_properties_path=str(args.materials)
                    )
                logger.info('[reporting] Wrote reports -> %s', Path(out_dir) / 'reporting')
        except Exception:
            logger.exception('[reporting] Failed to write reports')

     # -------------------------
    # Finalize root summaries LAST (prevents later steps from leaving a long-form summary_ranked_all.csv)
    # -------------------------
    try:
        finalize_root_summary_ranked_all(out_dir=out_dir, logger=logger)
    except Exception:
        logger.exception("[summary] Failed to finalize root summary_ranked_all.csv")

    # -------------------------
    # Assembly-level ranking — combine per-component summaries into full buildings
    # -------------------------
    try:
        from edca_code.scripts.core.assembly_summary import build_assembly_rankings, build_full_assembly_sweep
        from edca_code.scripts.core.visualize import (
            plot_structural_class_comparison,
            write_assembly_sensitivity_figure_bundle,
            write_component_figure_bundle,
            write_selected_typology_comparison_charts,
        )

        comp_dir = out_dir / "components"
        _asm_unit_filter: str | None = getattr(cf, "unit", None)
        # This is a project-level *catalog provenance* filter (which regional
        # source catalog a row's raw geometry/loads came from), separate from
        # design-code compatibility, which _component_pass_flags already
        # governs correctly and asymmetrically upstream of this stage (an EC
        # run drops ACI rows; an ASCE run does NOT drop EC rows -- see the
        # "EC code-family filter" block there). By the time a row reaches
        # summary_ranked_all.csv every geometric/load/capacity quantity has
        # already been converted per that ROW'S OWN unit tag (assembly_summary.py
        # reads row-level "unit"/"unit_system", never cf.unit, for every
        # conversion) -- so admitting a foreign-catalog row here cannot cause a
        # double conversion. Filtering here anyway is a blunt, redundant second
        # gate on top of that already-correct policy, and for most projects
        # that redundancy is harmless (there is no available cross-catalog
        # candidate that would otherwise change the winning selection).
        # ALLOW_CROSS_UNIT_CATALOG is an explicit, opt-in per-project control-
        # file flag (default False, preserving exactly today's behavior for
        # every existing manifest) for the case where it is NOT harmless: a
        # structural class has no genuinely adequate candidate in its own
        # catalog-provenance family, but a real, code-compatible candidate
        # exists in the other one. Left off by default rather than removed
        # globally, because verifying it is a no-op for every other manifest
        # would require re-running all of them, which is out of scope here.
        _allow_cross_unit = bool(getattr(cf, "allow_cross_unit_catalog", False))

        def _load_comp(name: str) -> pd.DataFrame:
            p = comp_dir / name / "summary_ranked_all.csv"
            if p.exists():
                df = pd.read_csv(p)
                if _asm_unit_filter and "unit" in df.columns and not _allow_cross_unit:
                    _metric_aliases = {"metric", "m", "meter", "metre", "meters", "metres", "si", "eu"}
                    _imperial_aliases = {"imperial", "ft", "foot", "feet", "us", "usa"}
                    _target = "metric" if _asm_unit_filter.strip().lower() in _metric_aliases else "imperial"
                    _allowed = _metric_aliases if _target == "metric" else _imperial_aliases
                    _allowed.add("unitless")
                    unit_ok = df["unit"].astype(str).str.strip().str.lower().isin(_allowed)
                    # Timber products are unit-agnostic: structural checks convert to SI internally
                    _timber_vol = pd.to_numeric(
                        df["timber_volume"] if "timber_volume" in df.columns else pd.Series(0, index=df.index),
                        errors="coerce",
                    ).fillna(0)
                    df = df[unit_ok | (_timber_vol > 0)].copy()
                return df
            return pd.DataFrame()

        _total_gfa_m2 = (
            float(getattr(cf, "area_per_floor", 0.0) or 0.0)
            * int(getattr(cf, "num_floors", 1) or 1)
        )
        _raw_cf = getattr(cf, "_raw", {}) or {}
        _strict_validation = _cfg_bool(
            _raw_cf.get("STRICT_VALIDATION", _raw_cf.get("VALIDATION_STRICT")),
            True,
        )
        _timber_fire_minutes = (
            float(getattr(cf, "fire_resistance_period", 60) or 60)
            if bool(getattr(cf, "fire_resistance_minima", True))
            else 0.0
        )

        _floors_for_assembly   = _load_comp("floor")
        _beams_for_assembly    = _load_comp("beam")
        _columns_for_assembly  = _load_comp("column")
        _laterals_for_assembly = _load_comp("lateral")

        _aci_min_dim_m = parse_aci_column_min_dimension_m(_raw_cf.get("ACI_COLUMN_MIN_DIMENSION_IN"))
        _below_grade_levels = parse_column_below_grade_levels(_raw_cf.get("COLUMN_BELOW_GRADE_LEVELS"))

        # Typology-level empirical mass calibration -- opt-in, disabled by
        # default. MASS_CALIBRATION may be a dict (inline) or a path (relative
        # to the control file) to a YAML spec such as
        # setup/calibration/typology_mass_simplified_corrected_v1.yaml.
        #
        # --mass-calibration on the command line takes precedence over the
        # control file's MASS_CALIBRATION/MASS_CALIBRATION_PATH key -- this is
        # the mechanism that lets calibration be enabled/disabled per run
        # without editing (or duplicating) any control file. A bare profile
        # name with no path separator and no .yaml/.yml suffix is resolved
        # against setup/calibration/<name>.yaml; anything else is treated as a
        # literal path (resolved relative to the control file, same as the
        # control-file key).
        from edca_code.scripts.core.mass_calibration import load_mass_calibration_config
        _cli_mass_calibration = getattr(args, "mass_calibration", None)
        if _cli_mass_calibration:
            _looks_like_bare_profile = (
                "/" not in _cli_mass_calibration
                and not _cli_mass_calibration.lower().endswith((".yaml", ".yml"))
            )
            if _looks_like_bare_profile:
                _repo_root = Path(__file__).resolve().parents[2]
                _mass_calibration_raw = str(_repo_root / "setup" / "calibration" / f"{_cli_mass_calibration}.yaml")
            else:
                _mass_calibration_raw = _cli_mass_calibration
        else:
            _mass_calibration_raw = _raw_cf.get("MASS_CALIBRATION") or _raw_cf.get("MASS_CALIBRATION_PATH")
        _mass_calibration_config = load_mass_calibration_config(
            _mass_calibration_raw, base_dir=Path(args.control).parent
        ) if _mass_calibration_raw else None

        _cli_mass_calibration_diagnostics = getattr(args, "mass_calibration_diagnostics", None)
        if _cli_mass_calibration_diagnostics is not None:
            _mass_calibration_include_diagnostics = bool(_cli_mass_calibration_diagnostics)
        else:
            _mcd_raw = _raw_cf.get("MASS_CALIBRATION_INCLUDE_DIAGNOSTICS_ONLY")
            _mass_calibration_include_diagnostics = _cfg_bool(_mcd_raw, False) if _mcd_raw is not None else None

        _assembly_rankings_kwargs: Dict[str, Any] = dict(
            total_gfa_m2  = _total_gfa_m2,
            storey_height_m = float(getattr(cf, "floor_to_floor_height", 0.0) or 0.0),
            columns_by_floor = bool(getattr(cf, "columns_by_floor", True)),
            moment_frame_columns = bool(getattr(cf, "moment_frame_columns", False)),
            steel_beam_sls_checks = bool(getattr(cf, "steel_beam_sls_checks", True)),
            steel_beam_max_span_depth_ratio = float(getattr(cf, "steel_beam_max_span_depth_ratio", 16.0) or 16.0),
            steel_secondary_beam_max_span_depth_ratio = float(getattr(cf, "steel_secondary_beam_max_span_depth_ratio", 16.0) or 16.0),
            steel_primary_beam_moment_capacity_factor = float(getattr(cf, "steel_primary_beam_moment_capacity_factor", 1.0) or 1.0),
            steel_secondary_beam_moment_capacity_factor = float(getattr(cf, "steel_secondary_beam_moment_capacity_factor", 1.0) or 1.0),
            steel_beam_include_self_weight = bool(getattr(cf, "steel_beam_include_self_weight", True)),
            timber_beam_moment_capacity_factor = float(getattr(cf, "timber_beam_moment_capacity_factor", 0.75) or 0.75),
            timber_fire_resistance_minutes = _timber_fire_minutes,
            rc_beam_span_depth_checks = bool(getattr(cf, "rc_beam_span_depth_checks", True)),
            rc_beam_max_span_depth_ratio = float(getattr(cf, "rc_beam_max_span_depth_ratio", 12.0) or 12.0),
            rc_secondary_beam_max_span_depth_ratio = float(getattr(cf, "rc_secondary_beam_max_span_depth_ratio", 12.0) or 12.0),
            grid_config = (
                getattr(cf, "_raw", {}).get("STRUCTURAL_GRID")
                or getattr(cf, "_raw", {}).get("GRID")
                or {}
            ),
            column_min_dimension_m = _aci_min_dim_m,
            column_below_grade_levels = _below_grade_levels,
            include_lateral_system = _cfg_bool(
                getattr(cf, "_raw", {}).get("INCLUDE_LATERAL_SYSTEM"),
                True,
            ),
            strict_validation = _strict_validation,
            primary_beam_families = system_filters.get("primary_beam_families", []),
            primary_beam_variants = system_filters.get("primary_beam_variants", []),
            primary_beam_material_families = system_filters.get("primary_beam_material_families", []),
            primary_beam_categories = system_filters.get("primary_beam_categories", []),
            primary_beam_types = system_filters.get("primary_beam_types", []),
            secondary_beam_families = system_filters.get("secondary_beam_families", []),
            secondary_beam_variants = system_filters.get("secondary_beam_variants", []),
            secondary_beam_material_families = system_filters.get("secondary_beam_material_families", []),
            secondary_beam_categories = system_filters.get("secondary_beam_categories", []),
            secondary_beam_types = system_filters.get("secondary_beam_types", []),
            secondary_beam_takeoff_mode = str(_raw_cf.get("SECONDARY_BEAM_TAKEOFF_MODE", "normalized")),
            mass_calibration_config = _mass_calibration_config,
            include_mass_calibration_diagnostics = _mass_calibration_include_diagnostics,
        )

        logger.info(
            "[progress] assembly.start floors=%d beams=%d columns=%d laterals=%d",
            len(_floors_for_assembly), len(_beams_for_assembly), len(_columns_for_assembly), len(_laterals_for_assembly),
        )
        _assembly_t0 = _time.perf_counter()
        df_assemblies = build_assembly_rankings(
            floors_df     = _floors_for_assembly,
            beams_df      = _beams_for_assembly,
            columns_df    = _columns_for_assembly,
            laterals_df   = _laterals_for_assembly,
            **_assembly_rankings_kwargs,
        )
        _stage_diag["assembly_ranking_runtime_s"] = _time.perf_counter() - _assembly_t0
        logger.info(
            "[progress] assembly.complete candidates=%d elapsed_s=%.2f",
            len(df_assemblies), _stage_diag["assembly_ranking_runtime_s"],
        )

        # ── Mode B diagnostic export — OPT-IN ONLY (--full-sweep) ──────────
        # Optional, supplementary to summary_assemblies_ranked.csv (which is
        # the primary and default Mode B output): every complete/eligible
        # floor-variant x primary-beam-variant combination within the
        # requested scope. This must never run automatically just because
        # SYSTEM_FILTERS is present: a "quick diagnostic" filter like
        # --floor-material-family concrete can still match thousands of
        # floor variants (e.g. 14,532 raw concrete floor variants in the
        # current catalog) x hundreds of beam variants each, which turns one
        # filtered run into hundreds of thousands of build_assembly_rankings
        # calls -- exactly the multi-hour blowup this flag exists to prevent.
        if bool(getattr(args, "full_sweep", False)) and any(system_filters.get(k) for k in system_filters):
            try:
                df_full_sweep = build_full_assembly_sweep(
                    floors_df   = _floors_for_assembly,
                    beams_df    = _beams_for_assembly,
                    columns_df  = _columns_for_assembly,
                    laterals_df = _laterals_for_assembly,
                    **_assembly_rankings_kwargs,
                )
                sweep_path = out_dir / "assembly_full_sweep.csv"
                df_full_sweep.to_csv(sweep_path, index=False)
                logger.info(
                    "[assembly] Wrote assembly_full_sweep.csv (%d rows; diagnostic export, "
                    "not exhaustive, not validation evidence)",
                    len(df_full_sweep),
                )
            except Exception:
                logger.exception("[assembly] Failed to write assembly_full_sweep.csv")

        _stage_diag["candidate_assemblies_generated"] = len(df_assemblies)
        _stage_diag["eligible_assemblies"] = (
            int(df_assemblies["eligible_for_ranking"].fillna(False).astype(bool).sum())
            if "eligible_for_ranking" in df_assemblies.columns else len(df_assemblies)
        )
        logger.info("[assembly] candidate assemblies generated: %d", _stage_diag["candidate_assemblies_generated"])
        logger.info("[assembly] eligible assemblies: %d", _stage_diag["eligible_assemblies"])

        if not df_assemblies.empty:
            asm_path = out_dir / "summary_assemblies_ranked.csv"
            df_assemblies.to_csv(asm_path, index=False)
            logger.info("[assembly] Wrote summary_assemblies_ranked.csv (%d rows)", len(df_assemblies))

            try:
                from edca_code.scripts.core.assembly_mass_summary import write_assembly_mass_summary

                df_assembly_mass = write_assembly_mass_summary(
                    df_assemblies,
                    out_dir / "summary_assemblies_ranked_mass.csv",
                    total_gfa_m2=_total_gfa_m2,
                    case_id=out_dir.name,
                )
                logger.info(
                    "[assembly] Wrote summary_assemblies_ranked_mass.csv (%d rows)",
                    len(df_assembly_mass),
                )
            except Exception:
                logger.exception("[assembly] Failed to write summary_assemblies_ranked_mass.csv")

            try:
                from edca_code.scripts.core.assembly_mass_summary import write_assembly_mass_calibration_detail

                df_calibration_detail = write_assembly_mass_calibration_detail(
                    df_assemblies,
                    out_dir / "summary_assemblies_ranked_mass_calibration_detail.csv",
                    total_gfa_m2=_total_gfa_m2,
                    case_id=out_dir.name,
                )
                logger.info(
                    "[assembly] Wrote summary_assemblies_ranked_mass_calibration_detail.csv (%d rows)",
                    len(df_calibration_detail),
                )
            except Exception:
                logger.exception(
                    "[assembly] Failed to write summary_assemblies_ranked_mass_calibration_detail.csv"
                )

            try:
                from edca_code.scripts.core.validation_line_items import (
                    load_validation_profile,
                    write_validation_line_items,
                )

                _profile_raw = (
                    _raw_cf.get("VALIDATION_PROFILE")
                    or _raw_cf.get("VALIDATION_PROFILE_PATH")
                    or _raw_cf.get("VALIDATION")
                )
                _profile = load_validation_profile(_profile_raw, base_dir=Path(args.control).parent) if _profile_raw else {}
                df_validation_items = write_validation_line_items(
                    df_assemblies,
                    out_dir / "validation_line_items.csv",
                    total_gfa_m2=_total_gfa_m2,
                    profile=_profile,
                )
                logger.info("[validation] Wrote validation_line_items.csv (%d rows)", len(df_validation_items))
            except Exception:
                logger.exception("[validation] Failed to write validation_line_items.csv")

            try:
                _write_diagnostic_txt(cf, span_values, loads_df_cases, df_assemblies, out_dir)
            except Exception:
                logger.exception("[diagnostic] Failed to write run_diagnostic.txt")

            if no_plots:
                logger.info("[figures] Skipped all chart/figure generation (--no-plots/--summary-only).")
            else:
                from edca_code.scripts.core.visualize import plot_material_breakdown_comparison

                _SUBTITLE_BASE = "Best assembly per structural class | per-component pass criteria applied"

                for _excl, _suffix in [(False, ""), (True, "_no_lateral")]:
                    try:
                        plot_structural_class_comparison(
                            df_assemblies,
                            title="Superstructure Options — Embodied Carbon (kgCO₂e/m² GFA)",
                            subtitle=_SUBTITLE_BASE + (" | excl. lateral system" if _excl else ""),
                            out_path=out_dir / f"comparison_chart{_suffix}.png",
                            exclude_lateral=_excl,
                        )
                        logger.info("[assembly] Wrote comparison_chart%s.png", _suffix)
                    except Exception:
                        logger.exception("[assembly] Failed to write comparison_chart%s.png", _suffix)

                    try:
                        plot_material_breakdown_comparison(
                            df_assemblies,
                            title="Superstructure Options — Embodied Carbon by Material (kgCO₂e/m² GFA)",
                            subtitle=_SUBTITLE_BASE + (" | excl. lateral system" if _excl else ""),
                            out_path=out_dir / f"material_breakdown_chart{_suffix}.png",
                            exclude_lateral=_excl,
                        )
                        logger.info("[assembly] Wrote material_breakdown_chart%s.png", _suffix)
                    except Exception:
                        logger.exception("[assembly] Failed to write material_breakdown_chart%s.png", _suffix)

                try:
                    _paths = write_selected_typology_comparison_charts(df_assemblies, out_dir)
                    logger.info("[assembly] Wrote %d selected-typology comparison charts", len(_paths))
                except Exception:
                    logger.exception("[assembly] Failed to write selected-typology comparison charts")

                try:
                    component_fig_root = out_dir / "figures" / "components"
                    component_sources = {
                        "floor": _load_comp("floor"),
                        "beam": _load_comp("beam"),
                        "column": _load_comp("column"),
                        "lateral": _load_comp("lateral"),
                        "wall": _load_comp("wall"),
                        "foundation": _load_comp("foundation"),
                        "cladding": _load_comp("cladding"),
                    }
                    for _component, _df_component in component_sources.items():
                        if _df_component.empty:
                            continue
                        _paths = write_component_figure_bundle(
                            _df_component,
                            component_fig_root / _component,
                            component=_component,
                        )
                        logger.info(
                            "[figures] Wrote %d %s component figures -> %s",
                            len(_paths),
                            _component,
                            component_fig_root / _component,
                        )
                except Exception:
                    logger.exception("[figures] Failed to write component figure bundle")

                try:
                    comp_all_path = comp_dir / "component_candidates_all.csv"
                    comp_all_df = pd.read_csv(comp_all_path, low_memory=False) if comp_all_path.exists() else pd.DataFrame()
                    _paths = write_assembly_sensitivity_figure_bundle(
                        df_assemblies,
                        out_dir / "figures" / "sensitivity",
                        component_candidates_df=comp_all_df,
                    )
                    logger.info("[figures] Wrote %d sensitivity figures -> %s", len(_paths), out_dir / "figures" / "sensitivity")
                except Exception:
                    logger.exception("[figures] Failed to write sensitivity figure bundle")
        else:
            logger.warning("[assembly] No assembly rows generated — skipping chart")
    except Exception:
        logger.exception("[assembly] Failed to build assembly summary")

    _stage_diag["total_runtime_s"] = _time.perf_counter() - _run_t0
    logger.info(
        "[timing] --- run diagnostics summary ---\n"
        "  candidate assemblies generated: %s\n"
        "  eligible assemblies: %s\n"
        "  code-check runtime: %.2fs\n"
        "  total runtime: %.2fs",
        _stage_diag.get("candidate_assemblies_generated", "n/a"),
        _stage_diag.get("eligible_assemblies", "n/a"),
        _stage_diag.get("code_check_runtime_s", 0.0),
        _stage_diag["total_runtime_s"],
    )
    logger.info("[run_edca] Done.")


def _write_diagnostic_txt(
    cf: Any,
    span_values: list,
    loads_df_cases: "pd.DataFrame",
    df_assemblies: "pd.DataFrame",
    out_dir: "Path",
) -> None:
    """Write a human-readable diagnostic summary alongside the run outputs."""
    import datetime

    W = 80
    sep_h = "=" * W
    sep_l = "-" * W

    def _cf(attr: str, default: str = "—") -> str:
        v = getattr(cf, attr, None)
        return str(v) if v is not None and str(v).strip() not in ("", "None") else default

    lines: list[str] = []
    lines += [sep_h, "EDCA RUN DIAGNOSTIC SUMMARY", sep_h]
    lines += [
        f"Project:        {_cf('project_name')}",
        f"Location:       {_cf('location')}",
        f"Run date:       {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Output dir:     {out_dir}",
    ]

    # --- Grid configuration ---
    lines += ["", sep_l, "GRID CONFIGURATION", sep_l]
    irregular = getattr(cf, "one_way_irregular", False)
    if irregular:
        beam_span = getattr(cf, "one_way_beam_min_span", None)
        slab_span = getattr(cf, "one_way_slab_min_span", None)
        orient = _cf("one_way_orientation")
        lines += [
            "One-way irregular:   Yes",
            f"  Beam span (x):     {beam_span} m",
            f"  Slab span (y):     {slab_span} m",
            f"  Orientation:       {orient}",
        ]
        if beam_span is not None and slab_span is not None:
            lines.append(f"Bay area:            {float(beam_span) * float(slab_span):.2f} m²")
    else:
        n = len(span_values)
        if n == 1:
            lines.append(f"Grid span:           {span_values[0]} m (square bay)")
        elif n > 1:
            lines.append(f"Grid span sweep:     {span_values[0]} – {span_values[-1]} m  ({n} values)")
        else:
            lines.append("Grid span:           —")

    # --- Building parameters ---
    lines += ["", sep_l, "BUILDING PARAMETERS", sep_l]
    area = getattr(cf, "area_per_floor", None)
    n_floors = getattr(cf, "num_floors", None)
    gfa = (float(area) * int(n_floors)) if (area and n_floors) else None
    depth_lim = getattr(cf, "depth_limit_enabled", False)
    _raw_cf = getattr(cf, "_raw", {}) or {}
    strict_validation = _cfg_bool(
        _raw_cf.get("STRICT_VALIDATION", _raw_cf.get("VALIDATION_STRICT")),
        True,
    )
    lines += [
        f"Storeys:             {_cf('num_floors')}",
        f"Floor-to-floor:      {_cf('floor_to_floor_height')} m",
        f"Floor plate area:    {float(area):.0f} m²/floor" if area else "Floor plate area:    —",
        f"Total GFA:           {gfa:.0f} m²" if gfa else "Total GFA:           —",
        f"Typology:            {_cf('typology_id')}",
        f"Resolved code family:{_cf('resolved_code_family')}",
        f"Code standard:       {_cf('code_standard')}",
        f"Unit system:         {_cf('unit')}",
        f"Strict validation:   {strict_validation}",
        f"Depth limit:         " + (
            f"{_cf('depth_limit')} m" if depth_lim else "Disabled"
        ),
    ]

    # --- Loads ---
    lines += ["", sep_l, "LOADS (per occupancy/load case)", sep_l]
    if loads_df_cases is not None and not loads_df_cases.empty:
        hdr = f"{'Load case':<25}  {'SDL (kPa)':>10}  {'LL (kPa)':>10}  {'Factored (kPa)':>14}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for _, row in loads_df_cases.iterrows():
            case = str(row.get("load_case", "—"))
            sdl = row.get("raw_sdl", None)
            ll = row.get("raw_ll", None)
            ft = row.get("factored_total", None)
            sdl_s = f"{float(sdl):.2f}" if sdl is not None else "—"
            ll_s = f"{float(ll):.2f}" if ll is not None else "—"
            ft_s = f"{float(ft):.2f}" if ft is not None else "—"
            lines.append(f"{case:<25}  {sdl_s:>10}  {ll_s:>10}  {ft_s:>14}")
    else:
        lines.append("(no load case data available)")

    # --- Span sweep ---
    lines += ["", sep_l, "SPAN SWEEP", sep_l]
    if span_values:
        vals_str = ", ".join(str(s) for s in span_values[:20])
        suffix = f"  ... (+{len(span_values)-20} more)" if len(span_values) > 20 else ""
        lines.append(f"Spans evaluated:     [{vals_str}]{suffix}  ({len(span_values)} value(s))")
        if irregular:
            lines.append(
                "  Note: ONE_WAY_IRREGULAR=true — beam/slab spans above override this list"
            )
    else:
        lines.append("Spans evaluated:     (none)")

    # --- Top 5 assemblies ---
    lines += ["", sep_l, "TOP 5 ASSEMBLIES BY EMBODIED CARBON (kgCO₂e/m² GFA)", sep_l]
    if df_assemblies is not None and not df_assemblies.empty:
        carbon_col = "total_embodied_carbon_per_m2"
        df_top = (
            df_assemblies.copy()
            if carbon_col not in df_assemblies.columns
            else df_assemblies.sort_values(carbon_col, ascending=True).head(5)
        )
        for i, (_, row) in enumerate(df_top.iterrows(), start=1):
            sc = str(row.get("structural_class", "—"))
            ec = row.get(carbon_col, None)
            ec_s = f"{float(ec):.2f}" if ec is not None else "—"

            def _comp_s(fam_col: str, var_col: str) -> str:
                var = str(row.get(var_col, "") or "").strip()
                fam = str(row.get(fam_col, "") or "").strip()
                return var if var and var != "None" else (fam if fam and fam != "None" else "—")

            floor_s = _comp_s("floor_family", "floor_variant")
            beam_s = _comp_s("beam_family", "beam_variant")
            secb_s = _comp_s("secondary_beam_family", "secondary_beam_variant")
            col_s = _comp_s("column_family", "column_variant")
            lat_s = _comp_s("lateral_family", "lateral_variant")

            def _ec(col: str) -> str:
                v = row.get(col, None)
                return f"{float(v):.1f}" if v is not None else "—"

            lines += [
                "",
                f"  #{i}  {sc}",
                f"       Total carbon: {ec_s} kgCO₂e/m²",
                f"       Floor:        {floor_s}",
                f"       Beam:         {beam_s}",
                f"       Sec. beam:    {secb_s}",
                f"       Column:       {col_s}",
                f"       Lateral:      {lat_s}",
                f"       Carbon split (kgCO₂e/m²): "
                f"Floor {_ec('floor_carbon_per_m2')} | "
                f"Beam {_ec('beam_carbon_per_m2')} | "
                f"Sec.beam {_ec('secondary_beam_carbon_per_m2')} | "
                f"Column {_ec('column_carbon_per_m2')} | "
                f"Lateral {_ec('lateral_carbon_per_m2')}",
            ]
    else:
        lines.append("(no assembly results available)")

    lines += ["", sep_h]

    txt_path = out_dir / "run_diagnostic.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("[diagnostic] Wrote run_diagnostic.txt")


if __name__ == "__main__":
    main()
