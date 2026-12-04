"""assembly_summary.py — Build assembly-level carbon rankings from per-component summaries.

Takes the per-component ``summary_ranked_all.csv`` DataFrames that the EDCA
pipeline produces and combines them into full building assemblies:

    Floor  +  [Primary Beam]  +  [Secondary Beam]  +  Column  +  Lateral
    ───────────────────────────────────────────────────────────────────────
    → one assembly row per (floor_type × beam_material × column_material)

Beam need is read from the floor variant's ``beam_requirements`` field:
  - "none" / "no beams required"       → no beams added
  - "primary" / "supporting beams or walls" / "integral ribs/joists" / NaN
                                        → primary beam only
  - "secondary"                         → primary + secondary beams

Additionally, floors that cannot span the full bay (needs_secondary_beam flag)
always receive a secondary span-extension beam regardless of beam_requirements.

All carbon values are expected to be already normalised to kgCO₂e / m² GFA.
All beam × column material combinations are tried for each floor type.
"""
from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from .design_loads import area_design_loads_from_floor_row

from .structural_class import build_assembly_label, infer_structural_class
from .secondary_member_takeoff import secondary_member_takeoff_summary
from . import mass_calibration as _mass_calibration

logger = logging.getLogger(__name__)

_BEAM_SIMPLE_MOMENT_COEFF = 1.0 / 8.0
_BEAM_INTERIOR_SUPPORT_MOMENT_COEFF = 0.106
_BEAM_INTERIOR_SHEAR_COEFF = 0.63
_STEEL_DENSITY_KG_M3 = 7850.0
_G_KN_PER_KG = 9.81 / 1000.0
_CONCRETE_UNIT_WEIGHT_KN_M3 = 25.0
_FT_TO_M = 0.3048
_IN_TO_M = 0.0254
_LBF_TO_KN = 0.0044482216152605
_KGF_TO_KN = 0.00980665
_LBFFT_TO_KNM = 0.0013558179483314
_KGFM_TO_KNM = 0.00980665
_FT3_PER_FT_TO_M3_PER_M = 0.09290304
_LB_FT3_TO_KG_M3 = 16.01846337396014
_PT_FLOOR_TYPES = {"pt_slab", "pt_flat_plate", "pt_banded_slab", "pt_flat_slab_drop_panel", "pt_one_way_slab"}
_TIMBER_FIRE_BETA0_MM_PER_MIN = 0.7
_TIMBER_FIRE_ZERO_STRENGTH_LAYER_MM = 7.0
_TIMBER_FIRE_MIN_RESIDUAL_WIDTH_MM = 44.0
_TIMBER_FIRE_EXPOSED_FACES = 2.0
_FLOOR_SELF_WEIGHT_MATERIALS = (
    ("concrete_volume", "material_concrete_id"),
    ("steel_volume", "material_steel_id"),
    ("rebar_volume", "material_rebar_id"),
    ("pt_volume", "material_pt_id"),
    ("timber_volume", "material_timber_id"),
)


@lru_cache(maxsize=1)
def _canonical_material_densities_kg_m3() -> dict[str, float]:
    """Return material densities from the canonical material catalogue."""
    path = Path(__file__).resolve().parents[3] / "inputs" / "canonical" / "materials.csv"
    try:
        materials = pd.read_csv(path, usecols=["material_id", "density", "unit"])
    except Exception:
        logger.debug("[assembly] Could not read canonical material densities from %s", path, exc_info=True)
        return {}

    out: dict[str, float] = {}
    for _, row in materials.iterrows():
        material_id = str(row.get("material_id") or "").strip().lower()
        if not material_id:
            continue
        density = pd.to_numeric(pd.Series([row.get("density")]), errors="coerce").iloc[0]
        if pd.isna(density) or float(density) <= 0:
            continue
        unit = str(row.get("unit") or "metric").strip().lower()
        out[material_id] = float(density) * _LB_FT3_TO_KG_M3 if unit == "imperial" else float(density)
    return out


def _series_str(df: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col in df.columns:
        return df[col].fillna(default).astype(str).str.strip().str.lower()
    return pd.Series(default, index=df.index, dtype="object")


def _section_depth_m(df: pd.DataFrame, col: str = "beam_depth") -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "section_dim_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.eq("ft"), raw * _FT_TO_M)
    out = out.where(~unit.eq("in"), raw * _IN_TO_M)
    out = out.where(~unit.eq("mm"), raw / 1000.0)
    missing = unit.eq("")
    out = out.where(~(missing & system.eq("imperial")), raw * _IN_TO_M)
    out = out.where(~(missing & ~system.eq("imperial")), raw.where(raw.le(10.0), raw / 1000.0))
    return out


def _section_dim_m(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "section_dim_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.eq("ft"), raw * _FT_TO_M)
    out = out.where(~unit.eq("in"), raw * _IN_TO_M)
    out = out.where(~unit.eq("mm"), raw / 1000.0)
    missing = unit.eq("")
    out = out.where(~(missing & system.eq("imperial")), raw * _IN_TO_M)
    out = out.where(~(missing & ~system.eq("imperial")), raw.where(raw.le(10.0), raw / 1000.0))
    return out


def _timber_fire_min_width_mm(fire_resistance_minutes: float) -> tuple[float, float]:
    d_char = (
        _TIMBER_FIRE_BETA0_MM_PER_MIN * fire_resistance_minutes
        + _TIMBER_FIRE_ZERO_STRENGTH_LAYER_MM
    )
    return (
        _TIMBER_FIRE_EXPOSED_FACES * d_char + _TIMBER_FIRE_MIN_RESIDUAL_WIDTH_MM,
        d_char,
    )


def _apply_timber_fire_prefilter(df: pd.DataFrame, fire_resistance_minutes: float) -> pd.DataFrame:
    """Filter timber beams for fire residual section width.

    Provenance: Calibration v1 Codex spec A3, EN 1995-1-2 §3.4.2 notional
    charring model using the documented GL30h basis with β0=0.7 mm/min,
    7 mm zero-strength layer, two exposed side faces and 44 mm minimum
    residual structural width. The spec requires REI 60 by default for timber
    beam systems, so the pre-filter is applied to timber beam candidates with
    section-width data; non-timber beams are left untouched.
    This is only a pre-filter; strength, deflection and vibration checks remain
    the responsibility of the existing structural selection checks.
    """
    out = df.copy()
    out["fire_filter_applied"] = False
    out["fire_filter_pass"] = True
    out["fire_filter_reason"] = ""
    out["fire_filter_minutes"] = float(fire_resistance_minutes or 0.0)
    out["fire_filter_min_width_mm"] = float("nan")
    out["fire_filter_width_mm"] = float("nan")
    out["fire_filter_d_char_mm"] = float("nan")

    if fire_resistance_minutes <= 0 or "beam_width" not in out.columns:
        return out

    material = _series_str(out, "material_family")
    timber_id = _series_str(out, "material_timber_id")
    applicable = material.eq("timber") | timber_id.ne("")
    if not applicable.any():
        return out

    min_width_mm, d_char_mm = _timber_fire_min_width_mm(float(fire_resistance_minutes))
    width_mm = _section_dim_m(out, "beam_width") * 1000.0
    passes = width_mm.ge(min_width_mm)
    out.loc[applicable, "fire_filter_applied"] = True
    out.loc[applicable, "fire_filter_min_width_mm"] = min_width_mm
    out.loc[applicable, "fire_filter_width_mm"] = width_mm.loc[applicable]
    out.loc[applicable, "fire_filter_d_char_mm"] = d_char_mm
    out.loc[applicable, "fire_filter_pass"] = passes.loc[applicable].fillna(False)
    out.loc[applicable & ~passes.fillna(False), "fire_filter_reason"] = "timber_fire_width_below_REI_requirement"
    return out[out["fire_filter_pass"]]


def _force_kn(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "force_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.isin({"lbf", "lb"}), raw * _LBF_TO_KN)
    out = out.where(~unit.isin({"kgf", "kg"}), raw * _KGF_TO_KN)
    out = out.where(~(unit.eq("") & system.eq("imperial")), raw * _LBF_TO_KN)
    return out


def _row_force_kn(row: pd.Series, col: str) -> float:
    raw = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    if pd.isna(raw):
        return float("nan")
    unit = str(row.get("force_unit", "") or "").strip().lower()
    system = str(row.get("unit_system", "") or row.get("unit", "metric") or "metric").strip().lower()
    if unit in {"lbf", "lb"} or (unit == "" and system == "imperial"):
        return float(raw) * _LBF_TO_KN
    if unit in {"kgf", "kg"}:
        return float(raw) * _KGF_TO_KN
    return float(raw)


def _moment_knm(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    unit = _series_str(df, "moment_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~unit.isin({"lbf-ft", "lb-ft", "ft-lbf", "ft-lb"}), raw * _LBFFT_TO_KNM)
    out = out.where(~unit.isin({"kgf-m", "kg-m"}), raw * _KGFM_TO_KNM)
    out = out.where(~(unit.eq("") & system.eq("imperial")), raw * _LBFFT_TO_KNM)
    return out


def _linear_volume_m2(df: pd.DataFrame, col: str) -> pd.Series:
    raw = pd.to_numeric(df[col], errors="coerce")
    vol_unit = _series_str(df, "volume_unit")
    system = _series_str(df, "unit_system", "").where(_series_str(df, "unit_system", "").ne(""), _series_str(df, "unit", "metric"))
    out = raw.copy()
    out = out.where(~vol_unit.eq("ft3"), raw * _FT3_PER_FT_TO_M3_PER_M)
    out = out.where(~(vol_unit.eq("") & system.eq("imperial")), raw * _FT3_PER_FT_TO_M3_PER_M)
    return out


# ---------------------------------------------------------------------------
# beam_requirements vocabulary — handles both old and new values
# ---------------------------------------------------------------------------

def _parse_beam_requirements(floor_row: pd.Series) -> str:
    """Return 'none', 'primary', or 'secondary' from a floor variant row.

    Accepts the new vocabulary ("none", "primary", "secondary") as well as the
    legacy values used in the existing data ("no beams required",
    "supporting beams or walls", "integral ribs/joists").
    """
    raw = str(floor_row.get("beam_requirements", "") or "").strip().lower()
    if raw in ("none", "none_or_edge", "edge", "edge_only", "none/edge", "no beams required", "no beams"):
        return "none"
    if raw in ("secondary",):
        return "secondary"
    # "primary", "supporting beams or walls", "integral ribs/joists", NaN/empty
    # all default to needing at least a primary beam
    return "primary"


def _floor_support_mode(floor_row: pd.Series) -> str:
    """Return the floor support mode used to keep beamless and beamed variants distinct."""
    beam_req = _parse_beam_requirements(floor_row)
    if beam_req in {"primary", "secondary"}:
        return beam_req
    if bool(floor_row.get("needs_secondary_beam", False)):
        # This should never happen after the passes_half fix: column-supported flat
        # slabs (beam_requirements="none") are excluded from the half-span mechanism.
        # Treat as beamless anyway to prevent structural incoherence.
        logger.warning(
            "beam_requirements='none' floor variant selected with needs_secondary_beam=True "
            "(variant=%r) — treating as beamless. Check _component_pass_flags passes_half logic.",
            floor_row.get("system_variant", floor_row.get("floor_variant_id", "?")),
        )
        return "beamless"
    return "beamless"


def _row_float(row: pd.Series, col: str, default: float = 0.0) -> float:
    try:
        val = row.get(col)
        if val is None or pd.isna(val):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _row_length_to_m(row: pd.Series, col: str, default: float = 0.0) -> float:
    raw = _row_float(row, col, default)
    if raw <= 0:
        return raw
    unit = str(row.get("length_unit", "") or "").strip().lower()
    system = str(row.get("unit_system", row.get("unit", "")) or "").strip().lower()
    if unit in {"m", "meter", "metre", "meters", "metres"}:
        return raw
    if unit in {"ft", "foot", "feet"}:
        return raw * 0.3048
    if unit in {"in", "inch", "inches"}:
        return raw * 0.0254
    if unit in {"mm", "millimeter", "millimetre", "millimeters", "millimetres"}:
        return raw / 1000.0
    if system == "imperial":
        return raw * 0.3048
    return raw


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
    unit = _clean_id_str(row.get("unit")).lower()
    rebar_id = _clean_id_str(row.get("material_rebar_id")).lower()
    variant_id = " ".join(
        str(row.get(col, "") or "").strip().lower()
        for col in ("beam_variant_id", "column_variant_id", "system_variant", "variant_id")
    )
    return unit == "imperial" or "ksi" in rebar_id or "aci_" in variant_id


def _rc_section_dim_to_m(value: Any, row: pd.Series) -> float | None:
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
        return raw
    if dim_unit in {"mm", "millimeter", "millimetre", "millimeters", "millimetres"}:
        return raw / 1000.0
    if dim_unit in {"ft", "foot", "feet"}:
        return raw * 0.3048
    if dim_unit in {"in", "inch", "inches"}:
        return raw * 0.0254
    if _row_is_imperial_rc(row):
        return raw * 0.0254
    return raw / 1000.0 if raw > 10.0 else raw


def _secondary_spacing_from_floor(floor_row: pd.Series, span_x_m: float) -> tuple[float | None, str | None]:
    """Return the structural secondary-beam spacing implied by a floor row.

    The spacing comes from (in priority order):
      1. An explicit ``secondary_beam_spacing_m`` catalogue field (skipped for
         families where that field stores a trough pitch, not a structural
         support spacing -- composite deck and steel/precast). For CLT/timber
         panel systems this field is the panel module/support-line spacing
         used for secondary-beam count.
      2. The floor system's ``max_span`` — treated as the panel's/deck's
         maximum allowable structural span between secondary supports.
      3. The bay span as a fallback.

    Composite-deck systems: ``secondary_beam_spacing_m`` stores the deck
    trough pitch (e.g. 1.65 m), not the structural secondary-beam spacing, so
    it is skipped the same way it is for steel/precast decks; spacing falls
    back to ``max_span`` (the catalogue's declared maximum structural beam
    span), consistent with every other deck-type floor system.
    """
    mat_fam = str(floor_row.get("material_family", "") or "").strip().lower()
    floor_type = str(floor_row.get("floor_type", "") or "").strip().lower()
    is_composite_deck = (mat_fam == "composite") or (floor_type == "composite_deck")

    explicit = _row_float(floor_row, "secondary_beam_spacing_m")
    # Composite-deck and steel/precast deck catalogs store trough pitch in
    # secondary_beam_spacing_m — skip it and derive from max_span.
    _skip_explicit = is_composite_deck or mat_fam in ("steel", "precast")
    if explicit > 0 and not _skip_explicit:
        return explicit, "secondary_beam_spacing_m"

    max_span = _row_length_to_m(floor_row, "max_span")
    if max_span > 0:
        if mat_fam == "timber":
            return max_span, "max_span_timber"
        return max_span, "max_span_structural"

    stored = _row_float(floor_row, "secondary_beam_spacing_used_m")
    if stored > 0:
        return stored, "stored_spacing"

    if span_x_m > 0:
        return span_x_m, "bay_span_fallback"
    return None, None


def _grid_value(grid_config: dict[str, Any] | None, *names: str) -> Any:
    if not isinstance(grid_config, dict):
        return None
    for name in names:
        if name in grid_config:
            return grid_config[name]
    return None


def _grid_bool(grid_config: dict[str, Any] | None, name: str, default: bool) -> bool:
    raw = _grid_value(grid_config, name)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _grid_float(grid_config: dict[str, Any] | None, *names: str) -> float:
    raw = _grid_value(grid_config, *names)
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def _grid_int(grid_config: dict[str, Any] | None, *names: str) -> int:
    value = _grid_float(grid_config, *names)
    return max(1, _ceil_with_tolerance(value)) if value > 0 else 0


def _ceil_with_tolerance(value: float, *, tol: float = 1e-9) -> int:
    nearest = round(value)
    if abs(value - nearest) <= tol:
        return int(nearest)
    return int(math.ceil(value))


def _secondary_beam_structural_span_from_floor(floor_row: pd.Series) -> float:
    """Return the support-to-support span used to size secondary beams.

    Geometry convention used by the assembly summary:
      - primary beams span the x direction;
      - secondary beams are intermediate support lines placed along x;
      - each secondary beam spans support-to-support in the y direction.

    Therefore secondary-beam section sizing uses ``eval_span_y_m`` while
    secondary-beam count/spacing uses the x-direction floor width.
    """
    span_y = _row_float(floor_row, "eval_span_y_m", _row_float(floor_row, "demand_trib_width_m", 0.0))
    if math.isfinite(span_y) and span_y > 0:
        return span_y
    span_x = _row_float(floor_row, "eval_span_x_m", _row_float(floor_row, "demand_span_m", 0.0))
    return span_x if math.isfinite(span_x) and span_x > 0 else 0.0


def _beam_layout_factors(
    floor_row: pd.Series,
    total_gfa_m2: float | None,
    *,
    needs_primary: bool,
    needs_secondary: bool,
    grid_config: dict[str, Any] | None = None,
) -> dict[str, float | int | str | None]:
    """Estimate grid-line quantity multipliers for primary and secondary beams.

    Component beam rows are normalised as one line of beam per ideal bay
    (1/span_y).  This converts that ideal-bay basis to an approximate finite
    floor plate: primary beams include perimeter grid lines; secondary beams are
    counted as intermediate support lines inside each bay based on floor-system
    support spacing.
    """
    span_x = _row_float(floor_row, "eval_span_x_m", _row_float(floor_row, "demand_span_m"))
    span_y = _row_float(floor_row, "eval_span_y_m", _row_float(floor_row, "demand_trib_width_m", span_x))
    floorplates = max(1.0, _row_float(floor_row, "demand_storeys", 1.0))
    floor_area = (float(total_gfa_m2 or 0.0) / floorplates) if total_gfa_m2 else 0.0

    # Guard against non-positive or non-finite span values before ceil computation.
    if not (math.isfinite(span_x) and span_x > 0):
        span_x = 0.0
    if not (math.isfinite(span_y) and span_y > 0):
        span_y = 0.0

    n_x = n_y = 1
    explicit_n_x = _grid_value(grid_config, "beam_bays_x", "bays_x", "n_bays_x", "grid_bays_x")
    explicit_n_y = _grid_value(grid_config, "beam_bays_y", "bays_y", "n_bays_y", "grid_bays_y")
    # Declared plan dimensions (FLOOR_PLATE mode: dims, passed through by the
    # caller when no STRUCTURAL_GRID is given).  Without them the plate is
    # assumed square, which miscounts gridlines on strip plans (e.g. a 4x1-bay
    # 26.5 x 7.5 m Hart plate was laid out as 2x2 bays).  Pre-registered
    # 2026-10-20, change C3.
    plate_length = _grid_float(grid_config, "plate_length_m")
    plate_width = _grid_float(grid_config, "plate_width_m")
    if explicit_n_x is not None and explicit_n_y is not None:
        try:
            n_x = max(1, int(float(explicit_n_x)))
            n_y = max(1, int(float(explicit_n_y)))
        except (TypeError, ValueError):
            n_x = n_y = 1
    elif span_x > 0 and span_y > 0 and (plate_length > 0 and plate_width > 0 or floor_area > 0):
        if plate_length > 0 and plate_width > 0:
            # Only the declared aspect ratio is used; the plate area stays the
            # SI floor area so control-file length units (ft or m) cannot leak in.
            if floor_area > 0:
                plate_x = math.sqrt(floor_area * plate_length / plate_width)
                plate_y = floor_area / plate_x
            else:
                plate_x, plate_y = plate_length, plate_width
        else:
            plate_x = math.sqrt(floor_area * span_x / span_y)
            plate_y = floor_area / plate_x if plate_x > 0 else 0.0
        # span_x / span_y are the declared maximum allowable spans from the
        # catalogue (capacity limits, not nominal modules).  ceil ensures the
        # actual bay spacing (plate / n) never exceeds the capacity limit.
        # round+guard is algebraically equivalent to ceil for all positive
        # non-integer inputs, so ceil is used directly for clarity.
        n_x = max(1, math.ceil(plate_x / span_x))
        n_y = max(1, math.ceil(plate_y / span_y))

    include_primary_perimeter = _grid_bool(grid_config, "include_primary_perimeter_beams", True)
    primary_factor = ((n_y + 1) / n_y) if needs_primary and include_primary_perimeter else (1.0 if needs_primary else 0.0)

    spacing, spacing_source = _secondary_spacing_from_floor(floor_row, span_x)
    explicit_n_secondary = _grid_value(
        grid_config,
        "secondary_beams_per_bay",
        "n_secondary_beams",
        "intermediate_secondary_beams_per_bay",
    )
    n_secondary = 0
    if explicit_n_secondary is not None:
        try:
            n_secondary = max(0, int(float(explicit_n_secondary)))
        except (TypeError, ValueError):
            n_secondary = 0
    elif needs_secondary and span_x > 0 and spacing and spacing > 0:
        # Count intermediate secondary support lines inside a primary bay. Column
        # lines are handled by the primary/orthogonal grid factors below.
        n_secondary = max(0, math.ceil(span_x / spacing) - 1)

    # A secondary beam row has the same one-line-per-bay basis as a primary beam
    # row.  Intermediate support lines have intensity n/span_x, so convert to
    # the beam row basis of 1/span_y.
    secondary_factor = (
        float(n_secondary) * span_y / span_x
        if needs_secondary and span_x > 0 and span_y > 0
        else 0.0
    )
    # Edge/spandrel beams in the perpendicular direction are commonly present
    # even when the primary grid is modelled in one direction. Use the secondary
    # member when available; otherwise the caller can fold this into the primary.
    include_secondary_perimeter = _grid_bool(grid_config, "include_secondary_perimeter_beams", True)
    perimeter_factor = (2.0 / n_x) if needs_primary and include_secondary_perimeter and n_x > 0 else 0.0

    return {
        "beam_bays_x": n_x,
        "beam_bays_y": n_y,
        "beam_gridlines_x": n_x + 1,
        "beam_gridlines_y": n_y + 1,
        "primary_beam_layout_factor": primary_factor,
        "secondary_beam_layout_factor": secondary_factor,
        "perimeter_beam_layout_factor": perimeter_factor,
        "n_secondary_beams": n_secondary,
        "secondary_beam_count_per_bay": n_secondary,
        "secondary_beam_span_m": _secondary_beam_structural_span_from_floor(floor_row),
        "secondary_beam_spacing_m": spacing,
        "secondary_beam_spacing_source": spacing_source,
        # All floor systems, including composite decks, now derive spacing
        # from max_span (see _secondary_spacing_from_floor); every family's
        # spacing is resolvable, so this status is always None.
        "secondary_spacing_status": None,
    }


def _floor_grid_from_row(
    floor_row: pd.Series,
    total_gfa_m2: float | None,
    *,
    column_span_m_override: float = 0.0,
    grid_config: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Resolve plan/grid geometry for column counts.

    Governing equations for explicit rectangular plan geometry:
      n_bays_x = ceil(plan_length_x / bay_x)
      n_bays_y = ceil(plan_length_y / bay_y)
      n_gridlines_x = n_bays_x + 1
      n_gridlines_y = n_bays_y + 1
      column_nodes_per_floor = n_gridlines_x * n_gridlines_y

    When no explicit plan dimensions are provided, the legacy floor-area
    inference is retained using the x/y bay-span ratio.
    """
    span_x = _row_float(floor_row, "eval_span_x_m", _row_float(floor_row, "demand_span_m"))
    span_y = _row_float(floor_row, "eval_span_y_m", _row_float(floor_row, "demand_trib_width_m", span_x))
    if column_span_m_override > 0:
        span_x = span_y = float(column_span_m_override)
    # Guard against non-positive or non-finite span values before ceil computation.
    if not (math.isfinite(span_x) and span_x > 0):
        span_x = 0.0
    if not (math.isfinite(span_y) and span_y > 0):
        span_y = 0.0
    floorplates = max(1.0, _row_float(floor_row, "demand_storeys", 1.0))
    floor_area = (float(total_gfa_m2 or 0.0) / floorplates) if total_gfa_m2 else 0.0

    bay_x = _grid_float(grid_config, "bay_x_m", "bay_width_x_m", "grid_bay_x_m", "beam_span_x_m")
    bay_y = _grid_float(grid_config, "bay_y_m", "bay_width_y_m", "grid_bay_y_m", "beam_span_y_m")
    if bay_x <= 0:
        bay_x = span_x
    if bay_y <= 0:
        bay_y = span_y

    plan_x = _grid_float(grid_config, "plan_length_x_m", "plan_x_m", "building_length_x_m", "floor_plate_x_m")
    plan_y = _grid_float(grid_config, "plan_length_y_m", "plan_y_m", "building_length_y_m", "floor_plate_y_m")
    n_x = n_y = 1
    explicit_n_x = _grid_int(grid_config, "column_bays_x", "bays_x", "n_bays_x", "grid_bays_x", "beam_bays_x")
    explicit_n_y = _grid_int(grid_config, "column_bays_y", "bays_y", "n_bays_y", "grid_bays_y", "beam_bays_y")
    if explicit_n_x and explicit_n_y:
        n_x, n_y = explicit_n_x, explicit_n_y
        if plan_x <= 0 and bay_x > 0:
            plan_x = n_x * bay_x
        if plan_y <= 0 and bay_y > 0:
            plan_y = n_y * bay_y
    elif plan_x > 0 and plan_y > 0 and bay_x > 0 and bay_y > 0:
        n_x = max(1, _ceil_with_tolerance(plan_x / bay_x))
        n_y = max(1, _ceil_with_tolerance(plan_y / bay_y))
    elif span_x > 0 and span_y > 0 and floor_area > 0:
        plate_x = math.sqrt(floor_area * span_x / span_y)
        plate_y = floor_area / plate_x if plate_x > 0 else 0.0
        # span_x / span_y are capacity limits; ceil guarantees actual bay spacing ≤ limit.
        n_x = max(1, math.ceil(plate_x / span_x))
        n_y = max(1, math.ceil(plate_y / span_y))
        plan_x = plate_x
        plan_y = plate_y
        bay_x = span_x
        bay_y = span_y
    nodes = (n_x + 1) * (n_y + 1)
    bay_area = span_x * span_y if span_x > 0 and span_y > 0 else 0.0
    # Column density: (n_x+1)*(n_y+1) grid nodes per n_x*n_y bay area.
    # Using nodes/floor_area rather than 1/bay_area because the grid may cover more area
    # than the actual floor plate (ceiling-rounded bay count). The node count is divided by
    # the actual GFA per floor, giving the correct column count for the building.
    col_density = (nodes / floor_area) if floor_area > 0 else ((1.0 / bay_area) if bay_area > 0 else 0.0)
    return {
        "floor_area_m2": floor_area,
        "plan_length_x_m": plan_x,
        "plan_length_y_m": plan_y,
        "bay_x_m": bay_x,
        "bay_y_m": bay_y,
        "beam_bays_x": n_x,
        "beam_bays_y": n_y,
        "column_gridlines_x": n_x + 1,
        "column_gridlines_y": n_y + 1,
        "column_nodes_per_floor": nodes,
        "column_density_per_m2": col_density,
    }


def _safe_float_col(df: pd.DataFrame, col: str, default: float = 0.0) -> float:
    """Return the first non-null numeric value from a column, or default."""
    if col not in df.columns:
        return default
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(s.iloc[0]) if not s.empty else default


def _fire_diag(row: pd.Series | None, prefix: str) -> dict[str, Any]:
    if row is None:
        return {
            f"{prefix}_fire_filter_applied": False,
            f"{prefix}_fire_filter_pass": True,
            f"{prefix}_fire_filter_reason": "",
            f"{prefix}_fire_filter_minutes": float("nan"),
            f"{prefix}_fire_filter_min_width_mm": float("nan"),
            f"{prefix}_fire_filter_width_mm": float("nan"),
            f"{prefix}_fire_filter_d_char_mm": float("nan"),
        }
    return {
        f"{prefix}_fire_filter_applied": bool(row.get("fire_filter_applied", False)),
        f"{prefix}_fire_filter_pass": bool(row.get("fire_filter_pass", True)),
        f"{prefix}_fire_filter_reason": str(row.get("fire_filter_reason", "") or ""),
        f"{prefix}_fire_filter_minutes": row.get("fire_filter_minutes"),
        f"{prefix}_fire_filter_min_width_mm": row.get("fire_filter_min_width_mm"),
        f"{prefix}_fire_filter_width_mm": row.get("fire_filter_width_mm"),
        f"{prefix}_fire_filter_d_char_mm": row.get("fire_filter_d_char_mm"),
    }


def _interior_beam_demands(uls_area_load_kpa: float, span_m: float, trib_width_m: float) -> tuple[float, float, float]:
    """Return line load, moment, and shear for an interior continuous beam line."""
    line_load = uls_area_load_kpa * trib_width_m
    moment = max(
        _BEAM_SIMPLE_MOMENT_COEFF * line_load * span_m ** 2,
        _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF * line_load * span_m ** 2,
    )
    shear = _BEAM_INTERIOR_SHEAR_COEFF * line_load * span_m
    return line_load, moment, shear


def _interior_column_moment_demand(uls_area_load_kpa: float, span_x_m: float, span_y_m: float) -> float:
    """Approximate gravity frame end moment demand on an interior column.

    Each principal direction has beams framing from both sides.  Equal spans will
    partly balance in a real frame analysis, but without frame stiffness data the
    safer catalog screen is to require the column moment capacity to cover the
    two-sided beam end-moment envelope about a principal axis.
    """
    if uls_area_load_kpa <= 0 or span_x_m <= 0 or span_y_m <= 0:
        return 0.0
    m_x = _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF * (uls_area_load_kpa * span_y_m) * span_x_m ** 2
    m_y = _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF * (uls_area_load_kpa * span_x_m) * span_y_m ** 2
    return max(m_x, m_y)


def _floor_self_weight_kpa(floor_row: pd.Series) -> tuple[float, str]:
    """Return selected floor structural self-weight in kN/m2 and its source.

    ``swt`` remains authoritative when present.  Some timber floor rows carry
    structural material volume but no ``swt``; for those rows derive the missing
    slab self-weight from canonical material density and the floor's own volume.
    Screed/topping is intentionally excluded here because it belongs in the
    superimposed dead load already represented by the demand combination.
    """
    swt_raw = _row_float(floor_row, "swt", 0.0)
    if swt_raw > 0:
        unit = str(floor_row.get("floor_load_unit", "") or "").strip().lower()
        if unit in {"kg/m2", "kg/m²", "kgf/m2", "kgf/m²"} or swt_raw > 10.0:
            return swt_raw * _G_KN_PER_KG, "swt_kg_per_m2"
        return swt_raw, "swt_kpa"

    densities = _canonical_material_densities_kg_m3()
    kg_per_m2 = 0.0
    contributing: list[str] = []
    for volume_col, material_col in _FLOOR_SELF_WEIGHT_MATERIALS:
        volume = _row_float(floor_row, volume_col, 0.0)
        if volume <= 0:
            continue
        material_id = str(floor_row.get(material_col, "") or "").strip().lower()
        density = densities.get(material_id, 0.0)
        if density <= 0:
            logger.debug(
                "[assembly] missing canonical density for floor self-weight material %r",
                material_id,
            )
            continue
        kg_per_m2 += volume * density
        contributing.append(material_id)
    if kg_per_m2 > 0:
        return kg_per_m2 * _G_KN_PER_KG, "derived_from_material_volume:" + "+".join(contributing)
    return 0.0, "missing_or_zero_swt"


def _recorded_floor_self_weight_kpa(floor_row: pd.Series) -> tuple[float, str]:
    """Return only the catalogue ``swt`` value, preserving existing callers."""
    swt_raw = _row_float(floor_row, "swt", 0.0)
    if swt_raw <= 0:
        return 0.0, "missing_or_zero_swt"
    unit = str(floor_row.get("floor_load_unit", "") or "").strip().lower()
    if unit in {"kg/m2", "kg/m²", "kgf/m2", "kgf/m²"} or swt_raw > 10.0:
        return swt_raw * _G_KN_PER_KG, "swt_kg_per_m2"
    return swt_raw, "swt_kpa"


def _rc_beam_code_passes(df: pd.DataFrame, span_m: float, line_load_kn_m: float | pd.Series) -> pd.Series:
    """Return EC2 RC-beam pass/fail values for rows without catalog capacities."""
    passes = pd.Series(True, index=df.index)
    if isinstance(line_load_kn_m, pd.Series):
        has_positive_line_load = pd.to_numeric(line_load_kn_m, errors="coerce").fillna(0.0).gt(0.0).any()
    else:
        has_positive_line_load = line_load_kn_m > 0
    if span_m <= 0 or not has_positive_line_load or not {"beam_width", "beam_depth"}.issubset(df.columns):
        return passes
    material = (
        df["material_family"].fillna("").astype(str).str.strip().str.lower()
        if "material_family" in df.columns
        else pd.Series("", index=df.index)
    )
    conc_id = (
        df["material_concrete_id"].fillna("").astype(str).str.strip().str.lower()
        if "material_concrete_id" in df.columns
        else pd.Series("", index=df.index)
    )
    is_rc = material.eq("concrete") | (conc_id.ne("") & ~conc_id.isin({"nan", "none"}))
    if not is_rc.any():
        return passes

    from edca_code.scripts.code_checks.rc_beam import check_rc_beam

    unit_col = df["unit"].fillna("metric").str.strip().str.lower() if "unit" in df.columns else pd.Series("metric", index=df.index)

    for idx, row in df[is_rc].iterrows():
        try:
            bw = pd.to_numeric(pd.Series([row.get("beam_width")]), errors="coerce").iloc[0]
            bd = pd.to_numeric(pd.Series([row.get("beam_depth")]), errors="coerce").iloc[0]
            if pd.isna(bw) or pd.isna(bd) or float(bw) <= 0 or float(bd) <= 0:
                passes.loc[idx] = False
                continue
            b_m = _rc_section_dim_to_m(bw, row)
            h_m = _rc_section_dim_to_m(bd, row)
            if b_m is None or h_m is None:
                passes.loc[idx] = False
                continue
            row_line_load = (
                float(line_load_kn_m.loc[idx])
                if isinstance(line_load_kn_m, pd.Series)
                else float(line_load_kn_m)
            )
            result = check_rc_beam(
                h_m=h_m, b_m=b_m, L_m=span_m, n_ULS=row_line_load,
                log_messages=False,
            )
            passes.loc[idx] = bool(result.get("success")) and bool(result.get("deflection_pass", True))
        except Exception:
            logger.debug("[assembly] RC beam code check failed for row %s", idx, exc_info=True)
            passes.loc[idx] = False
    return passes


def _filter_beams_sw(
    df: pd.DataFrame,
    uls_area_load_kpa: float,
    *,
    secondary: bool = False,
    floor_row: pd.Series | None = None,
    steel_sls_checks: bool = True,
    steel_max_span_depth_ratio: float = 16.0,
    steel_moment_capacity_factor: float = 1.0,
    timber_moment_capacity_factor: float = 0.64,
    timber_fire_resistance_minutes: float = 60.0,
    steel_include_self_weight: bool = True,
    rc_span_depth_checks: bool = True,
    rc_max_span_depth_ratio: float = 12.0,
    permanent_action_factor: float = 1.35,
) -> pd.DataFrame:
    """Return the subset of beam rows whose moment and shear capacities meet the
    SW-adjusted demand derived from *uls_area_load_kpa* (kN/m²).

    Span and tributary width are read from the beam rows themselves
    (``eval_span_x_m`` / ``eval_span_y_m``), so no external geometry is needed.
    For a secondary beam, the tributary width comes from the floor-system support
    spacing where available rather than a generic half-bay assumption.
    Rows with null capacities are kept (conservative — they can't be checked).
    """
    df = _apply_timber_fire_prefilter(df, float(timber_fire_resistance_minutes or 0.0))

    if not {"moment_capacity", "shear_capacity"}.issubset(df.columns):
        return df  # can't check — pass through

    span = _safe_float_col(df, "eval_span_x_m",
           _safe_float_col(df, "demand_span_m", 0.0))
    trib = _safe_float_col(df, "eval_span_y_m",
           _safe_float_col(df, "demand_trib_width_m", 0.0))
    if secondary:
        # Secondary beams are intermediate support lines spaced along the
        # floor/slab x direction.  They span support-to-support in the
        # perpendicular y direction; spacing affects tributary width and count,
        # not the section's structural span.
        if floor_row is not None:
            sec_span = _secondary_beam_structural_span_from_floor(floor_row)
            if sec_span > 0:
                span = sec_span
        spacing, _ = _secondary_spacing_from_floor(floor_row, span) if floor_row is not None else (None, None)
        trib = float(spacing) if spacing and spacing > 0 else trib
    if span <= 0 or trib <= 0:
        return df  # geometry unknown — pass through

    # An explicit intended span is an eligibility boundary, not a carbon
    # preference. A long-span transfer family is not interchangeable with
    # ordinary short-span floor framing. Legacy transfer-labelled rows use a
    # conservative 75%-of-rated-span lower bound until source ranges exist.
    intended_min = (
        pd.to_numeric(df["intended_span_min_m"], errors="coerce").fillna(0.0)
        if "intended_span_min_m" in df.columns else pd.Series(0.0, index=df.index)
    )
    family_text = _series_str(df, "system_family", "") + " " + _series_str(df, "system_variant", "")
    max_span = (
        pd.to_numeric(df["max_span"], errors="coerce").fillna(0.0)
        if "max_span" in df.columns else pd.Series(0.0, index=df.index)
    )
    inferred_transfer_min = max_span * 0.75
    is_transfer = family_text.str.lower().str.contains("transfer", regex=False)
    intended_min = intended_min.where(intended_min.gt(0.0), inferred_transfer_min.where(is_transfer, 0.0))
    df = df[(intended_min.le(0.0)) | (span + 1e-9 >= intended_min)].copy()
    if df.empty:
        return df

    material = (
        df["material_family"].fillna("").astype(str).str.strip().str.lower()
        if "material_family" in df.columns
        else pd.Series("", index=df.index)
    )
    conc_id = (
        df["material_concrete_id"].fillna("").astype(str).str.strip().str.lower()
        if "material_concrete_id" in df.columns
        else pd.Series("", index=df.index)
    )
    is_rc = material.eq("concrete") | (conc_id.ne("") & ~conc_id.isin({"nan", "none"}))
    is_steel = material.eq("steel")

    base_line_load = uls_area_load_kpa * trib
    line_load = pd.Series(base_line_load, index=df.index, dtype="float64")
    if steel_include_self_weight and "steel_volume" in df.columns:
        steel_vol = _linear_volume_m2(df, "steel_volume").fillna(0.0)
        steel_sw_uls = permanent_action_factor * steel_vol * _STEEL_DENSITY_KG_M3 * _G_KN_PER_KG
        line_load = line_load + steel_sw_uls.where(is_steel, 0.0)
    if "concrete_volume" in df.columns:
        conc_vol = _linear_volume_m2(df, "concrete_volume").fillna(0.0)
        concrete_sw_uls = permanent_action_factor * conc_vol * _CONCRETE_UNIT_WEIGHT_KN_M3
        line_load = line_load + concrete_sw_uls.where(material.eq("concrete"), 0.0)

    moment_coeff = max(_BEAM_SIMPLE_MOMENT_COEFF, _BEAM_INTERIOR_SUPPORT_MOMENT_COEFF)
    M_dem = line_load * span ** 2 * moment_coeff
    V_dem = line_load * span * _BEAM_INTERIOR_SHEAR_COEFF

    m_cap = _moment_knm(df, "moment_capacity")
    v_cap = _force_kn(df, "shear_capacity")
    if steel_moment_capacity_factor > 0:
        m_cap = m_cap.where(~is_steel, m_cap * steel_moment_capacity_factor)
    # Timber catalog stores characteristic moment capacity (f_m,k × W_y).
    # Apply kmod/γM to convert to design capacity before comparing against
    # the ULS demand.  Default: kmod=0.8 (medium-duration), γM=1.25 → 0.64.
    is_timber = material.eq("timber")
    if timber_moment_capacity_factor > 0 and is_timber.any():
        m_cap = m_cap.where(~is_timber, m_cap * timber_moment_capacity_factor)

    generic_capacity_passes = (m_cap.isna() | m_cap.ge(M_dem)) & (v_cap.isna() | v_cap.ge(V_dem))
    rc_capacity_passes = _rc_beam_code_passes(df, span, line_load)
    passes = generic_capacity_passes.where(~is_rc, rc_capacity_passes)
    if rc_span_depth_checks and "beam_depth" in df.columns:
        depth_m = _section_depth_m(df, "beam_depth")
        min_depth = span / max(float(rc_max_span_depth_ratio or 12.0), 1.0)
        passes = passes & (~material.eq("concrete") | depth_m.isna() | depth_m.ge(min_depth))
    if steel_sls_checks and "beam_depth" in df.columns:
        depth_m = _section_depth_m(df, "beam_depth")
        min_depth = span / max(float(steel_max_span_depth_ratio or 16.0), 1.0)
        passes = passes & (~material.eq("steel") | depth_m.isna() | depth_m.ge(min_depth))
    filtered = df[passes]
    if filtered.empty:
        logger.debug(
            "[assembly] SW beam filter: no beams pass M_dem=%.1f-%.1f kNm / V_dem=%.1f-%.1f kN "
            "(uls=%.2f kPa, span=%.1f m, trib=%.1f m%s); relaxing SLS depth check",
            float(M_dem.min()), float(M_dem.max()), float(V_dem.min()), float(V_dem.max()),
            uls_area_load_kpa, span, trib,
            ", secondary" if secondary else "",
        )
        # Relax the SLS depth requirement but keep moment + shear: this prevents
        # structurally inadequate members (e.g. CHS 42.4) from being selected just
        # because they happen to be in the fallback pool.
        moment_shear_only = (
            generic_capacity_passes.where(~is_rc, rc_capacity_passes)
        )
        ms_filtered = df[moment_shear_only]
        if not ms_filtered.empty:
            return _rc_beam_selfweight_rebar_adjust(ms_filtered, span_m=span, trib_m=trib, floor_row=floor_row)
        return df.iloc[0:0]  # no structurally passing beams for this demand
    return _rc_beam_selfweight_rebar_adjust(filtered, span_m=span, trib_m=trib, floor_row=floor_row)


def _rc_beam_selfweight_rebar_adjust(
    df: pd.DataFrame, *, span_m: float, trib_m: float, floor_row: pd.Series | None,
) -> pd.DataFrame:
    """Re-derive RC beam rebar once the floor self-weight is known (repair 2026-12-04).

    The component stage sized RC beam reinforcement from superimposed dead +
    imposed load and the beam's own weight, because the floor system was not
    yet selected.  Here the characteristic permanent line load gains the
    selected floor's self-weight, the EC2 beam check is re-run at the actual
    span/tributary width of this role (primary or secondary), and any
    additional detailed rebar and its A1-A3 carbon are added.  Quantities are
    never reduced below the component-stage value.
    """
    if df is None or df.empty or floor_row is None or span_m <= 0 or trib_m <= 0:
        return df
    needed = {"rc_beam_b_m", "rc_beam_h_m", "rc_beam_f_ck_MPa", "rc_beam_f_yk_MPa",
              "rc_beam_sdl_kpa", "rc_beam_ll_kpa", "rc_beam_rebar_m3_per_m_used"}
    if not needed.issubset(df.columns):
        return df
    from edca_code.scripts.code_checks.rc_beam import check_rc_beam
    from edca_code.scripts.early_design_assumptions.reinforcement import BEAM_DETAILING_FACTOR

    floor_swt, _ = _floor_self_weight_kpa(floor_row)
    out = df.copy()
    for idx, row in out.iterrows():
        vals = {k: pd.to_numeric(pd.Series([row.get(k)]), errors="coerce").iloc[0] for k in needed}
        if any(pd.isna(v) for v in vals.values()) or vals["rc_beam_b_m"] <= 0 or vals["rc_beam_h_m"] <= 0:
            continue
        # EC2 re-derivation applies to metric (EC) rows only; imperial/ACI rows
        # store quantities in ft-based units and are designed under ACI 318.
        if str(row.get("unit", "metric") or "metric").strip().lower() in ("imperial", "ft"):
            continue
        b, h = float(vals["rc_beam_b_m"]), float(vals["rc_beam_h_m"])
        g_k = (float(vals["rc_beam_sdl_kpa"]) + float(floor_swt)) * trib_m + b * h * _CONCRETE_UNIT_WEIGHT_KN_M3
        q_k = float(vals["rc_beam_ll_kpa"]) * trib_m
        res = check_rc_beam(h_m=h, b_m=b, L_m=span_m, g_k=g_k, q_k=q_k,
                            f_ck_MPa=float(vals["rc_beam_f_ck_MPa"]),
                            f_yk_MPa=float(vals["rc_beam_f_yk_MPa"]), log_messages=False)
        out.at[idx, "rc_beam_assembly_g_k_kNm"] = g_k
        out.at[idx, "rc_beam_assembly_floor_swt_kpa"] = float(floor_swt)
        if not res.get("success"):
            out.at[idx, "rc_beam_assembly_rebar_status"] = "check_failed_quantity_not_rederived"
            continue
        need = (float(res.get("rebar_volume_m3_per_m", 0.0) or 0.0)
                + float(res.get("link_volume_m3_per_m", 0.0) or 0.0)) * BEAM_DETAILING_FACTOR
        used = float(vals["rc_beam_rebar_m3_per_m_used"])
        extra = max(need - used, 0.0)
        out.at[idx, "rc_beam_assembly_rebar_status"] = "rederived"
        out.at[idx, "rc_beam_assembly_extra_rebar_m3_per_m"] = extra
        if extra <= 0:
            continue
        comp_trib = pd.to_numeric(pd.Series([row.get("eval_span_y_m")]), errors="coerce").iloc[0]
        ec = pd.to_numeric(pd.Series([row.get("rc_beam_rebar_ec_a1a3_per_m3")]), errors="coerce").iloc[0]
        if "rebar_volume" in out.columns:
            out.at[idx, "rebar_volume"] = float(row.get("rebar_volume", 0.0) or 0.0) + extra
        if pd.notna(comp_trib) and comp_trib > 0:
            if "rebar_volume_per_m2" in out.columns and pd.notna(row.get("rebar_volume_per_m2")):
                out.at[idx, "rebar_volume_per_m2"] = float(row["rebar_volume_per_m2"]) + extra / comp_trib
            if pd.notna(ec):
                extra_c = extra / comp_trib * float(ec)
                for key in ("carbon_per_m2", "carbon_total_per_m2", "carbon_rebar_per_m2"):
                    if key in out.columns and pd.notna(row.get(key)):
                        out.at[idx, key] = float(row[key]) + extra_c
    return out


def _floor_is_monolithic_concrete(floor_row: pd.Series | None) -> bool:
    if floor_row is None:
        return False
    method = str(floor_row.get("construction_method", "") or "").strip().lower()
    material = str(floor_row.get("material_family", "") or "").strip().lower()
    return method == "cast_in_place" and material == "concrete"


def _apply_slab_overlap(beams: pd.DataFrame, floor_row: pd.Series | None) -> pd.DataFrame:
    """Remove the beam concrete that the floor slab already counts.

    RC beam rows carry the full rectangular b x h section, but beneath a
    cast-in-place slab the top ``t_eq`` of that section is slab concrete that
    the floor takeoff already includes.  The beam's concrete volume and
    concrete carbon per m2 are scaled by max(h - t_eq, 0) / h, where t_eq is
    the floor's own concrete volume per m2 (its solid-equivalent thickness;
    a smaller, conservative deduction for ribbed/waffle floors).  Rebar is not
    reduced.  Applied before selection so ranking sees the same quantity that
    is reported.  Pre-registered 2026-10-20, change C2.
    """
    if beams is None or beams.empty or not _floor_is_monolithic_concrete(floor_row):
        return beams
    t_eq = _row_float(floor_row, "concrete_volume_per_m2", 0.0)
    if not (math.isfinite(t_eq) and t_eq > 0) or "beam_depth" not in beams.columns:
        return beams
    is_rc = _series_str(beams, "material_family").eq("concrete")
    depth_m = _section_depth_m(beams, "beam_depth")
    valid = is_rc & depth_m.gt(0)
    if not valid.any():
        return beams
    out = beams.copy()
    keep = ((depth_m - t_eq).clip(lower=0.0) / depth_m).where(valid, 1.0).fillna(1.0)
    out["beam_slab_overlap_t_eq_m"] = float(t_eq)
    out["beam_slab_overlap_keep_fraction"] = keep
    if "carbon_concrete_per_m2" in out.columns:
        conc_c = pd.to_numeric(out["carbon_concrete_per_m2"], errors="coerce").fillna(0.0)
        removed_c = conc_c * (1.0 - keep)
        out["carbon_concrete_per_m2"] = conc_c - removed_c
        for col in ("carbon_per_m2", "carbon_total_per_m2"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce") - removed_c
    if "concrete_volume_per_m2" in out.columns:
        out["concrete_volume_per_m2"] = pd.to_numeric(out["concrete_volume_per_m2"], errors="coerce") * keep
    return out


def _filter_columns_sw(df: pd.DataFrame, uls_area_load_kpa: float) -> pd.DataFrame:
    """Return the subset of column rows whose axial capacity meets the
    SW-adjusted demand derived from *uls_area_load_kpa* (kN/m²).

    Tributary bay area and storey count are read from the column rows.
    Rows with null capacities are kept (conservative).
    """
    if "axial_capacity" not in df.columns and "axial_design_capacity_kn" not in df.columns:
        return df

    span_x  = _safe_float_col(df, "eval_span_x_m",
               _safe_float_col(df, "demand_span_m", 0.0))
    span_y  = _safe_float_col(df, "eval_span_y_m",
               _safe_float_col(df, "demand_trib_width_m", span_x))
    storeys = _safe_float_col(df, "demand_storeys", 1.0)
    bay_area = span_x * span_y
    if bay_area <= 0 or storeys <= 0:
        return df

    N_dem = uls_area_load_kpa * bay_area * storeys   # kN

    # Candidate evaluation supplies RC code capacity in kN.  Catalog capacity
    # remains valid for non-RC systems only; failed RC calculations must fail
    # closed rather than be rescued by that metadata.
    a_cap = (
        pd.to_numeric(df["axial_design_capacity_kn"], errors="coerce")
        if "axial_design_capacity_kn" in df.columns
        else _force_kn(df, "axial_capacity")
    )
    rc_failed = (
        _series_str(df, "axial_capacity_source").eq("rc_code_calculation_failed")
        if "axial_capacity_source" in df.columns else pd.Series(False, index=df.index)
    )
    passes = (a_cap.isna() | a_cap.ge(N_dem)) & ~rc_failed

    filtered = df[passes]
    if filtered.empty:
        logger.debug(
            "[assembly] SW column filter: no columns pass N_dem=%.0f kN "
            "(uls=%.2f kPa, bay=%.1f×%.1f m, %d storeys)",
            N_dem, uls_area_load_kpa, span_x, span_y, int(storeys),
        )
        return df.iloc[0:0]
    return filtered


def _catalogue_max_span_by_family(floors_df: pd.DataFrame) -> dict[str, float]:
    """Return the true catalogue max_span upper bound per system_family.

    Computed from the full input DataFrame before any filtering so that
    floor_at_catalogue_upper_bound reflects the actual top of the catalogue,
    not merely the maximum among surviving assemblies.
    """
    if floors_df is None or floors_df.empty:
        return {}
    if "system_family" not in floors_df.columns or "max_span" not in floors_df.columns:
        return {}
    spans = pd.to_numeric(floors_df["max_span"], errors="coerce")
    return (
        floors_df.assign(_span=spans)
        .groupby("system_family")["_span"]
        .max()
        .dropna()
        .to_dict()
    )


def build_assembly_rankings(
    floors_df: pd.DataFrame,
    beams_df: pd.DataFrame | None,
    columns_df: pd.DataFrame | None,
    laterals_df: pd.DataFrame | None,
    *,
    passing_only: bool = True,
    top_n_per_type: int | None = None,
    total_gfa_m2: float = 0.0,
    storey_height_m: float = 0.0,
    columns_by_floor: bool = True,
    moment_frame_columns: bool = False,
    steel_beam_sls_checks: bool = True,
    steel_beam_max_span_depth_ratio: float = 16.0,
    steel_secondary_beam_max_span_depth_ratio: float = 16.0,
    steel_primary_beam_moment_capacity_factor: float = 1.0,
    steel_secondary_beam_moment_capacity_factor: float = 1.0,
    steel_beam_moment_capacity_factor: float | None = None,
    steel_beam_include_self_weight: bool = True,
    timber_beam_moment_capacity_factor: float = 0.75,
    timber_fire_resistance_minutes: float = 60.0,
    rc_beam_span_depth_checks: bool = True,
    rc_beam_max_span_depth_ratio: float = 12.0,
    rc_secondary_beam_max_span_depth_ratio: float = 12.0,
    grid_config: dict[str, Any] | None = None,
    column_min_dimension_m: float = 0.0,
    column_below_grade_levels: int = 0,
    include_lateral_system: bool = True,
    strict_validation: bool = False,
    primary_beam_families: list[str] | None = None,
    primary_beam_variants: list[str] | None = None,
    primary_beam_material_families: list[str] | None = None,
    primary_beam_categories: list[str] | None = None,
    primary_beam_types: list[str] | None = None,
    secondary_beam_families: list[str] | None = None,
    secondary_beam_variants: list[str] | None = None,
    secondary_beam_material_families: list[str] | None = None,
    secondary_beam_categories: list[str] | None = None,
    secondary_beam_types: list[str] | None = None,
    secondary_beam_takeoff_mode: str = "normalized",
    mass_calibration_config: dict[str, Any] | None = None,
    include_mass_calibration_diagnostics: bool | None = None,
) -> pd.DataFrame:
    """Build assembly-level carbon rankings from per-component summary tables.

    Parameters
    ----------
    floors_df, beams_df, columns_df, laterals_df:
        Per-component ``summary_ranked_all`` DataFrames.
        Any of the non-floor DataFrames may be None / empty.
    passing_only:
        If True, only use variants where ``pass_overall == True``.
    top_n_per_type:
        If set, limit each structural type to the N lowest-carbon floor variants
        (useful to cap very large catalogs).
    strict_validation:
        If True, treat the contradictory state beam_requirements="none" +
        needs_secondary_beam=True as an error — that assembly is marked
        ineligible rather than silently coerced to beamless.
    primary_beam_families, primary_beam_variants, primary_beam_material_families,
    primary_beam_categories, primary_beam_types (and the secondary_beam_* equivalents):
        Optional SYSTEM_FILTERS restrictions — exact families/variants (narrow
        mode) and/or higher-level material_family/category/type (the normal
        quick-diagnostic interface; matches every current and future family in
        that bucket without naming exact IDs). Primary and secondary beams are
        both drawn from the same ``beams_df`` pool but at distinct points
        (the ``beams`` and ``sec_beams`` subsets below) — these are applied
        independently so a primary-beam restriction never leaks into the
        secondary-beam pool or vice versa.

    Returns
    -------
    pd.DataFrame
        One row per best (floor_type × beam_material × column_material) assembly,
        sorted by ``total_embodied_carbon_per_m2`` ascending.  Incomplete
        assemblies (missing required components) are also included but have
        assembly_complete=False and eligible_for_ranking=False.
    """
    # True catalogue upper bounds for span-boundary diagnostics (item 5).
    # Computed from the full unfiltered input so the bound reflects the actual
    # top of the catalogue, not merely the maximum among surviving assemblies.
    _secondary_takeoff_mode = str(secondary_beam_takeoff_mode or "normalized").strip().lower()
    if _secondary_takeoff_mode not in {"normalized", "explicit_fixed_area"}:
        raise ValueError("secondary_beam_takeoff_mode must be 'normalized' or 'explicit_fixed_area'")
    _floor_catalogue_max_span = _catalogue_max_span_by_family(floors_df)

    floors   = _prep(floors_df,   "floor",   passing_only)
    beams    = _prep(beams_df,    "beam",    passing_only)
    beams    = _filter_beam_pool(
        beams,
        families=primary_beam_families, variants=primary_beam_variants,
        material_families=primary_beam_material_families,
        categories=primary_beam_categories, types=primary_beam_types,
    )
    # Secondary beams are sized for half the tributary width (each beam carries
    # slab_span/2 when a mid-span secondary splits the bay), so use the
    # secondary-specific pass flags when available.
    sec_beams = _prep_secondary_beams(beams_df, passing_only)
    sec_beams = _filter_beam_pool(
        sec_beams,
        families=secondary_beam_families, variants=secondary_beam_variants,
        material_families=secondary_beam_material_families,
        categories=secondary_beam_categories, types=secondary_beam_types,
    )
    # Columns are selected storey-by-storey below.  Do not pre-filter on the
    # whole-building axial pass flag here, because upper storeys may correctly
    # use smaller variants that would fail the ground-floor cumulative load.
    columns  = _prep(columns_df,  "column",  passing_only=False)
    laterals = _prep(laterals_df, "lateral", passing_only) if include_lateral_system else pd.DataFrame()

    # Best lateral overall (lowest carbon — used across all assemblies)
    best_lateral = _best_row(laterals)

    # All available beam and column material families from the passing catalogs
    beam_materials: list[str] = (
        sorted(beams["material_family"].dropna().unique().tolist()) if not beams.empty else []
    )
    col_materials: list[str] = (
        sorted(columns["material_family"].dropna().unique().tolist()) if not columns.empty else []
    )

    rows: list[dict[str, Any]] = []

    if steel_beam_moment_capacity_factor is not None:
        steel_primary_beam_moment_capacity_factor = float(steel_beam_moment_capacity_factor)
        steel_secondary_beam_moment_capacity_factor = float(steel_beam_moment_capacity_factor)

    # Pre-index subsets by material_family so the inner loop doesn't re-filter on every iteration.
    # _prep() already lowercases material_family so equality comparisons work directly.
    col_by_mat: dict[str, pd.DataFrame] = (
        {mat: columns[columns["material_family"] == mat] for mat in col_materials}
        if not columns.empty else {}
    )
    beam_by_mat: dict[str, pd.DataFrame] = (
        {mat: beams[beams["material_family"] == mat] for mat in beam_materials}
        if not beams.empty else {}
    )
    sec_beam_by_mat: dict[str, pd.DataFrame] = (
        {mat: sec_beams[sec_beams["material_family"] == mat] for mat in beam_materials}
        if not sec_beams.empty else {}
    )

    if floors.empty:
        logger.warning("No passing floor variants found; skipping assembly ranking.")
        return pd.DataFrame()

    floors = floors.copy()
    floors["_floor_support_mode"] = floors.apply(_floor_support_mode, axis=1)

    # ── Worst-case SW-adjusted ULS load across steel-compatible floor options ──
    # Steel-frame columns are conventionally reused unchanged across the
    # different floor-infill options being compared in a single design
    # exercise (the same steel frame carries whichever floor system is
    # tested), so they should be sized for the heaviest floor option
    # actually paired with steel framing at this span, not re-optimised down
    # for each lighter floor system's own self-weight the way per-floor RC
    # column design already is. Scope this to floor systems whose own
    # material_family is precast/composite/timber (the lightweight/infill
    # systems steel frames are practically built to carry -- hollowcore,
    # composite deck, CLT). Poured-in-place RC floor systems
    # (material_family == "concrete") are excluded even though the code's
    # exploratory beam/column cross-product technically also tries them with
    # steel beams: an RC-native slab paired with a steel frame is not a real
    # design option and its much heavier self-weight must not set the steel
    # column's worst case (this over-broad scoping was tried and reverted;
    # see git history / NEXT_ACTIONS.md).
    _max_sw_uls_steel_floors = 0.0
    for _, _grp in floors.groupby(
        [
            _col(floors, "floor_category", "category"),
            _col(floors, "floor_type", "type"),
            "_floor_support_mode",
        ],
        dropna=True,
    ):
        _bf = _grp.sort_values("carbon_per_m2").iloc[0]
        _bf_material = str(_bf.get("material_family", "") or "").strip().lower()
        if _bf_material not in {"precast", "composite", "timber"}:
            continue
        _bf_swt, _ = _floor_self_weight_kpa(_bf)
        _bf_loads = area_design_loads_from_floor_row(
            _bf, structural_floor_self_weight_kpa=_bf_swt
        )
        _bf_sw_uls = _bf_loads.uls_total_kpa
        _max_sw_uls_steel_floors = max(_max_sw_uls_steel_floors, _bf_sw_uls)

    for (floor_cat, floor_type, floor_support_mode), grp in floors.groupby(
        [
            _col(floors, "floor_category", "category"),
            _col(floors, "floor_type", "type"),
            "_floor_support_mode",
        ],
        dropna=True,
    ):
        # Multiple floor sub-variants within one (category, type, support_mode)
        # group commonly share an exactly-tied carbon_per_m2 -- e.g. different
        # load-rating rows of the same physical product/depth, whose material
        # volume (and therefore carbon) does not depend on which load rating is
        # tabulated. carbon_per_m2 alone is not a complete ranking key in that
        # case; sort_values' default "quicksort" is not stable, so which tied
        # row lands first is not well-defined. Break ties on the row's own
        # canonical variant ID (the same system_variant/floor_variant_id
        # fallback preference already used throughout this file, e.g. line 252)
        # so selection is deterministic regardless of the tied rows' original
        # order, and does not depend on reference mass, observation, or
        # case-study identity.
        _tie_break_col = grp["system_variant"] if "system_variant" in grp.columns else (
            grp["floor_variant_id"] if "floor_variant_id" in grp.columns else None
        )
        if _tie_break_col is not None:
            _sort_grp = grp.assign(_variant_tie_break=_tie_break_col.astype(str))
            floor_variants_all = _sort_grp.sort_values(
                ["carbon_per_m2", "_variant_tie_break"], kind="mergesort"
            ).drop(columns=["_variant_tie_break"])
        else:
            floor_variants_all = grp.sort_values("carbon_per_m2", kind="mergesort")
        first_req = _parse_beam_requirements(floor_variants_all.iloc[0])
        # Prefer full-span variants only for systems whose support rules do not
        # inherently require secondary beams.  For systems such as two-way slabs
        # with beam_requirements="secondary", the secondary-supported panel is
        # the intended design mode; forcing a full-bay slab here oversizes it.
        if first_req != "secondary" and "needs_secondary_beam" in floor_variants_all.columns:
            full_span = floor_variants_all[
                ~floor_variants_all["needs_secondary_beam"].fillna(False).astype(bool)
            ]
        else:
            full_span = floor_variants_all
        floor_variants = full_span if not full_span.empty else floor_variants_all
        if top_n_per_type:
            floor_variants = floor_variants.head(top_n_per_type)

        best_floor = floor_variants.iloc[0] if not floor_variants.empty else None
        if best_floor is None:
            continue

        # ── SW-adjusted ULS area load for beam / column sizing ──────────────
        # The component demand already contains the project SDL/LL combination.
        # Add structural floor self-weight exactly once for member sizing:
        # ``swt`` when available, otherwise material-volume × canonical density.
        # Primary beams use the same self-weight source as secondary beams
        # (_floor_self_weight_kpa, with the material-volume fallback) so that
        # floor systems without a populated catalogue ``swt`` field (e.g. CLT
        # panels, which record mass via timber_volume instead) still carry
        # their self-weight into primary-beam sizing, not just secondary.
        _recorded_floor_swt, _recorded_floor_swt_source = _floor_self_weight_kpa(best_floor)
        _secondary_floor_swt, _secondary_floor_swt_source = _recorded_floor_swt, _recorded_floor_swt_source
        _area_loads = area_design_loads_from_floor_row(
            best_floor, structural_floor_self_weight_kpa=_recorded_floor_swt
        )
        _demand_factored = float(best_floor.get("demand_factored_load_kpa", 0.0) or 0.0)
        _sw_uls = _area_loads.uls_total_kpa
        _beam_uls = _sw_uls
        _secondary_beam_uls = _sw_uls
        if _recorded_floor_swt > 0:
            logger.debug(
                "[assembly] %s/%s: code=%s floor swt=%.2f kN/m² (raw=%.2f kg/m²) "
                "→ SW-adjusted ULS=%.2f kPa (input demand_factored=%.2f)",
                floor_cat, floor_type, _area_loads.code_family, _recorded_floor_swt,
                float(best_floor.get("swt", 0.0) or 0.0), _sw_uls, _demand_factored,
            )

        # Determine beam requirements from the best floor variant
        beam_req = _parse_beam_requirements(best_floor)
        needs_primary   = beam_req in ("primary", "secondary")
        needs_sec_inherent = beam_req == "secondary"

        # Span-extension secondary beam: floor can't reach full bay
        floor_needs_sec_span = bool(best_floor.get("needs_secondary_beam", False))

        # If the floor physically cannot span the bay without support,
        # it needs beams regardless of its beam_requirements declaration —
        # unless the system is explicitly beamless (flat slab / PT flat plate).
        if floor_needs_sec_span and beam_req != "none":
            needs_primary = True

        # Determine which beam materials to iterate over
        iter_beam_mats: list[str | None] = beam_materials if needs_primary else [None]

        for beam_mat in iter_beam_mats:
            for col_mat in col_materials:
                floor_type_norm = str(floor_type or "").strip().lower()
                if floor_type_norm in _PT_FLOOR_TYPES:
                    if col_mat not in {"concrete", "steel"}:
                        continue
                    if beam_mat is not None and beam_mat not in {"concrete", "steel"}:
                        continue
                # Steel beam frames use steel columns; RC concrete columns are
                # structurally incompatible with composite steel frames.
                if beam_mat == "steel" and col_mat != "steel":
                    continue
                # ── Per-combination completion tracking (items 1, 2, 6) ──────
                # Track whether each required component found a feasible candidate.
                # Incomplete assemblies are appended as ineligible rows rather than
                # silently skipped, so failures remain traceable in the output.
                _assembly_complete = True
                _assembly_rejection_reason = ""
                _col_status = "selected"
                _beam_status = "not_required"
                _sec_beam_status = "not_required"

                # --- Column ---
                col_subset = col_by_mat.get(col_mat, pd.DataFrame())
                _col_span_override = float(_grid_value(grid_config, "column_span_m") or 0.0)
                _col_uls_load = _sw_uls
                if col_mat == "steel":
                    _col_uls_load = max(_col_uls_load, _max_sw_uls_steel_floors)
                col_design = _select_column_schedule(
                    col_subset,
                    _col_uls_load,
                    best_floor=best_floor,
                    total_gfa_m2=total_gfa_m2,
                    columns_by_floor=columns_by_floor,
                    moment_frame_columns=moment_frame_columns,
                    storey_height_m_override=storey_height_m,
                    column_span_m_override=_col_span_override,
                    grid_config=grid_config,
                    column_min_dimension_m=column_min_dimension_m,
                    column_below_grade_levels=column_below_grade_levels,
                )
                best_col = col_design.get("representative")
                if best_col is None:
                    _col_status = "no_feasible_candidate"
                    _assembly_complete = False
                    _assembly_rejection_reason = f"column:{col_mat}:no_feasible_candidate"

                # --- Primary beam ---
                best_beam: pd.Series | None = None
                if _assembly_complete and needs_primary and beam_mat and not beams.empty:
                    _beam_status = "no_feasible_candidate"  # optimistic default; updated if found
                    beam_subset = beam_by_mat.get(beam_mat, pd.DataFrame())
                    beam_subset = _exclude_column_labeled_rows(beam_subset)
                    if "can_be_primary" in beam_subset.columns:
                        eligible = beam_subset[beam_subset["can_be_primary"].fillna(True).astype(bool)]
                        if not eligible.empty:
                            beam_subset = eligible
                    # Re-filter beams against SW-adjusted moment/shear demand.
                    if _beam_uls > 0 and not beam_subset.empty:
                        beam_subset = _filter_beams_sw(
                            beam_subset,
                            _beam_uls,
                            secondary=False,
                            floor_row=best_floor,
                            steel_sls_checks=steel_beam_sls_checks,
                            steel_max_span_depth_ratio=steel_beam_max_span_depth_ratio,
                            steel_moment_capacity_factor=steel_primary_beam_moment_capacity_factor,
                            timber_moment_capacity_factor=timber_beam_moment_capacity_factor,
                            steel_include_self_weight=steel_beam_include_self_weight,
                            rc_span_depth_checks=rc_beam_span_depth_checks,
                            rc_max_span_depth_ratio=rc_beam_max_span_depth_ratio,
                            timber_fire_resistance_minutes=timber_fire_resistance_minutes,
                            permanent_action_factor=_area_loads.permanent_factor,
                        )
                    beam_subset = _apply_slab_overlap(beam_subset, best_floor)
                    best_beam = _best_row(beam_subset)
                    if best_beam is None:
                        _assembly_complete = False
                        _assembly_rejection_reason = f"beam:{beam_mat}:no_feasible_candidate"
                    else:
                        _beam_status = "selected"

                # --- Secondary beam (inherent requirement OR span extension) ---
                # Uses sec_beam_by_mat which is filtered on pass_overall_secondary
                # (half-trib demand), so a lighter variant can be selected here
                # compared to the primary beam catalog.
                best_sec_beam: pd.Series | None = None
                if _assembly_complete and (needs_sec_inherent or floor_needs_sec_span) and beam_mat:
                    _sec_beam_status = "no_feasible_candidate"
                    sec_pool = sec_beam_by_mat if sec_beam_by_mat else beam_by_mat
                    sec_subset = sec_pool.get(beam_mat, pd.DataFrame())
                    if sec_subset.empty:
                        # Fall back to primary beam pool if secondary-specific pool is empty
                        sec_subset = beam_by_mat.get(beam_mat, pd.DataFrame())
                    sec_subset = _exclude_column_labeled_rows(sec_subset)
                    if "can_be_secondary" in sec_subset.columns:
                        eligible = sec_subset[sec_subset["can_be_secondary"].fillna(True).astype(bool)]
                        if not eligible.empty:
                            sec_subset = eligible
                    # Secondary beam demand uses the selected floor system's
                    # support spacing as tributary width.
                    if _secondary_beam_uls > 0 and not sec_subset.empty:
                        sec_subset = _filter_beams_sw(
                            sec_subset,
                            _secondary_beam_uls,
                            secondary=True,
                            floor_row=best_floor,
                            steel_sls_checks=steel_beam_sls_checks,
                            steel_max_span_depth_ratio=steel_secondary_beam_max_span_depth_ratio,
                            steel_moment_capacity_factor=steel_secondary_beam_moment_capacity_factor,
                            timber_moment_capacity_factor=timber_beam_moment_capacity_factor,
                            steel_include_self_weight=steel_beam_include_self_weight,
                            rc_span_depth_checks=rc_beam_span_depth_checks,
                            rc_max_span_depth_ratio=rc_secondary_beam_max_span_depth_ratio,
                            timber_fire_resistance_minutes=timber_fire_resistance_minutes,
                            permanent_action_factor=_area_loads.permanent_factor,
                        )
                    sec_subset = _apply_slab_overlap(sec_subset, best_floor)
                    best_sec_beam = _best_row(sec_subset)
                    if best_sec_beam is None:
                        _assembly_complete = False
                        _assembly_rejection_reason = f"sec_beam:{beam_mat}:no_feasible_candidate"
                    else:
                        _sec_beam_status = "selected"

                # ── Strict-mode check for beam_requirements="none" + needs_secondary_beam (item 7) ──
                if strict_validation and beam_req == "none" and floor_needs_sec_span:
                    _assembly_complete = False
                    _assembly_rejection_reason = (
                        "strict:beam_requirements=none:needs_secondary_beam=True — "
                        "contradictory state; assembly is invalid"
                    )

                # ── Append incomplete assembly and skip full calculation ───────
                if not _assembly_complete:
                    rows.append({
                        "structural_class": _assembly_family_label(
                            floor_cat, floor_type, beam_mat, col_mat
                        ),
                        "floor_category":      floor_cat,
                        "floor_type":          floor_type,
                        "floor_support_mode":  floor_support_mode,
                        "beam_material":       beam_mat,
                        "column_material":     col_mat,
                        "assembly_family":     _assembly_family_label(floor_cat, floor_type, beam_mat, col_mat),
                        "floor_variant":       best_floor.get("system_variant", best_floor.get("floor_variant_id")),
                        "floor_family":        best_floor.get("system_family", best_floor.get("floor_family_id")),
                        "beam_variant":        None,
                        "secondary_beam_variant": None,
                        "column_variant":      None,
                        # completeness fields
                        "assembly_complete":         False,
                        "eligible_for_ranking":      False,
                        "assembly_rejection_reason": _assembly_rejection_reason,
                        # component status
                        "floor_component_status":     "selected",
                        "beam_component_status":      _beam_status,
                        "sec_beam_component_status":  _sec_beam_status,
                        "column_component_status":    _col_status,
                        "lateral_component_status":   "not_required",
                        # all quantities NaN for incomplete assembly
                        "total_embodied_carbon_per_m2": float("nan"),
                        "floor_carbon_per_m2":          float(best_floor.get("carbon_per_m2", float("nan"))),
                        "beam_carbon_per_m2":           float("nan"),
                        "secondary_beam_carbon_per_m2": float("nan"),
                        "column_carbon_per_m2":         float("nan"),
                        **_fire_diag(best_beam, "beam"),
                        **_fire_diag(best_sec_beam, "secondary_beam"),
                    })
                    continue

                # _beam_layout_factors needs the primary-direction BAY span (the
                # dimension the secondary-beam count/spacing scales with), not the
                # floor system's own intrinsic panel-span rating. best_floor's
                # eval_span_x_m/demand_span_m is the latter and is constant across
                # design options for a given floor catalogue row (e.g. always 6.6m
                # for klh_floor_5s_120mm_tl_9), even when the actual evaluated bay
                # span is 7.5m or 9.0m. best_beam carries the correct, per-design-
                # option eval_span_x_m (it varies 6.6/7.5/9.0 across Warneford
                # spans), so use it to override the floor row's span for layout
                # purposes only.
                _layout_floor_row = best_floor
                if best_beam is not None:
                    _beam_span_x = _row_float(best_beam, "eval_span_x_m", _row_float(best_beam, "demand_span_m"))
                    if _beam_span_x > 0:
                        _layout_floor_row = best_floor.copy()
                        _layout_floor_row["eval_span_x_m"] = _beam_span_x

                _layout = _beam_layout_factors(
                    _layout_floor_row,
                    total_gfa_m2,
                    needs_primary=best_beam is not None,
                    needs_secondary=best_sec_beam is not None,
                    grid_config=grid_config,
                )
                # secondary_spacing_status is always None now — every floor
                # system (including composite decks) resolves a spacing from
                # max_span (see _secondary_spacing_from_floor). Retained as an
                # output field for schema stability only.
                _sec_spacing_status = _layout.get("secondary_spacing_status")

                _primary_factor = float(_layout["primary_beam_layout_factor"] or 0.0)
                _secondary_factor = float(_layout["secondary_beam_layout_factor"] or 0.0)
                _perimeter_factor = float(_layout["perimeter_beam_layout_factor"] or 0.0)
                _beam_bays_x = int(_layout["beam_bays_x"] or 0)
                _orthogonal_grid_factor = (
                    ((_beam_bays_x + 1.0) / _beam_bays_x)
                    if _beam_bays_x > 0
                    else _perimeter_factor
                )
                # Beam-and-column frames need primary-sized beams on the
                # orthogonal column grid as well. Secondary beams remain infill
                # members between those primary lines.
                _topology = str(best_floor.get("framing_topology", "") or "").strip().lower()
                _is_two_way_frame = (
                    str(beam_mat or "").strip().lower() in {"steel", "concrete"}
                    and _topology != "one_way_primary_band"
                )
                if best_sec_beam is not None:
                    if _is_two_way_frame:
                        # Orthogonal column-line beams (y-direction) are primary-sized;
                        # fold them into primary_factor, not secondary_factor.
                        _primary_factor += _orthogonal_grid_factor
                    else:
                        # For timber: rim/edge beams are secondary-weight purlins,
                        # not primary GLBs.  Fold them into secondary_factor.
                        _secondary_factor += _perimeter_factor
                else:
                    _primary_factor += (
                        _orthogonal_grid_factor
                        if _is_two_way_frame
                        else _perimeter_factor
                    )
                _n_sec = int(_layout["n_secondary_beams"] or 0)
                _secondary_takeoff = {
                    "physical_segments": 0,
                    "physical_length_m": 0.0,
                    "normalized_length_m": 0.0,
                    "takeoff_ratio": 1.0,
                }
                if best_sec_beam is not None:
                    _area_per_floor = total_gfa_m2 / max(_row_float(best_floor, "demand_storeys", 1.0), 1.0)
                    _secondary_takeoff = secondary_member_takeoff_summary(
                        area_m2=_area_per_floor,
                        bay_x_m=float(_layout["beam_bays_x"] and _beam_span_x or _row_float(best_floor, "demand_span_m")),
                        bay_y_m=float(_layout["secondary_beam_span_m"] or 0.0),
                        interior_lines_per_bay=_n_sec,
                    )
                    if _secondary_takeoff_mode == "explicit_fixed_area":
                        _secondary_factor *= float(_secondary_takeoff["takeoff_ratio"])
                _secondary_design_tributary_m = (
                    float(_layout["secondary_beam_spacing_m"] or 0.0)
                    if best_sec_beam is not None
                    else 0.0
                )
                _secondary_design_line_load = (
                    _secondary_beam_uls * _secondary_design_tributary_m
                    if _secondary_beam_uls > 0 and _secondary_design_tributary_m > 0
                    else float("nan")
                )

                # --- Carbon totals ---
                floor_c    = float(best_floor["carbon_per_m2"])
                beam_c     = float(best_beam["carbon_per_m2"]) * _primary_factor if best_beam is not None else 0.0
                sec_beam_c = float(best_sec_beam["carbon_per_m2"]) * _secondary_factor if best_sec_beam is not None else 0.0
                col_c      = float(col_design.get("carbon_per_m2", 0.0) or 0.0)
                lat_c      = float(best_lateral["carbon_per_m2"]) if best_lateral  is not None else 0.0
                total_c    = floor_c + beam_c + sec_beam_c + col_c + lat_c

                # --- Per-component material-category carbon, volume, and mass ---
                _mat_cats  = ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]
                _vol_mats  = ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]
                _mass_mats = ["structural_steel", "rebar", "pt"]
                _comp_sources: list[tuple[str, pd.Series | None]] = [
                    ("floor",    best_floor),
                    ("beam",     best_beam),
                    ("sec_beam", best_sec_beam),
                    ("column",   best_col),
                    ("lateral",  best_lateral),
                ]
                # Component status (item 2): all required components are selected here
                # (incomplete assemblies were caught above and already appended).
                _comp_status: dict[str, str] = {
                    "floor":    "selected",
                    "beam":     _beam_status,      # "selected" or "not_required"
                    "sec_beam": _sec_beam_status,  # "selected" or "not_required"
                    "column":   _col_status,       # always "selected" here
                    "lateral":  "selected" if best_lateral is not None else "not_required",
                }
                comp_mat: dict[str, Any] = {}
                mat_totals:  dict[str, float] = {m: 0.0 for m in _mat_cats}
                vol_totals:  dict[str, float] = {m: 0.0 for m in _vol_mats}
                mass_totals: dict[str, float] = {m: 0.0 for m in _mass_mats}
                _mat_id_cols = {
                    "concrete": "material_concrete_id",
                    "structural_steel": "material_steel_id",
                    "rebar": "material_rebar_id",
                    "pt": "material_pt_id",
                    "timber": "material_timber_id",
                    "screed": "material_screed_id",
                }
                for comp_prefix, src in _comp_sources:
                    comp_mat[f"{comp_prefix}_component_status"] = _comp_status[comp_prefix]
                    _not_required = _comp_status[comp_prefix] == "not_required"
                    if comp_prefix == "beam":
                        _qty_mult = _primary_factor
                    elif comp_prefix == "sec_beam":
                        _qty_mult = _secondary_factor
                    else:
                        _qty_mult = 1.0
                    for mat, src_col in _mat_id_cols.items():
                        if comp_prefix == "column":
                            raw_id = best_col.get(src_col) if best_col is not None and src_col in best_col.index else None
                        elif src is not None and src_col in src.index:
                            raw_id = src.get(src_col)
                        else:
                            raw_id = None
                        raw_id_s = str(raw_id or "").strip()
                        if raw_id_s.lower() in {"", "nan", "none"}:
                            raw_id_s = ""
                        comp_mat[f"{comp_prefix}_{mat}_material_id"] = raw_id_s
                    for mat in _mat_cats:
                        src_col = f"carbon_{mat}_per_m2"
                        if comp_prefix == "column":
                            val = float(col_design.get(src_col, 0.0) or 0.0)
                        else:
                            val = float(src.get(src_col, 0.0) or 0.0) * _qty_mult if src is not None else 0.0
                        comp_mat[f"{comp_prefix}_carbon_{mat}_per_m2"] = val
                        mat_totals[mat] += val
                    for mat in _vol_mats:
                        src_col = f"{mat}_volume_per_m2"
                        if comp_prefix == "column":
                            val = float(col_design.get(src_col, 0.0) or 0.0)
                        elif src is not None:
                            val = float(src.get(src_col, 0.0) or 0.0) * _qty_mult
                        else:
                            # not_required: use NaN so downstream can distinguish
                            # "no component" from "component with zero volume"
                            comp_mat[f"{comp_prefix}_{mat}_volume_per_m2"] = float("nan") if _not_required else 0.0
                            continue
                        comp_mat[f"{comp_prefix}_{mat}_volume_per_m2"] = val
                        vol_totals[mat] += val
                    for mat in _mass_mats:
                        src_col = f"{mat}_mass_per_m2"
                        if comp_prefix == "column":
                            val = float(col_design.get(src_col, 0.0) or 0.0)
                        elif src is not None:
                            val = float(src.get(src_col, 0.0) or 0.0) * _qty_mult
                        else:
                            comp_mat[f"{comp_prefix}_{mat}_mass_per_m2"] = float("nan") if _not_required else 0.0
                            continue
                        comp_mat[f"{comp_prefix}_{mat}_mass_per_m2"] = val
                        mass_totals[mat] += val
                # Totals per m² across all components
                for mat in _vol_mats:
                    comp_mat[f"total_{mat}_volume_per_m2"] = vol_totals[mat]
                for mat in _mass_mats:
                    comp_mat[f"total_{mat}_mass_per_m2"] = mass_totals[mat]
                # Absolute building totals (per_m² × GFA)
                if total_gfa_m2 > 0:
                    for mat in _vol_mats:
                        comp_mat[f"total_{mat}_volume_m3"] = vol_totals[mat] * total_gfa_m2
                    for mat in _mass_mats:
                        comp_mat[f"total_{mat}_mass_kg"] = mass_totals[mat] * total_gfa_m2

                # Density-derived mass for volume-based materials (no pre-computed mass field)
                # Preserve NaN for not_required components (item 2).
                _density_kg_m3 = {"concrete": 2400.0, "timber": 500.0, "screed": 1800.0}
                for comp_prefix, _ in _comp_sources:
                    _not_req = _comp_status.get(comp_prefix, "selected") == "not_required"
                    for mat, density in _density_kg_m3.items():
                        vol = comp_mat.get(f"{comp_prefix}_{mat}_volume_per_m2", 0.0)
                        if _not_req and (vol != vol):  # NaN check: nan != nan
                            comp_mat[f"{comp_prefix}_{mat}_mass_per_m2"] = float("nan")
                        else:
                            comp_mat[f"{comp_prefix}_{mat}_mass_per_m2"] = (vol or 0.0) * density
                for mat, density in _density_kg_m3.items():
                    total_vol = vol_totals.get(mat, 0.0)
                    comp_mat[f"total_{mat}_mass_per_m2"] = total_vol * density
                    if total_gfa_m2 > 0:
                        comp_mat[f"total_{mat}_mass_kg"] = total_vol * density * total_gfa_m2

                # --- Typology-level empirical mass calibration ------------------
                # Strictly a post-processing step: analytical quantities above are
                # already final (loads, code checks, catalog eligibility, section
                # selection are all untouched).
                #
                # ARCHITECTURE: the pre-existing `{comp}_{mat}_mass_per_m2` /
                # `total_{mat}_mass_per_m2` / `total_{mat}_mass_kg` fields are the
                # RAW ANALYTICAL quantity and are NEVER written to by this block --
                # not even when calibration is enabled. Three new, independent
                # fields are added per component/material instead:
                #   ..._analytical_mass_per_m2  (== the raw field, copied verbatim)
                #   ..._adjusted_mass_per_m2    (analytical * factor, computed
                #                                 exactly once)
                #   ..._effective_mass_per_m2   (= adjusted if calibration is
                #                                 enabled, else analytical -- this
                #                                 is the field downstream
                #                                 aggregation must read)
                # Per-material totals mirror the same three-way split, computed
                # by summing the CHILD adjusted/effective values -- never by
                # multiplying an already-adjusted total a second time.
                # Entirely inert (all three fields numerically equal, effective ==
                # analytical) when mass_calibration_config is None -- the default
                # for every existing caller. See
                # setup/calibration/typology_mass_simplified_corrected_v1.yaml.
                _cal_enabled = bool(mass_calibration_config)
                _cal_totals_analytical: dict[str, float] = {m: 0.0 for m in _mat_cats}
                _cal_totals_adjusted: dict[str, float] = {m: 0.0 for m in _mat_cats}
                _cal_totals_effective: dict[str, float] = {m: 0.0 for m in _mat_cats}
                for comp_prefix, _src in _comp_sources:
                    _beam_role = None
                    _beam_category = None
                    _column_category = None
                    if comp_prefix in ("beam", "sec_beam"):
                        _bb = best_beam if comp_prefix == "beam" else best_sec_beam
                        if _bb is not None:
                            _beam_category = _bb.get("beam_category")
                            _beam_role = _bb.get("beam_role")
                    elif comp_prefix == "column" and best_col is not None:
                        _column_category = best_col.get("column_category")
                    for mat in _mat_cats:
                        _key = f"{comp_prefix}_{mat}_mass_per_m2"
                        _analytical = comp_mat.get(_key, 0.0)
                        if _analytical != _analytical:  # NaN: not_required component
                            continue
                        _group = _mass_calibration.classify_typology_group(
                            comp_prefix=comp_prefix,
                            material=mat,
                            floor_category=floor_cat,
                            floor_type=floor_type,
                            beam_category=_beam_category,
                            beam_role=_beam_role,
                            column_category=_column_category,
                            material_family=(beam_mat if comp_prefix in ("beam", "sec_beam") else col_mat if comp_prefix == "column" else None),
                            supported_floor_category=floor_cat,
                            supported_floor_type=floor_type,
                            supporting_beam_material_family=beam_mat,
                            supporting_column_material_family=col_mat,
                        )
                        _cal_result = _mass_calibration.apply_calibration(
                            _analytical, _group, mass_calibration_config,
                            include_diagnostics_only=include_mass_calibration_diagnostics,
                        )
                        _effective = _cal_result.adjusted_mass if _cal_enabled else _analytical
                        _prefix = f"{comp_prefix}_{mat}_"
                        comp_mat[f"{_prefix}analytical_mass_per_m2"] = _analytical
                        comp_mat[f"{_prefix}adjusted_mass_per_m2"] = _cal_result.adjusted_mass
                        comp_mat[f"{_prefix}effective_mass_per_m2"] = _effective
                        comp_mat[f"{_prefix}calibration_group"] = _cal_result.calibration_group
                        comp_mat[f"{_prefix}calibration_factor"] = _cal_result.factor
                        comp_mat[f"{_prefix}calibration_status"] = _cal_result.factor_status
                        comp_mat[f"{_prefix}calibration_version"] = _cal_result.calibration_version
                        _cal_totals_analytical[mat] += _analytical
                        _cal_totals_adjusted[mat] += _cal_result.adjusted_mass
                        _cal_totals_effective[mat] += _effective
                # Combined totals recomputed from the (already adjusted/effective)
                # children -- never by re-multiplying a total that already
                # consists of adjusted components.
                for mat in _mat_cats:
                    comp_mat[f"total_{mat}_analytical_mass_per_m2"] = _cal_totals_analytical[mat]
                    comp_mat[f"total_{mat}_adjusted_mass_per_m2"] = _cal_totals_adjusted[mat]
                    comp_mat[f"total_{mat}_effective_mass_per_m2"] = _cal_totals_effective[mat]
                    if total_gfa_m2 > 0:
                        comp_mat[f"total_{mat}_analytical_mass_kg"] = _cal_totals_analytical[mat] * total_gfa_m2
                        comp_mat[f"total_{mat}_adjusted_mass_kg"] = _cal_totals_adjusted[mat] * total_gfa_m2
                        comp_mat[f"total_{mat}_effective_mass_kg"] = _cal_totals_effective[mat] * total_gfa_m2
                comp_mat["mass_calibration_enabled"] = _cal_enabled
                comp_mat["mass_calibration_version"] = (
                    mass_calibration_config.get("calibration_version", "unknown")
                    if mass_calibration_config else "none"
                )
                comp_mat["mass_calibration_diagnostics_included"] = bool(
                    include_mass_calibration_diagnostics
                    if include_mass_calibration_diagnostics is not None
                    else (mass_calibration_config or {}).get("include_diagnostics_only_default", False)
                )

                # --- Structural class label (verbose) ---
                floor_meta = _mock_family(
                    material_family=best_floor.get("material_family"),
                    floor_category=floor_cat,
                    floor_type=floor_type,
                )
                beam_meta = _mock_family(
                    material_family=beam_mat,
                    beam_category=best_beam.get("beam_category") if best_beam is not None else None,
                ) if best_beam is not None else None
                sec_beam_meta = _mock_family(
                    material_family=beam_mat,
                    beam_category=best_sec_beam.get("beam_category") if best_sec_beam is not None else None,
                ) if best_sec_beam is not None else None
                col_meta = _mock_family(
                    material_family=col_mat,
                    column_category=best_col.get("column_category") if best_col is not None else None,
                )

                structural_class = build_assembly_label(  # type: ignore[arg-type]
                    floor_meta, beam_meta, col_meta, sec_beam_meta
                )

                row: dict[str, Any] = {
                    "structural_class":           structural_class,
                    "floor_category":             floor_cat,
                    "floor_type":                 floor_type,
                    "floor_support_mode":         floor_support_mode,
                    "beam_material":              beam_mat,
                    "column_material":            col_mat,
                    "assembly_family":            _assembly_family_label(floor_cat, floor_type, beam_mat, col_mat),
                    "governing_material":         _dominant_material_label(mat_totals),
                    "demand_span_m":              best_floor.get("demand_span_m"),
                    "demand_trib_width_m":        best_floor.get("demand_trib_width_m"),
                    "demand_total_unfactored_kpa": best_floor.get("demand_total_unfactored_kpa"),
                    "demand_factored_load_kpa":   best_floor.get("demand_factored_load_kpa"),
                    "design_code_family":          _area_loads.code_family,
                    "design_dead_characteristic_kpa": _area_loads.dead_characteristic_kpa,
                    "design_live_characteristic_kpa": _area_loads.live_characteristic_kpa,
                    "floor_self_weight_kpa":       _recorded_floor_swt,
                    "floor_self_weight_source":    _recorded_floor_swt_source,
                    "secondary_beam_floor_self_weight_kpa": _secondary_floor_swt,
                    "secondary_beam_floor_self_weight_source": _secondary_floor_swt_source,
                    "beam_design_uls_load_kpa":    _beam_uls,
                    "design_uls_dead_kpa":         _area_loads.uls_dead_kpa,
                    "design_uls_live_kpa":         _area_loads.uls_live_kpa,
                    "design_sls_dead_kpa":         _area_loads.sls_dead_kpa,
                    "design_sls_live_kpa":         _area_loads.sls_live_kpa,
                    "design_sls_total_kpa":        _area_loads.sls_total_kpa,
                    "secondary_beam_design_uls_load_kpa": _secondary_beam_uls,
                    "secondary_beam_design_line_load_kn_m": _secondary_design_line_load,
                    "secondary_beam_design_tributary_width_m": _secondary_design_tributary_m if best_sec_beam is not None else None,
                    "demand_storeys":             best_floor.get("demand_storeys"),
                    "floor_overall_depth":        best_floor.get("overall_depth", best_floor.get("slab_depth")),
                    "beam_depth":                 best_beam.get("beam_depth") if best_beam is not None else None,
                    "column_depth":               col_design.get("avg_column_depth", best_col.get("column_depth") if best_col is not None else None),
                    "column_moment_demand_kNm":   col_design.get("column_moment_demand_kNm"),
                    "beam_required":              best_beam is not None,
                    "secondary_beam_required":    best_sec_beam is not None,
                    "n_secondary_beams":          _n_sec if best_sec_beam is not None else 0,
                    "secondary_beam_spacing_m":   _layout["secondary_beam_spacing_m"] if best_sec_beam is not None else None,
                    "secondary_beam_spacing_source": _layout["secondary_beam_spacing_source"] if best_sec_beam is not None else None,
                    "secondary_spacing_status":   _sec_spacing_status,
                    "code_verified":              True,
                    "strict_validation":          bool(strict_validation),
                    "primary_beam_layout_factor": _primary_factor,
                    "primary_beam_slab_overlap_keep_fraction": (
                        _row_float(best_beam, "beam_slab_overlap_keep_fraction", 1.0)
                        if best_beam is not None else None
                    ),
                    "beam_slab_overlap_t_eq_m": (
                        _row_float(best_beam, "beam_slab_overlap_t_eq_m", 0.0)
                        if best_beam is not None else None
                    ),
                    "secondary_beam_layout_factor": _secondary_factor,
                    "perimeter_beam_layout_factor": _perimeter_factor,
                    "beam_bays_x":                _layout["beam_bays_x"],
                    "beam_bays_y":                _layout["beam_bays_y"],
                    "beam_gridlines_x":           _layout["beam_gridlines_x"],
                    "beam_gridlines_y":           _layout["beam_gridlines_y"],
                    "secondary_beam_span_m":      _layout["secondary_beam_span_m"],
                    "secondary_beam_count_per_bay": _layout["secondary_beam_count_per_bay"],
                    "secondary_beam_takeoff_mode": _secondary_takeoff_mode,
                    "secondary_beam_physical_segments_per_floor": _secondary_takeoff["physical_segments"],
                    "secondary_beam_physical_length_m_per_floor": _secondary_takeoff["physical_length_m"],
                    "secondary_beam_normalized_length_m_per_floor": _secondary_takeoff["normalized_length_m"],
                    **_fire_diag(best_beam, "beam"),
                    **_fire_diag(best_sec_beam, "secondary_beam"),
                    # component identifiers
                    "floor_variant":  best_floor.get("system_variant",   best_floor.get("floor_variant_id")),
                    "floor_family":   best_floor.get("system_family",    best_floor.get("floor_family_id")),
                    "beam_variant":   best_beam.get("system_variant",    best_beam.get("beam_variant_id"))       if best_beam     is not None else None,
                    "beam_family":    best_beam.get("system_family",     best_beam.get("beam_family_id"))        if best_beam     is not None else None,
                    "secondary_beam_variant": best_sec_beam.get("system_variant", best_sec_beam.get("beam_variant_id")) if best_sec_beam is not None else None,
                    "secondary_beam_family":  best_sec_beam.get("system_family",  best_sec_beam.get("beam_family_id"))  if best_sec_beam is not None else None,
                    "column_variant": col_design.get("variant_summary"),
                    "column_family":  col_design.get("family_summary"),
                    "column_schedule_by_floor": col_design.get("schedule_by_floor"),
                    "column_count_per_floor": col_design.get("column_count_per_floor"),
                    "column_grid_bays_x": col_design.get("column_grid_bays_x"),
                    "column_grid_bays_y": col_design.get("column_grid_bays_y"),
                    "column_gridlines_x": col_design.get("column_gridlines_x"),
                    "column_gridlines_y": col_design.get("column_gridlines_y"),
                    "column_plan_length_x_m": col_design.get("column_plan_length_x_m"),
                    "column_plan_length_y_m": col_design.get("column_plan_length_y_m"),
                    "column_bay_x_m": col_design.get("column_bay_x_m"),
                    "column_bay_y_m": col_design.get("column_bay_y_m"),
                    "column_density_per_m2": col_design.get("column_density_per_m2"),
                    "column_schedule_unique_variants": col_design.get("unique_variants"),
                    "lateral_variant": best_lateral.get("system_variant", best_lateral.get("lateral_variant_id")) if best_lateral is not None else None,
                    "lateral_family":  best_lateral.get("system_family",  best_lateral.get("lateral_family_id"))  if best_lateral is not None else None,
                    # per-component carbon
                    "floor_carbon_per_m2":          floor_c,
                    "beam_carbon_per_m2":           beam_c,
                    "secondary_beam_carbon_per_m2": sec_beam_c,
                    "column_carbon_per_m2":         col_c,
                    "lateral_carbon_per_m2":        lat_c,
                    # per-material-category carbon (sum across all components)
                    "mat_concrete_per_m2":         mat_totals["concrete"],
                    "mat_structural_steel_per_m2": mat_totals["structural_steel"],
                    "mat_rebar_per_m2":            mat_totals["rebar"],
                    "mat_pt_per_m2":               mat_totals["pt"],
                    "mat_timber_per_m2":           mat_totals["timber"],
                    "mat_screed_per_m2":           mat_totals["screed"],
                    # total
                    "total_embodied_carbon_per_m2": total_c,
                    # per-component × per-material breakdown
                    **comp_mat,
                    # assembly completeness (items 1, 2, 3, 6)
                    "assembly_complete":         True,
                    "eligible_for_ranking":      True,
                    "assembly_rejection_reason": "",
                    # catalogue-boundary diagnostics (item 5)
                    # floor_span_margin_m: headroom between selected variant max_span
                    # and the required span (positive = margin, negative = infeasible).
                    "floor_span_margin_m": (
                        float(best_floor.get("max_span") or float("nan"))
                        - float(
                            best_floor.get("demand_span_m")
                            or best_floor.get("eval_span_x_m")
                            or float("nan")
                        )
                        if best_floor is not None else float("nan")
                    ),
                    # floor_at_catalogue_upper_bound: True when the selected variant's
                    # max_span equals the true catalogue ceiling for its system_family.
                    "floor_at_catalogue_upper_bound": bool(
                        pd.notna(best_floor.get("max_span"))
                        and pd.notna(best_floor.get("system_family"))
                        and abs(
                            float(best_floor.get("max_span") or 0)
                            - _floor_catalogue_max_span.get(
                                str(best_floor.get("system_family", "") or ""), float("nan")
                            )
                        ) < 0.001
                    ) if best_floor is not None else False,
                    # beam_span_margin_m and beam_at_catalogue_upper_bound
                    "beam_span_margin_m": (
                        float(best_beam.get("max_span") or float("nan"))
                        - float(
                            best_beam.get("eval_span_x_m")
                            or best_beam.get("demand_span_m")
                            or best_floor.get("eval_span_x_m")
                            or best_floor.get("demand_span_m")
                            or float("nan")
                        )
                        if best_beam is not None else float("nan")
                    ),
                    "beam_at_catalogue_upper_bound": False if best_beam is None else False,
                }
                rows.append(row)

    if not rows:
        logger.warning(
            "build_assembly_rankings: no assembly rows generated — "
            "check that per-component DataFrames have passing variants"
        )
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["strict_validation"] = bool(strict_validation)

    # Rank only among eligible (complete) assemblies (items 1, 3).
    # Incomplete assemblies remain in the output for traceability but get NaN rank.
    _eligible = (
        df["eligible_for_ranking"].fillna(False).astype(bool)
        if "eligible_for_ranking" in df.columns
        else pd.Series(True, index=df.index)
    )
    _rank_df = df[_eligible]
    if _rank_df.empty:
        logger.warning(
            "build_assembly_rankings: no eligible assemblies after completeness check — "
            "all %d row(s) are incomplete. Check component catalogues and demand parameters.",
            len(df),
        )
        df["rank_carbon"] = float("nan")
    else:
        # Keep the best-carbon assembly per structural class label
        idx_best = _rank_df.groupby("structural_class", dropna=False)[
            "total_embodied_carbon_per_m2"
        ].idxmin()
        df_ranked = _rank_df.loc[idx_best].sort_values("total_embodied_carbon_per_m2")
        df["rank_carbon"] = float("nan")
        df.loc[df_ranked.index, "rank_carbon"] = range(1, len(df_ranked) + 1)

    _front_preferred = [
        "rank_carbon", "structural_class", "assembly_complete", "eligible_for_ranking",
        "assembly_rejection_reason",
        "total_embodied_carbon_per_m2",
        "floor_carbon_per_m2", "beam_carbon_per_m2", "secondary_beam_carbon_per_m2",
        "column_carbon_per_m2", "lateral_carbon_per_m2",
        "mat_concrete_per_m2", "mat_structural_steel_per_m2", "mat_rebar_per_m2",
        "mat_pt_per_m2", "mat_timber_per_m2", "mat_screed_per_m2",
        "floor_category", "floor_type", "floor_support_mode", "beam_material", "column_material",
        "assembly_family", "governing_material",
        "demand_span_m", "demand_trib_width_m", "demand_total_unfactored_kpa",
        "demand_factored_load_kpa", "demand_storeys",
        "floor_overall_depth", "beam_depth", "column_depth",
    ]
    # Filter to columns that actually exist (incomplete rows may lack full-assembly columns)
    front = [c for c in _front_preferred if c in df.columns]
    rest = [c for c in df.columns if c not in set(_front_preferred)]
    return df[front + rest]


def build_full_assembly_sweep(
    floors_df: pd.DataFrame,
    beams_df: pd.DataFrame | None,
    columns_df: pd.DataFrame | None,
    laterals_df: pd.DataFrame | None,
    *,
    expand_beam_variants: bool = True,
    **rankings_kwargs: Any,
) -> pd.DataFrame:
    """Optional diagnostic export for a SYSTEM_FILTERS-scoped (Mode B) run --
    NOT a canonical or exhaustive enumeration, and not formal validation
    evidence. Mode B's primary output remains build_assembly_rankings' own
    class-condensed summary_assemblies_ranked.csv; this is a supplementary
    view for when a user wants to see more than one floor/primary-beam
    variant within the requested scope, e.g. "all CLT floor variants, with
    all compatible timber beam variants" rather than only the single
    lowest-carbon pick per structural class.

    It evaluates every surviving floor variant against every surviving
    primary-beam variant. It does NOT enumerate secondary-beam, column, or
    lateral variants (those stay auto-best, exactly as in
    build_assembly_rankings) -- pin an exact SECONDARY_BEAM_VARIANT via
    SYSTEM_FILTERS beforehand if a specific secondary beam matters instead
    of the auto-selected lowest-carbon one.

    Engineering-result safety: each (floor_variant, beam_variant) pair is
    evaluated by calling build_assembly_rankings UNCHANGED, with floors_df
    narrowed to that one floor row and beams_df narrowed to that one primary
    beam row. No engineering logic is duplicated or reimplemented here, so
    the computed values for a given combination are identical to what an
    unfiltered run would compute for that same combination -- filtering
    changes only how much is computed, never the result.

    Returns only complete, eligible assembly rows (assembly_complete=True),
    each tagged with sweep_floor_variant / sweep_beam_variant, sorted by
    total_embodied_carbon_per_m2 ascending.
    """
    if floors_df is None or floors_df.empty:
        return pd.DataFrame()

    # ── Performance note ────────────────────────────────────────────────────
    # _select_column_schedule scans the full (unfiltered) columns_df with a
    # row-wise .apply() (steel buckling capacity etc.) and its result depends
    # only on (column pool content, uls load, floor-derived storey/span
    # figures, and the grid/storey kwargs) -- none of which vary with the
    # beam variant for a fixed floor variant. Without caching, this ~seconds-
    # scale scan is repeated once per beam variant, making a sweep with many
    # passing beam variants impractically slow even though the result is
    # identical every time for that floor. Memoize it here, scoped only to
    # this function's execution (monkeypatched and restored in a finally
    # block) -- build_assembly_rankings' own source is never modified, and
    # the memoized call returns the exact same object the unmemoized call
    # would, so this changes only how much is computed, never the result.
    global _select_column_schedule
    _orig_select_column_schedule = _select_column_schedule
    _column_schedule_cache: dict[tuple, dict] = {}
    _sweep_floor_context: dict[str, str] = {"floor_variant_id": ""}

    def _cached_select_column_schedule(columns, uls_area_load_kpa, **kwargs):
        idx_key = columns.index.values.tobytes() if columns is not None and not columns.empty else b""
        grid_config_kw = kwargs.get("grid_config")
        key = (
            _sweep_floor_context["floor_variant_id"],
            idx_key,
            round(float(uls_area_load_kpa or 0.0), 6),
            round(float(kwargs.get("total_gfa_m2", 0.0) or 0.0), 3),
            bool(kwargs.get("columns_by_floor", True)),
            bool(kwargs.get("moment_frame_columns", False)),
            round(float(kwargs.get("storey_height_m_override", 0.0) or 0.0), 6),
            round(float(kwargs.get("column_span_m_override", 0.0) or 0.0), 6),
            tuple(sorted(grid_config_kw.items())) if grid_config_kw else None,
            round(float(kwargs.get("column_min_dimension_m", 0.0) or 0.0), 6),
            int(kwargs.get("column_below_grade_levels", 0) or 0),
        )
        if key not in _column_schedule_cache:
            _column_schedule_cache[key] = _orig_select_column_schedule(columns, uls_area_load_kpa, **kwargs)
        return _column_schedule_cache[key]

    _select_column_schedule = _cached_select_column_schedule
    try:
        return _build_full_assembly_sweep_impl(
            floors_df, beams_df, columns_df, laterals_df,
            expand_beam_variants=expand_beam_variants,
            _sweep_floor_context=_sweep_floor_context,
            **rankings_kwargs,
        )
    finally:
        _select_column_schedule = _orig_select_column_schedule


_SWEEP_MAX_COMBINATIONS = 2000


def _build_full_assembly_sweep_impl(
    floors_df: pd.DataFrame,
    beams_df: pd.DataFrame | None,
    columns_df: pd.DataFrame | None,
    laterals_df: pd.DataFrame | None,
    *,
    expand_beam_variants: bool,
    _sweep_floor_context: dict[str, str],
    **rankings_kwargs: Any,
) -> pd.DataFrame:
    floor_variant_col = "system_variant" if "system_variant" in floors_df.columns else None
    if floor_variant_col is None:
        return build_assembly_rankings(floors_df, beams_df, columns_df, laterals_df, **rankings_kwargs)

    beam_variant_col = (
        "system_variant" if (beams_df is not None and not beams_df.empty and "system_variant" in beams_df.columns) else None
    )

    _n_floor_variants = floors_df[floor_variant_col].astype(str).nunique()

    # Hard safety cap: each combination re-runs the full build_assembly_rankings
    # engine (real structural checks, not a cheap row filter), so this scales
    # very differently from summary_assemblies_ranked.csv. A "quick diagnostic"
    # filter can still legitimately match thousands of floor variants (e.g. a
    # broad material_family), which combined with even a modest passing-beam
    # count turns into hundreds of thousands of calls -- refuse rather than
    # silently running for hours.
    _n_beam_variants_worst_case = (
        beams_df[beam_variant_col].dropna().astype(str).nunique()
        if expand_beam_variants and beam_variant_col is not None and beams_df is not None and not beams_df.empty
        else 1
    )
    _worst_case_combinations = _n_floor_variants * max(_n_beam_variants_worst_case, 1)
    if _worst_case_combinations > _SWEEP_MAX_COMBINATIONS:
        raise ValueError(
            f"assembly_full_sweep: requested scope is too large to sweep exhaustively "
            f"({_n_floor_variants} floor variant(s) x up to {_n_beam_variants_worst_case} beam "
            f"variant(s) = up to {_worst_case_combinations} combinations, cap is "
            f"{_SWEEP_MAX_COMBINATIONS}). summary_assemblies_ranked.csv is unaffected and already "
            "written. Narrow SYSTEM_FILTERS further (e.g. add --floor-type/--floor-category, or an "
            "exact --floor-family/--floor-variant) to use --full-sweep on this scope."
        )

    logger.info(
        "[sweep] Full assembly sweep: evaluating %d floor variant(s) x compatible beam variant(s) "
        "-- each pair re-uses build_assembly_rankings unchanged, so this scales with SYSTEM_FILTERS scope.",
        _n_floor_variants,
    )

    sweep_parts: list[pd.DataFrame] = []
    seen_floor_variants: set[str] = set()
    _floor_idx = 0
    for _, floor_row in floors_df.iterrows():
        floor_variant_id = str(floor_row[floor_variant_col])
        if floor_variant_id in seen_floor_variants:
            continue
        seen_floor_variants.add(floor_variant_id)
        _floor_idx += 1
        _sweep_floor_context["floor_variant_id"] = floor_variant_id
        one_floor = floors_df[floors_df[floor_variant_col].astype(str) == floor_variant_id]

        needs_beam = _parse_beam_requirements(floor_row) in ("primary", "secondary")

        if not expand_beam_variants or not needs_beam or beam_variant_col is None:
            beam_variant_choices: list[str | None] = [None]
        else:
            passing_beams = (
                beams_df[beams_df["pass_overall"].fillna(False).astype(bool)]
                if "pass_overall" in beams_df.columns else beams_df
            )
            beam_variant_choices = sorted(
                passing_beams[beam_variant_col].dropna().astype(str).unique().tolist()
            ) or [None]

        logger.info(
            "[sweep] floor %d/%d (%s): %d beam variant(s) to evaluate",
            _floor_idx, _n_floor_variants, floor_variant_id, len(beam_variant_choices),
        )

        for beam_variant in beam_variant_choices:
            one_beams = beams_df
            if beam_variant is not None:
                one_beams = beams_df[beams_df[beam_variant_col].astype(str) == beam_variant]

            result = build_assembly_rankings(one_floor, one_beams, columns_df, laterals_df, **rankings_kwargs)
            if result.empty:
                continue
            complete = result[result.get("assembly_complete", False) == True].copy()  # noqa: E712
            if complete.empty:
                continue
            complete["sweep_floor_variant"] = floor_variant_id
            complete["sweep_beam_variant"] = beam_variant if beam_variant is not None else ""
            sweep_parts.append(complete)

    if not sweep_parts:
        logger.info("[sweep] Full assembly sweep: 0 complete eligible assemblies within the requested scope.")
        return pd.DataFrame()

    out = pd.concat(sweep_parts, ignore_index=True, sort=False)
    # rank_carbon from the inner per-pair call is only meaningful within that
    # single-variant call's own (trivial) structural-class grouping, not
    # across the sweep -- drop it in favour of an explicit sweep-wide rank.
    out = out.drop(columns=["rank_carbon"], errors="ignore")
    out = out.sort_values("total_embodied_carbon_per_m2", kind="mergesort").reset_index(drop=True)
    out.insert(0, "sweep_rank_carbon", range(1, len(out) + 1))
    logger.info("[sweep] Full assembly sweep complete: %d complete eligible assemblies.", len(out))
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exclude_column_labeled_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude rows whose catalog beam_role is literally "column" from beam
    selection, regardless of their can_be_primary/can_be_secondary flags.

    The canonical beam catalog includes column-section products (e.g.
    manufacturer GLT/LVL column billets) alongside true beam products in the
    same beam_variants/beam_families files. can_be_primary/can_be_secondary
    are meaningful and vary per beam_role everywhere else in the catalog
    (e.g. secondary_beam rows correctly have can_be_primary=False), but every
    single beam_role=="column" row (747/747 in the current catalog) has both
    flags fixed at True -- a uniform pattern found nowhere else, indicating a
    catalog population default rather than a genuine per-product engineering
    call. Treat beam_role=="column" as authoritative and excluded outright so
    a column product is never selected as a primary or secondary beam.
    """
    if df is None or df.empty or "beam_role" not in df.columns:
        return df
    is_column = df["beam_role"].astype(str).str.strip().str.lower().eq("column")
    if not is_column.any():
        return df
    return df[~is_column].copy()


# Catalog column each _filter_beam_pool criterion matches against -- kept in
# sync with run_edca.py's _CRITERIA_COLUMN (same normalized column names
# from _load_component_catalog: system_family/system_variant/material_family/
# category/type).
_BEAM_POOL_CRITERIA_COLUMN: dict[str, str] = {
    "families": "system_family",
    "variants": "system_variant",
    "material_families": "material_family",
    "categories": "category",
    "types": "type",
}


def _filter_beam_pool(
    df: pd.DataFrame,
    *,
    families: list[str] | None = None,
    variants: list[str] | None = None,
    material_families: list[str] | None = None,
    categories: list[str] | None = None,
    types: list[str] | None = None,
) -> pd.DataFrame:
    """Restrict a (already prepped/passing) beam pool to SYSTEM_FILTERS
    criteria: exact families/variants (narrow mode) and/or higher-level
    material_family/category/type (AND across criteria, union of values
    within one). Existence of requested values is validated earlier against
    the full catalog (before code checks), so an empty result here means "no
    passing candidate in the requested scope", not "the value doesn't
    exist" — that is a legitimate empty pool, not an error condition."""
    criteria = {
        k: [v for v in vals if v]
        for k, vals in {
            "families": families, "variants": variants,
            "material_families": material_families, "categories": categories, "types": types,
        }.items() if vals
    }
    if not criteria:
        return df
    if df is None or df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for key, values in criteria.items():
        column = _BEAM_POOL_CRITERIA_COLUMN[key]
        if column in df.columns:
            mask &= df[column].astype(str).str.strip().isin(values)
    return df[mask].copy()


def _prep(df: pd.DataFrame | None, component: str, passing_only: bool) -> pd.DataFrame:
    # Callers: floor, primary beam, lateral. These use pass_overall directly and
    # must return empty when no row passes; restoring failed rows can reintroduce
    # code-family or structural failures.
    return _prep_with_flag(
        df,
        component,
        passing_only,
        pass_col="pass_overall",
        allow_pass_overall_fallback=False,
    )


def _prep_secondary_beams(df: pd.DataFrame | None, passing_only: bool) -> pd.DataFrame:
    """Like _prep("beam") but filters on pass_overall_secondary when available.

    pass_overall_secondary uses trib = slab_span/2, matching the actual demand on
    each beam (primary and secondary) when a mid-span secondary beam splits the bay.
    Caller: secondary-beam pool only. This is the only allowed specialised
    fallback: if pass_overall_secondary has no passing rows, pass_overall=True
    rows may still be used as primary-sized secondary supports. Rows that fail
    pass_overall are never restored.
    """
    flag = "pass_overall_secondary" if (
        df is not None and hasattr(df, "columns") and "pass_overall_secondary" in df.columns
    ) else "pass_overall"
    return _prep_with_flag(
        df,
        "beam",
        passing_only,
        pass_col=flag,
        allow_pass_overall_fallback=(flag == "pass_overall_secondary"),
    )


def _prep_with_flag(
    df: pd.DataFrame | None,
    component: str,
    passing_only: bool,
    *,
    pass_col: str,
    allow_pass_overall_fallback: bool = False,
) -> pd.DataFrame:
    """Prepare component rows for assembly selection without restoring failures.

    Callers and fallback policy:
    - _prep(..., pass_col="pass_overall"): floor, primary beam and lateral
      callers. No fallback is allowed; no passing rows means an empty result.
    - _prep_secondary_beams(..., pass_col="pass_overall_secondary"): secondary
      beam caller. It may fall back to pass_overall=True rows only, never to the
      full DataFrame.
    - columns are intentionally called with passing_only=False because column
      schedules are selected storey-by-storey later in _select_column_schedule().
    """
    if df is None or (hasattr(df, "empty") and df.empty):
        return pd.DataFrame()
    df = df.copy()
    if "carbon_per_m2" not in df.columns and "carbon_total_per_m2" in df.columns:
        df["carbon_per_m2"] = pd.to_numeric(df["carbon_total_per_m2"], errors="coerce")
    else:
        df["carbon_per_m2"] = pd.to_numeric(df.get("carbon_per_m2"), errors="coerce")
    if "material_family" in df.columns:
        df["material_family"] = df["material_family"].astype(str).str.strip().str.lower()
    if passing_only and pass_col in df.columns:
        mask = df[pass_col].fillna(False).astype(bool)
        passed = df[mask]
        if not passed.empty:
            return passed
        logger.debug("%s: no passing variants found with %s", component, pass_col)
        if allow_pass_overall_fallback and "pass_overall" in df.columns:
            fallback_mask = df["pass_overall"].fillna(False).astype(bool)
            fallback_passed = df[fallback_mask]
            if not fallback_passed.empty:
                logger.debug("%s: using pass_overall as fallback", component)
                return fallback_passed
        logger.debug("%s: no passing variants remain after filtering", component)
        return df.iloc[0:0].copy()
    if passing_only and pass_col not in df.columns:
        logger.debug("%s: pass column %s missing; returning empty filtered set", component, pass_col)
        return df.iloc[0:0].copy()
    return df


def _best_row(df: pd.DataFrame) -> pd.Series | None:
    if df is None or df.empty:
        return None
    valid = df.dropna(subset=["carbon_per_m2"])
    if valid.empty:
        return None
    return valid.sort_values("carbon_per_m2").iloc[0]


_COLUMN_AVG_COLS = [
    "carbon_per_m2",
    "carbon_concrete_per_m2",
    "carbon_structural_steel_per_m2",
    "carbon_rebar_per_m2",
    "carbon_pt_per_m2",
    "carbon_timber_per_m2",
    "carbon_screed_per_m2",
    "concrete_volume_per_m2",
    "structural_steel_volume_per_m2",
    "rebar_volume_per_m2",
    "pt_volume_per_m2",
    "timber_volume_per_m2",
    "screed_volume_per_m2",
    "structural_steel_mass_per_m2",
    "rebar_mass_per_m2",
    "pt_mass_per_m2",
]


def _material_density_kg_m3(material: str) -> float:
    return {
        "concrete": 2400.0,
        "structural_steel": 7850.0,
        "rebar": 7850.0,
        "pt": 7850.0,
        "timber": 500.0,
        "screed": 1800.0,
    }.get(material, 0.0)


def _column_raw_quantity_per_m2(row: pd.Series, material: str, storey_height_m: float, column_density_per_m2: float) -> float | None:
    """Scale raw per-linear-m column quantity to per-floorplate m2.

    Component summaries may be stale if the upstream design override changed.
    Prefer raw catalog/code-check quantities where available because they carry
    the actual column area per linear metre.
    """
    source_col = {
        "concrete": "concrete_volume",
        "structural_steel": "steel_volume",
        "rebar": "rebar_volume_analytical" if "rebar_volume_analytical" in row.index else "rebar_volume",
        "pt": "pt_volume",
        "timber": "timber_volume",
        "screed": "screed_volume",
    }.get(material)
    if not source_col or source_col not in row.index or storey_height_m <= 0 or column_density_per_m2 <= 0:
        return None
    value = pd.to_numeric(pd.Series([row.get(source_col)]), errors="coerce").iloc[0]
    if pd.isna(value):
        return None
    # catalog concrete_volume is in m²/m (cross-section area per linear metre).
    # Multiply by the full floor-to-floor height — each storey owns its full column length.
    h = storey_height_m

    # Imperial column catalog volumes are in ft³/ft (per linear foot of column height).
    # storey_height_m is in metres, so we must convert to feet before multiplying.
    # "ft" catalogs (AISC sections) are also imperial.
    _row_unit = str(row.get("unit", "metric") or "metric").strip().lower()
    _is_imperial_col = _row_unit in ("imperial", "ft")
    if _is_imperial_col:
        h = h / 0.3048  # metres → feet, so ft³/ft × ft × col/m² = ft³/m²

    raw_qty = float(value) * h * column_density_per_m2  # ft³/m² (imperial) or m³/m² (metric)

    # Convert ft³/m² → m³/m² so that downstream mass × density (kg/m³) gives kg/m².
    _FT3_TO_M3 = 0.028317
    return raw_qty * _FT3_TO_M3 if _is_imperial_col else raw_qty


def _steel_column_buckling_capacity_kn(row: pd.Series, clear_height_m: float) -> float | None:
    """Approximate EC3 buckling capacity for steel columns from area and depth.

    Steel catalog axial_capacity values are often squash loads.  For slender
    building columns, the governing resistance is buckling about the weak axis.
    This estimate intentionally uses only robust fields available in the catalog:
    cross-sectional area from steel_volume and an approximate minor radius of
    gyration from the smaller outside dimension.
    """
    material = str(row.get("material_family", "") or "").strip().lower()
    steel_vol = pd.to_numeric(pd.Series([row.get("steel_volume")]), errors="coerce").iloc[0]
    if material != "steel" or pd.isna(steel_vol) or float(steel_vol) <= 0 or clear_height_m <= 0:
        return None

    width = pd.to_numeric(pd.Series([row.get("column_width")]), errors="coerce").iloc[0]
    depth = pd.to_numeric(pd.Series([row.get("column_depth")]), errors="coerce").iloc[0]
    if pd.isna(width) or pd.isna(depth) or float(width) <= 0 or float(depth) <= 0:
        return None

    a_m2 = float(_linear_volume_m2(pd.DataFrame([row]), "steel_volume").iloc[0])
    dim_row = pd.DataFrame([{
        "column_width": width,
        "column_depth": depth,
        "section_dim_unit": row.get("section_dim_unit"),
        "unit_system": row.get("unit_system"),
        "unit": row.get("unit"),
    }])
    width_m = float(_section_depth_m(dim_row, "column_width").iloc[0])
    depth_m = float(_section_depth_m(dim_row, "column_depth").iloc[0])
    minor_dim_m = min(width_m, depth_m)
    # Conservative minor-axis radius.  Thin-walled CHS/SHS/RHS sections are
    # around D/3 to D/sqrt(8); using D/4 avoids overstating catalog capacity when
    # wall thickness/section tables are unavailable.
    i_m = minor_dim_m / 4.0
    if i_m <= 0:
        return None

    fy_mpa = 355.0
    e_mpa = 210_000.0
    alpha = 0.49  # EC3 curve c, appropriate/conservative for many hollow/UC columns
    lambda_bar = (clear_height_m / i_m) / (math.pi * math.sqrt(e_mpa / fy_mpa))
    phi = 0.5 * (1.0 + alpha * (lambda_bar - 0.2) + lambda_bar ** 2)
    disc = max(phi ** 2 - lambda_bar ** 2, 0.0)
    chi = min(1.0, 1.0 / (phi + math.sqrt(disc)))
    return chi * a_m2 * fy_mpa * 1e6 / 1e3


def _timber_column_design_capacity_kn(row: pd.Series, clear_height_m: float) -> float | None:
    """EC5 design axial capacity for timber columns (kN).

    Timber catalog rows store the gross characteristic compression capacity
    (fc,0,g,k × A) with no material partial factor, load-duration reduction, or
    column-buckling reduction applied.  This function converts that value to the
    EC5 design capacity:

        N_d = kc × kmod/γM × N_char

    where kc is the instability factor from EC5 §6.3.2 and kmod/γM = 0.64
    (medium-duration loading, glulam service class 1, γM = 1.25).

    E₀,₀₅ ≈ 400 × fc,0,g,k holds for GL24h, GL28h and GL32h to within ±5%.
    """
    material = str(row.get("material_family", "") or "").strip().lower()
    axial_cap = _row_force_kn(row, "axial_capacity")
    if material != "timber" or pd.isna(axial_cap) or float(axial_cap) <= 0 or clear_height_m <= 0:
        return None

    width = pd.to_numeric(pd.Series([row.get("column_width")]), errors="coerce").iloc[0]
    depth = pd.to_numeric(pd.Series([row.get("column_depth")]), errors="coerce").iloc[0]
    if pd.isna(width) or pd.isna(depth) or float(width) <= 0 or float(depth) <= 0:
        return None

    b_m = float(width)
    h_m = float(depth)
    a_m2 = b_m * h_m
    min_dim_m = min(b_m, h_m)

    # Radius of gyration for the minor axis (rectangular section)
    i_m = min_dim_m / math.sqrt(12.0)
    if i_m <= 0:
        return None

    # Derive fc,0,g,k from catalog squash load (N/mm²)
    fc0k_mpa = float(axial_cap) * 1000.0 / (a_m2 * 1e6)
    if fc0k_mpa <= 0:
        return None

    # E0,05 ≈ 400 × fc,0,g,k for standard structural glulam grades
    e005_mpa = 400.0 * fc0k_mpa

    # EC5 §6.3.2 relative slenderness
    lambda_rel = (clear_height_m / i_m) / (math.pi * math.sqrt(e005_mpa / fc0k_mpa))

    # EC5 imperfection factor βc = 0.1 for glulam (0.2 for solid sawn timber)
    beta_c = 0.1
    k = 0.5 * (1.0 + beta_c * (lambda_rel - 0.3) + lambda_rel ** 2)
    disc = max(k ** 2 - lambda_rel ** 2, 0.0)
    kc = min(1.0, 1.0 / (k + math.sqrt(disc)))

    # kmod/γM = 0.8/1.25 = 0.64 (medium-duration load, service class 1)
    kmod_over_gm = 0.64
    return kmod_over_gm * kc * float(axial_cap)


def _column_capacity_kn(row: pd.Series, clear_height_m: float = 0.0) -> float | None:
    """Return axial capacity in kN, including RC estimate, steel buckling and
    timber EC5 design capacity."""
    material = _clean_id_str(row.get("material_family")).lower()
    rc_source = _clean_id_str(row.get("axial_capacity_source"))
    is_rc = bool(_clean_id_str(row.get("material_rebar_id")) and (
        _clean_id_str(row.get("material_concrete_id")) or material == "concrete"
    ))
    if is_rc:
        calculated = pd.to_numeric(pd.Series([row.get("axial_design_capacity_kn")]), errors="coerce").iloc[0]
        if rc_source.startswith("rc_code_calculated") and pd.notna(calculated) and float(calculated) > 0:
            return float(calculated)
        return None
    cap = _row_force_kn(row, "axial_capacity")
    candidates: list[float] = []
    steel_buckling = _steel_column_buckling_capacity_kn(row, clear_height_m)
    timber_design  = _timber_column_design_capacity_kn(row, clear_height_m)
    if material == "steel":
        if steel_buckling is not None and steel_buckling > 0:
            return float(steel_buckling)
        if pd.notna(cap) and float(cap) > 0:
            return float(cap)
        return None
    if material == "timber":
        if timber_design is not None and timber_design > 0:
            return float(timber_design)
        if pd.notna(cap) and float(cap) > 0:
            return float(cap)
        return None
    if pd.notna(cap) and float(cap) > 0:
        candidates.append(float(cap))

    # Catalog gap/underestimate fallback used elsewhere in the pipeline:
    # Nrd = 0.8 * (fcd * Ac + fyd * As)
    ac = pd.to_numeric(pd.Series([row.get("concrete_volume")]), errors="coerce").iloc[0]
    if pd.notna(ac) and float(ac) > 0:
        as_ = pd.to_numeric(pd.Series([row.get("rebar_volume")]), errors="coerce").iloc[0]
        as_m2 = float(as_) if pd.notna(as_) else 0.0
        candidates.append(0.8 * (20.0 * float(ac) * 1e6 + 435.0 * as_m2 * 1e6) / 1e3)

    return max(candidates) if candidates else None


def _is_aci_rc_column_row(row: pd.Series) -> bool:
    """True for ACI-catalog (US customary) reinforced-concrete column rows.

    Mirrors ``column_design_engine._is_aci_variant`` and
    ``run_edca._is_rc_column_candidate``: an RC candidate needs a rebar
    material, and the ACI/imperial catalog convention names rebar grades in
    ksi (e.g. ``rebar_60ksi``) where the EC2/metric catalog does not (e.g.
    ``rebar_B500``). Used only to scope the optional ACI practical-minimum
    dimension so it can never affect EC2 column selection.
    """
    rebar_id = _clean_id_str(row.get("material_rebar_id")).lower()
    concrete_id = _clean_id_str(row.get("material_concrete_id"))
    material = _clean_id_str(row.get("material_family")).lower()
    is_rc = bool(rebar_id) and (bool(concrete_id) or material == "concrete")
    if not is_rc:
        return False
    family_id = _clean_id_str(row.get("column_family_id"))
    if not family_id:
        family_id = _clean_id_str(row.get("system_family"))
    family_id = family_id.lower()
    return "ksi" in rebar_id or family_id.startswith("aci_")


def _column_section_area_m2_row(row: pd.Series) -> float | None:
    """Column gross cross-sectional area in m2 for a single catalog row."""
    if "column_width" not in row.index or "column_depth" not in row.index:
        return None
    frame = pd.DataFrame([row])
    w_m = _section_dim_m(frame, "column_width").iloc[0]
    d_m = _section_dim_m(frame, "column_depth").iloc[0]
    if pd.isna(w_m) or pd.isna(d_m) or w_m <= 0 or d_m <= 0:
        return None
    return float(w_m) * float(d_m)


def _pick_ec2_verified_column(
    adequate: pd.DataFrame, *, demand_kn: float, moment_demand_knm: float, bay_area_m2: float,
) -> pd.Series | None:
    """Lowest-carbon row of ``adequate`` that also passes the EC2 column check
    at the self-weight-inclusive demand (repair 2026-12-04).

    The component stage sized EC2 RC column reinforcement from superimposed
    dead + imposed load only (the floor system is not yet known there).  Here
    each EC2 RC candidate is re-checked at ``demand_kn``; failures are skipped
    and passing rows carry any extra code-required rebar and its A1-A3 carbon.
    Non-EC2 rows are returned unchanged.
    """
    from edca_code.scripts.core.rc_column_quantities import recheck_ec2_column

    ranked = adequate.copy()
    ranked["_recheck_sort"] = pd.to_numeric(ranked["carbon_per_m2"], errors="coerce")
    best: pd.Series | None = None
    best_c = float("inf")
    for _, row in ranked.sort_values("_recheck_sort").iterrows():
        base_c = float(row["_recheck_sort"]) if pd.notna(row["_recheck_sort"]) else float("inf")
        if base_c >= best_c:
            break  # adjustments only add carbon, so nothing later can win
        adj = recheck_ec2_column(row, N_Ed_kN=demand_kn, M_02_kNm=moment_demand_knm,
                                 bay_area_m2=bay_area_m2)
        if adj is None:
            continue
        row = row.drop(labels=["_recheck_sort"]).copy()
        row["rc_column_assembly_recheck"] = "passed" if adj["checked"] else "not_applicable"
        row["rc_column_assembly_N_Ed_kN"] = demand_kn if adj["checked"] else float("nan")
        if adj["extra_rebar_m3_per_m"] > 0:
            for key in ("rebar_volume_analytical", "rebar_volume_code_required"):
                if key in row.index and pd.notna(row.get(key)):
                    row[key] = float(row[key]) + adj["extra_rebar_m3_per_m"]
            if "rebar_volume_analytical" not in row.index:
                row["rebar_volume_analytical"] = float(row.get("rebar_volume", 0.0) or 0.0) + adj["extra_rebar_m3_per_m"]
            for key in ("carbon_per_m2", "carbon_rebar_per_m2"):
                if key in row.index and pd.notna(row.get(key)):
                    row[key] = float(row[key]) + adj["extra_carbon_per_m2"]
        row["rc_column_assembly_extra_rebar_m3_per_m"] = adj["extra_rebar_m3_per_m"]
        c = float(row.get("carbon_per_m2", float("inf")))
        if c < best_c:
            best, best_c = row, c
    return best


def _select_column_schedule(
    columns: pd.DataFrame,
    uls_area_load_kpa: float,
    *,
    best_floor: pd.Series,
    total_gfa_m2: float,
    columns_by_floor: bool = True,
    moment_frame_columns: bool = False,
    storey_height_m_override: float = 0.0,
    column_span_m_override: float = 0.0,
    grid_config: dict[str, Any] | None = None,
    column_min_dimension_m: float = 0.0,
    column_below_grade_levels: int = 0,
) -> dict[str, Any]:
    """Pick column variants for the building.

    If columns_by_floor is true, pick the lightest adequate variant for each
    vertical storey segment.  Otherwise, pick one representative variant using
    the average axial demand over all column storeys.

    column_min_dimension_m (opt-in, default 0 = off): a practical minimum
    least-dimension eligibility constraint applied only to ACI-catalog RC
    columns, before ranking. See ``_is_aci_rc_column_row``. Never affects
    EC2 column selection.

    column_below_grade_levels (opt-in, default 0): number of additional
    column-only storeys below the modeled above-grade storeys, each
    independently checked against the same ground-storey (all-levels)
    accumulated demand used for storey 1 above grade. Adds concrete/rebar
    quantity for those storeys only -- no floor, beam, lateral, wall, or
    foundation quantity is added. See the caller-side control-file key
    documentation in run_edca.py.
    """
    if columns is None or columns.empty:
        return {}

    pool = columns.dropna(subset=["carbon_per_m2"]).copy()
    if pool.empty:
        return {}

    floorplates = int(float(best_floor.get("demand_storeys", 0.0) or 0.0))
    if floorplates <= 0:
        floorplates = int(float(_safe_float_col(pool, "demand_storeys", 1.0) or 1.0))
    # demand_storeys/NUM_FLOORS is the number of stacked floor loads carried by
    # the ground-storey column.  Do not subtract one here: the component-level
    # demand path already uses the same convention.
    storeys = max(floorplates, 1)

    # Prefer the column pool's eval spans: for irregular bays (e.g. ONE_WAY_IRREGULAR)
    # column rows carry the correct beam_span × slab_span, while the floor row stores
    # span_x = span_y = slab_span (giving a spuriously squared bay area).
    span_x = _safe_float_col(pool, "eval_span_x_m", _safe_float_col(pool, "demand_span_m", 0.0))
    span_y = _safe_float_col(pool, "eval_span_y_m", _safe_float_col(pool, "demand_trib_width_m", span_x))
    if span_x <= 0:
        span_x = float(best_floor.get("eval_span_x_m", best_floor.get("demand_span_m", 0.0)) or 0.0)
    if span_y <= 0:
        span_y = float(best_floor.get("eval_span_y_m", best_floor.get("demand_trib_width_m", span_x)) or 0.0)
    bay_area = span_x * span_y if span_x > 0 and span_y > 0 else 0.0
    if bay_area <= 0:
        representative = _best_row(pool)
        return {"representative": representative}
    # Prefer the explicitly-passed storey height (always in metres, already converted
    # from imperial by parse.py).  Fall back to back-calculating from the BOM-tracked
    # volume ratio only when no override is provided (metric-only pipelines).
    if storey_height_m_override > 0:
        storey_height_m = float(storey_height_m_override)
    else:
        storey_height_m = 0.0
        for raw_col, scaled_col in [
            ("concrete_volume", "concrete_volume_per_m2"),
            ("steel_volume", "structural_steel_volume_per_m2"),
            ("timber_volume", "timber_volume_per_m2"),
        ]:
            if raw_col in pool.columns and scaled_col in pool.columns:
                raw = pd.to_numeric(pool[raw_col], errors="coerce")
                scaled = pd.to_numeric(pool[scaled_col], errors="coerce")
                valid = raw.gt(0) & scaled.gt(0)
                if valid.any():
                    storey_height_m = float((scaled[valid] * bay_area / raw[valid]).median())
                    break
        if storey_height_m <= 0:
            storey_height_m = _safe_float_col(pool, "column_height", 0.0)

    grid_floor = best_floor.copy()
    if span_x > 0:
        grid_floor["eval_span_x_m"] = span_x
        grid_floor["demand_span_m"] = span_x
    if span_y > 0:
        grid_floor["eval_span_y_m"] = span_y
        grid_floor["demand_trib_width_m"] = span_y
    grid = _floor_grid_from_row(
        grid_floor,
        total_gfa_m2,
        column_span_m_override=column_span_m_override,
        grid_config=grid_config,
    )
    floor_area_m2 = float(grid.get("floor_area_m2", 0.0) or 0.0)
    column_count = float(grid.get("column_nodes_per_floor", 0.0) or 0.0) if floor_area_m2 > 0 else None
    column_density = float(grid.get("column_density_per_m2", 0.0) or 0.0)

    caps = pool.apply(lambda r: _column_capacity_kn(r, storey_height_m), axis=1)
    pool["_capacity_kn"] = caps
    checked_pool = pool[pool["_capacity_kn"].notna()].copy()
    # If at least one row can be checked, fail closed on the unchecked rows.
    # This keeps thin steel/timber columns from winning purely because their
    # catalog capacity metadata is missing. If no rows are checkable, preserve
    # legacy behavior so incomplete catalogs still produce exploratory results.
    selection_pool = checked_pool if not checked_pool.empty else pool.copy()
    selection_pool["_capacity_sort"] = selection_pool["_capacity_kn"].fillna(float("inf"))
    if moment_frame_columns and "moment_capacity" in pool.columns:
        selection_pool["_moment_capacity_knm"] = _moment_knm(selection_pool, "moment_capacity")
        selection_pool["_moment_capacity_sort"] = selection_pool["_moment_capacity_knm"].fillna(float("inf"))
    else:
        selection_pool["_moment_capacity_sort"] = float("inf")
    moment_demand_knm = (
        _interior_column_moment_demand(float(uls_area_load_kpa or 0.0), span_x, span_y)
        if moment_frame_columns
        else 0.0
    )

    # ── optional ACI practical minimum dimension (off by default) ──────────
    # Eligibility constraint applied before ranking, not a post-selection
    # resize: rows failing the minimum are removed from the candidate pool
    # entirely, exactly like the existing capacity/moment eligibility
    # filters above. `capacity_pool` (pre-filter) is retained only to
    # determine, per storey, whether the practical minimum actually excluded
    # a smaller capacity-adequate candidate (governing-reason diagnostic);
    # it never participates in selection itself.
    capacity_pool = selection_pool
    if column_min_dimension_m > 0 and not selection_pool.empty:
        is_aci_rc = selection_pool.apply(_is_aci_rc_column_row, axis=1)
        w_m = _section_dim_m(selection_pool, "column_width") if "column_width" in selection_pool.columns else pd.Series(float("nan"), index=selection_pool.index)
        d_m = _section_dim_m(selection_pool, "column_depth") if "column_depth" in selection_pool.columns else pd.Series(float("nan"), index=selection_pool.index)
        min_dim_m = pd.concat([w_m, d_m], axis=1).min(axis=1)
        # Both rectangular dimensions must individually satisfy the minimum,
        # i.e. the section's *smaller* side must clear it. Rows with unknown
        # dimensions cannot be verified and fail closed rather than pass.
        below_min = is_aci_rc & (min_dim_m.isna() | min_dim_m.lt(column_min_dimension_m))
        selection_pool = selection_pool[~below_min].copy()

    selected: list[pd.Series] = []
    schedule: list[dict[str, Any]] = []
    governing_reasons: list[str] = []

    demand_levels = (
        [(floor_index, storeys - floor_index) for floor_index in range(storeys)]
        if columns_by_floor
        else [(None, (storeys + 1) / 2.0)]
    )

    # Steel columns are conventionally fabricated/erected as one repeated
    # section over the full building height (or a small number of splice
    # zones), not individually re-optimised every storey the way cast-in-situ
    # RC columns commonly are (formwork/rebar detailing already varies floor
    # to floor for RC, so per-floor optimisation matches real practice there).
    # Standardise steel schedules to the single section that satisfies the
    # worst-case (ground-storey) demand and reuse it at every level.
    _pool_material = (
        selection_pool["material_family"].astype(str).str.strip().str.lower()
        if "material_family" in selection_pool.columns
        else pd.Series(dtype=str)
    )
    _standardize_steel_schedule = columns_by_floor and _pool_material.eq("steel").any()

    _standard_choice: pd.Series | None = None
    _standard_reason: str = "capacity_governed"
    for floor_index, floors_supported in demand_levels:
        if _standardize_steel_schedule and _standard_choice is not None:
            choice = _standard_choice
            reason = _standard_reason
        else:
            demand_kn = float(uls_area_load_kpa or 0.0) * bay_area * floors_supported
            adequate = selection_pool[
                selection_pool["_capacity_sort"].ge(demand_kn)
                & selection_pool["_moment_capacity_sort"].ge(moment_demand_knm)
            ]
            if adequate.empty:
                if column_min_dimension_m > 0:
                    capacity_only_adequate = capacity_pool[
                        capacity_pool["_capacity_sort"].ge(demand_kn)
                        & capacity_pool["_moment_capacity_sort"].ge(moment_demand_knm)
                    ]
                    if not capacity_only_adequate.empty:
                        logger.warning(
                            "[assembly] No column meets both axial/moment demand %.0f kN / "
                            "%.0f kNm AND the configured practical minimum dimension "
                            "%.0f mm (%d capacity-adequate candidate(s) exist below that "
                            "minimum and were excluded, not silently substituted). "
                            "Add a larger practical-minimum-compliant family to the "
                            "catalog, or lower the configured minimum.",
                            demand_kn, moment_demand_knm, column_min_dimension_m * 1000,
                            len(capacity_only_adequate),
                        )
                        return {}
                logger.debug(
                    "[assembly] No columns pass axial/moment demand %.0f kN / %.0f kNm "
                    "(uls=%.2f kPa, bay=%.1f×%.1f m, floors_supported=%s)",
                    demand_kn, moment_demand_knm, uls_area_load_kpa, span_x, span_y, floors_supported,
                )
                return {}
            choice = _pick_ec2_verified_column(
                adequate, demand_kn=demand_kn, moment_demand_knm=moment_demand_knm,
                bay_area_m2=bay_area,
            )
            if choice is None:
                logger.debug(
                    "[assembly] No capacity-adequate column passes the EC2 re-check at "
                    "the self-weight-inclusive demand %.0f kN", demand_kn,
                )
                return {}
            reason = "capacity_governed"
            if column_min_dimension_m > 0:
                chosen_area = _column_section_area_m2_row(choice)
                capacity_only_adequate = capacity_pool[
                    capacity_pool["_capacity_sort"].ge(demand_kn)
                    & capacity_pool["_moment_capacity_sort"].ge(moment_demand_knm)
                ]
                if not capacity_only_adequate.empty and chosen_area is not None:
                    smaller_by_capacity_alone = capacity_only_adequate.apply(
                        lambda r: (a := _column_section_area_m2_row(r)) is not None and a < chosen_area - 1e-9,
                        axis=1,
                    )
                    if bool(smaller_by_capacity_alone.any()):
                        reason = "practical_minimum_governed"
            if _standardize_steel_schedule:
                _standard_choice = choice
                _standard_reason = reason
        selected.append(choice)
        governing_reasons.append(reason)
        if columns_by_floor:
            schedule.append({
                "floor": floor_index,
                "column": choice.get("system_family", choice.get("column_family_id")),
                "governing_reason": reason,
            })
        else:
            schedule.append({
                "floor": "average",
                "column": choice.get("system_family", choice.get("column_family_id")),
                "governing_reason": reason,
            })

    _internal_cols = ["_capacity_kn", "_capacity_sort", "_moment_capacity_knm", "_moment_capacity_sort"]
    selected_df = pd.DataFrame([s.drop(labels=[c for c in _internal_cols if c in s.index]).to_dict() for s in selected])
    representative = selected[0].drop(labels=[c for c in _internal_cols if c in selected[0].index])

    out: dict[str, Any] = {"representative": representative}
    segment_weight = storeys / floorplates if floorplates > 0 else 1.0
    for col in _COLUMN_AVG_COLS:
        vals = None
        if storey_height_m > 0 and bay_area > 0:
            for material in ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]:
                if col == f"{material}_volume_per_m2":
                    raw_vals = [
                        _column_raw_quantity_per_m2(row, material, storey_height_m, column_density)
                        for _, row in selected_df.iterrows()
                    ]
                    if any(v is not None for v in raw_vals):
                        vals = pd.Series([float(v or 0.0) for v in raw_vals])
                    break
                if col == f"{material}_mass_per_m2":
                    raw_vals = [
                        _column_raw_quantity_per_m2(row, material, storey_height_m, column_density)
                        for _, row in selected_df.iterrows()
                    ]
                    density = _material_density_kg_m3(material)
                    if density > 0 and any(v is not None for v in raw_vals):
                        vals = pd.Series([float(v or 0.0) * density for v in raw_vals])
                    break
        if vals is None:
            vals = (
                pd.to_numeric(selected_df[col], errors="coerce").fillna(0.0)
                if col in selected_df.columns
                else pd.Series([0.0] * len(selected_df))
            )
        out[col] = float(vals.mean() * segment_weight)

    for col, key in [("column_depth", "avg_column_depth"), ("column_width", "avg_column_width")]:
        if col in selected_df.columns:
            vals = pd.to_numeric(selected_df[col], errors="coerce").dropna()
            if not vals.empty:
                out[key] = float(vals.mean())

    unique_reasons = sorted(set(governing_reasons)) if governing_reasons else ["capacity_governed"]
    out["column_governing_reason"] = "+".join(unique_reasons)
    out["column_governing_reasons_by_floor"] = list(governing_reasons)
    out["column_min_dimension_m"] = float(column_min_dimension_m)

    # ── optional below-grade (parking-level) column segment (off by default) ──
    # Additive only: computed and added to the already-scaled per-m2 output
    # above, never mixed into the above-grade averaging/segment_weight math,
    # so this block is fully inert when column_below_grade_levels == 0 and
    # cannot perturb any existing above-grade result.
    out["column_below_grade_levels"] = int(column_below_grade_levels)
    if column_below_grade_levels > 0 and storey_height_m > 0 and floorplates > 0 and bay_area > 0:
        below_grade_demand_kn = float(uls_area_load_kpa or 0.0) * bay_area * storeys
        adequate_bg = selection_pool[
            selection_pool["_capacity_sort"].ge(below_grade_demand_kn)
            & selection_pool["_moment_capacity_sort"].ge(moment_demand_knm)
        ]
        bg_choice = (
            _pick_ec2_verified_column(
                adequate_bg, demand_kn=below_grade_demand_kn,
                moment_demand_knm=moment_demand_knm, bay_area_m2=bay_area,
            )
            if not adequate_bg.empty else None
        )
        if bg_choice is None:
            logger.warning(
                "[assembly] column_below_grade_levels=%d requested but no eligible "
                "column satisfies the below-grade segment's accumulated demand "
                "%.0f kN (capacity and EC2 re-check); below-grade quantity was NOT "
                "added (fail-closed, no silent substitution).",
                column_below_grade_levels, below_grade_demand_kn,
            )
        else:
            bg_reason = "capacity_governed"
            if column_min_dimension_m > 0:
                bg_area = _column_section_area_m2_row(bg_choice)
                if bg_area is not None:
                    smaller_bg = capacity_pool[
                        capacity_pool["_capacity_sort"].ge(below_grade_demand_kn)
                        & capacity_pool["_moment_capacity_sort"].ge(moment_demand_knm)
                    ].apply(lambda r: (a := _column_section_area_m2_row(r)) is not None and a < bg_area - 1e-9, axis=1)
                    if bool(smaller_bg.any()):
                        bg_reason = "practical_minimum_governed"
            level_scale = float(column_below_grade_levels) / float(floorplates)
            for material in ["concrete", "structural_steel", "rebar", "pt", "timber", "screed"]:
                per_m2 = _column_raw_quantity_per_m2(bg_choice, material, storey_height_m, column_density)
                if per_m2 is None:
                    continue
                addition = per_m2 * level_scale
                vol_key = f"{material}_volume_per_m2"
                if vol_key in out:
                    out[vol_key] += addition
                mass_key = f"{material}_mass_per_m2"
                density = _material_density_kg_m3(material)
                if mass_key in out and density > 0:
                    out[mass_key] += addition * density
            out["column_below_grade_section"] = bg_choice.get("system_family", bg_choice.get("column_family_id"))
            out["column_below_grade_governing_reason"] = bg_reason
            out["column_below_grade_count"] = None if column_count is None else float(column_count)
            out["column_below_grade_segment_length_m"] = storey_height_m * float(column_below_grade_levels)
            out["column_below_grade_demand_kn"] = below_grade_demand_kn
            _bg_cap = bg_choice.get("_capacity_kn")
            out["column_below_grade_utilization"] = (
                float(below_grade_demand_kn) / float(_bg_cap) if _bg_cap else None
            )

    variants = [str(item["column"]) for item in schedule]
    families = [str(item["column"]) for item in schedule]
    unique_variants = list(dict.fromkeys(variants))
    unique_families = list(dict.fromkeys(families))
    out["variant_summary"] = unique_variants[0] if len(unique_variants) == 1 else " | ".join(unique_variants)
    out["family_summary"] = unique_families[0] if len(unique_families) == 1 else " | ".join(unique_families)
    out["unique_variants"] = len(unique_variants)
    out["column_count_per_floor"] = None if column_count is None else float(column_count)
    out["column_grid_bays_x"] = int(grid.get("beam_bays_x", 0) or 0)
    out["column_grid_bays_y"] = int(grid.get("beam_bays_y", 0) or 0)
    out["column_gridlines_x"] = int(grid.get("column_gridlines_x", 0) or 0)
    out["column_gridlines_y"] = int(grid.get("column_gridlines_y", 0) or 0)
    out["column_plan_length_x_m"] = float(grid.get("plan_length_x_m", 0.0) or 0.0)
    out["column_plan_length_y_m"] = float(grid.get("plan_length_y_m", 0.0) or 0.0)
    out["column_bay_x_m"] = float(grid.get("bay_x_m", 0.0) or 0.0)
    out["column_bay_y_m"] = float(grid.get("bay_y_m", 0.0) or 0.0)
    out["column_density_per_m2"] = float(column_density)
    out["column_moment_demand_kNm"] = float(moment_demand_knm)
    if columns_by_floor:
        out["schedule_by_floor"] = "; ".join(
            f"floor {item['floor']}: {item['column']}"
            for item in schedule
        )
    else:
        out["schedule_by_floor"] = f"average axial load: {schedule[0]['column']}" if schedule else None
    return out


def _dominant_material_label(mat_totals: dict[str, float]) -> str:
    if not mat_totals:
        return "Unknown"
    key = max(mat_totals, key=lambda mat: abs(float(mat_totals.get(mat, 0.0) or 0.0)))
    return {
        "concrete": "Concrete",
        "structural_steel": "Structural Steel",
        "rebar": "Rebar",
        "pt": "Post-Tension",
        "timber": "Timber",
        "screed": "Screed",
    }.get(key, str(key).replace("_", " ").title())


def _assembly_family_label(floor_cat: Any, floor_type: Any, beam_mat: Any, col_mat: Any) -> str:
    floor = str(floor_type or floor_cat or "floor").replace("_", " ").title()
    col = str(col_mat or "Column").replace("_", " ").title()
    if beam_mat is None or str(beam_mat).lower() in {"", "nan", "none"}:
        return f"{floor} + {col} Columns"
    beam = str(beam_mat).replace("_", " ").title()
    if beam.lower() == col.lower():
        return f"{floor} + {col} Frame"
    return f"{floor} + {beam} Beam/{col} Col"


def _col(df: pd.DataFrame, *names: str) -> str:
    for name in names:
        if name in df.columns:
            return name
    return names[0]


class _MockFamily:
    """Lightweight stand-in for SystemFamily accepted by infer_structural_class."""
    def __init__(self, material_family: str | None, **meta: Any) -> None:
        self.material_family = material_family
        self.metadata = {k: v for k, v in meta.items() if v is not None}
        self.family_id = meta.get("floor_category") or meta.get("beam_category") or material_family or "unknown"


def _mock_family(material_family: str | None = None, **meta: Any) -> _MockFamily:
    return _MockFamily(material_family=material_family, **meta)
