"""Opt-in physical column-schedule reconstruction (interior/edge/corner).

Diagnostic/audit tool only.  Nothing in ``run_edca.py`` or
``assembly_summary.py`` imports this module, and it changes no production
selection, catalog, or protected golden-fixture behaviour.  It exists to
answer one question raised by the RC-column audit
(``COLUMN_SCOPE_AUDIT.md`` / ``RC_COLUMN_AXIAL_CAPACITY_FORENSIC_AUDIT.md`` /
``MKA_COLUMN_PRACTICAL_MINIMUM_DIAGNOSTIC.md``): production's
``_select_column_schedule`` (``edca_code/scripts/core/assembly_summary.py``)
designs **one representative column** at the full interior-bay tributary
demand (``uls_kpa * bay_x * bay_y * floors_supported``) and then scales that
single section by the total node count (``column_nodes_per_floor``).  Real
buildings have distinct interior/edge/corner tributary areas and column
schedules.  This module reconstructs the latter, using the exact same grid
inference (``_floor_grid_from_row``) and the exact same code-calculated
capacity functions (``rc_axial_capacity.py``) production already uses, so
the comparison isolates the tributary-classification assumption and nothing
else.

Call ``build_column_schedule(...)`` directly; it is never invoked
automatically by the pipeline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from edca_code.scripts.code_checks.rc_axial_capacity import (
    RCAxialCapacity,
    aci_tied_column_axial_capacity,
    ec2_braced_column_axial_capacity,
)

_CONCRETE_DENSITY_KG_M3 = 2400.0
_REBAR_DENSITY_KG_M3 = 7850.0

# EN 1992-1-2 Table 5.2a minimum column dimension (m), fire-rating proxy from
# storey count.  Mirrors edca_code/scripts/core/column_design_engine.py so the
# reconstruction applies the same practical-minimum rule EDCA already uses
# for EC2 columns (kept identical here rather than imported, since the
# production function is private and this module must not create a runtime
# dependency that could change if that engine is refactored).
def fire_min_dim_m(n_storeys: int) -> float:
    if n_storeys <= 3:
        return 0.200
    if n_storeys <= 10:
        return 0.300
    return 0.350


# ---------------------------------------------------------------------------
# 1. Grid classification (audit point 1 / 12)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridClassification:
    gridlines_x: int
    gridlines_y: int
    interior: int
    edge: int
    corner: int

    @property
    def total(self) -> int:
        return self.interior + self.edge + self.corner


def classify_grid_nodes(n_bays_x: int, n_bays_y: int) -> GridClassification:
    """Split a rectangular column grid into interior / edge / corner counts.

    ``n_bays_x``/``n_bays_y`` are bay counts (gridlines = bays + 1), matching
    ``_floor_grid_from_row``'s ``beam_bays_x``/``beam_bays_y`` output.  A node
    at (i, j) is a corner if both i and j are at a plan boundary, an edge if
    exactly one is, and interior otherwise.
    """
    gx = max(1, int(n_bays_x)) + 1
    gy = max(1, int(n_bays_y)) + 1
    total = gx * gy
    corner = 4 if gx >= 2 and gy >= 2 else total
    interior = max(gx - 2, 0) * max(gy - 2, 0)
    edge = total - corner - interior
    return GridClassification(gridlines_x=gx, gridlines_y=gy, interior=interior, edge=edge, corner=corner)


@dataclass(frozen=True)
class TributaryAreas:
    interior_m2: float
    edge_m2: float
    corner_m2: float


def tributary_areas_m2(bay_x_m: float, bay_y_m: float) -> TributaryAreas:
    """Idealised tributary area per column class for a uniform rectangular grid.

    Interior columns carry a full bay in each direction; edge columns carry a
    half bay in the direction normal to the perimeter; corner columns carry a
    quarter bay.  This is the standard gravity-framing tributary-area rule
    (e.g. Wight & MacGregor, *Reinforced Concrete*), applied uniformly since
    EDCA's own grid inference does not track which edge (x or y) each
    perimeter node lies on.
    """
    bay_area = bay_x_m * bay_y_m
    return TributaryAreas(interior_m2=bay_area, edge_m2=bay_area / 2.0, corner_m2=bay_area / 4.0)


# ---------------------------------------------------------------------------
# 2. Per-class, per-storey-group demand and sizing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ColumnFamilyOption:
    """One catalog family/variant candidate, already resolved to SI units."""
    family_id: str
    variant_id: str
    width_m: float
    depth_m: float
    concrete_area_m2: float   # m2 of concrete per linear metre (= width*depth net of steel, catalog convention: gross)
    rebar_area_m2: float      # m2 of longitudinal steel per linear metre
    f_c_mpa: float
    f_y_mpa: float
    is_aci: bool


@dataclass
class ClassStoreyResult:
    column_class: str            # interior | edge | corner
    story_low: int                # 1-indexed, 1 = ground
    story_high: int
    count: int
    tributary_area_m2: float
    supported_floors: int
    service_axial_kn: float       # unfactored (dead+live characteristic estimate)
    factored_axial_kn: float      # N_Ed
    eccentricity_m: float
    moment_kn_m: float
    option: ColumnFamilyOption
    capacity: RCAxialCapacity
    utilization: float
    concrete_volume_m3: float     # this story group, all columns in class
    rebar_mass_kg: float          # this story group, all columns in class


def _min_eccentricity_m(depth_m: float) -> float:
    """ACI 318 / EC2-style minimum eccentricity floor: max(h/30, 20 mm)."""
    return max(depth_m / 30.0, 0.020)


def _capacity_for_option(opt: ColumnFamilyOption, reinforcement_ratio: float) -> RCAxialCapacity:
    if opt.is_aci:
        return aci_tied_column_axial_capacity(
            width_m=opt.width_m, depth_m=opt.depth_m,
            f_c_mpa=opt.f_c_mpa, f_y_mpa=opt.f_y_mpa,
            reinforcement_ratio=reinforcement_ratio,
        )
    return ec2_braced_column_axial_capacity(
        width_m=opt.width_m, depth_m=opt.depth_m,
        f_ck_mpa=opt.f_c_mpa, f_yk_mpa=opt.f_y_mpa,
        reinforcement_ratio=reinforcement_ratio,
    )


def _select_option(
    options: Sequence[ColumnFamilyOption],
    n_ed_kn: float,
    min_dim_m: float,
) -> tuple[ColumnFamilyOption, RCAxialCapacity] | None:
    """Smallest-area option (by concrete cross-section) whose code capacity
    and fire-rating minimum dimension both satisfy the demand."""
    best: tuple[float, ColumnFamilyOption, RCAxialCapacity] | None = None
    for opt in sorted(options, key=lambda o: o.width_m * o.depth_m):
        if min(opt.width_m, opt.depth_m) < min_dim_m:
            continue
        rho = opt.rebar_area_m2 / (opt.width_m * opt.depth_m) if opt.width_m * opt.depth_m > 0 else 0.0
        cap = _capacity_for_option(opt, rho)
        if cap.capacity_kn >= n_ed_kn:
            return opt, cap
    # nothing passes: return the largest available so the schedule still
    # reports a (failing) utilization rather than silently dropping the class
    if options:
        largest = max(options, key=lambda o: o.width_m * o.depth_m)
        rho = largest.rebar_area_m2 / (largest.width_m * largest.depth_m) if largest.width_m * largest.depth_m > 0 else 0.0
        return largest, _capacity_for_option(largest, rho)
    return None


def build_class_schedule(
    *,
    column_class: str,
    count: int,
    tributary_area_m2_: float,
    n_storeys: int,
    floor_to_floor_m: float,
    uls_area_load_kpa: float,
    service_area_load_kpa: float,
    options: Sequence[ColumnFamilyOption],
    storeys_by_floor: bool = True,
) -> list[ClassStoreyResult]:
    """Reconstruct a storey-by-storey schedule for one column class.

    Mirrors production's cumulative-load convention (storey s counts from
    the ground, s=1 carries all ``n_storeys`` levels above it) but applies
    the class's own tributary area instead of the single interior-bay value
    production uses for every column.
    """
    if count <= 0 or tributary_area_m2_ <= 0 or n_storeys <= 0:
        return []
    min_dim_m = fire_min_dim_m(n_storeys)
    results: list[ClassStoreyResult] = []
    n_levels = n_storeys if storeys_by_floor else 1
    for s in range(1, n_levels + 1):
        floors_supported = n_storeys - s + 1 if storeys_by_floor else n_storeys
        factored_kn = uls_area_load_kpa * tributary_area_m2_ * floors_supported
        service_kn = service_area_load_kpa * tributary_area_m2_ * floors_supported
        picked = _select_option(options, factored_kn, min_dim_m)
        if picked is None:
            continue
        opt, cap = picked
        ecc_m = _min_eccentricity_m(opt.depth_m)
        moment_knm = ecc_m * factored_kn
        story_height_m = floor_to_floor_m if storeys_by_floor else floor_to_floor_m * n_storeys
        concrete_vol_m3 = opt.width_m * opt.depth_m * story_height_m * count
        rebar_mass_kg = opt.rebar_area_m2 * story_height_m * count * _REBAR_DENSITY_KG_M3
        results.append(ClassStoreyResult(
            column_class=column_class,
            story_low=s, story_high=s,
            count=count,
            tributary_area_m2=tributary_area_m2_,
            supported_floors=floors_supported,
            service_axial_kn=service_kn,
            factored_axial_kn=factored_kn,
            eccentricity_m=ecc_m,
            moment_kn_m=moment_knm,
            option=opt,
            capacity=cap,
            utilization=(factored_kn / cap.capacity_kn) if cap.capacity_kn > 0 else float("inf"),
            concrete_volume_m3=concrete_vol_m3,
            rebar_mass_kg=rebar_mass_kg,
        ))
    return _collapse_identical_sections(results)


def _collapse_identical_sections(results: list[ClassStoreyResult]) -> list[ClassStoreyResult]:
    """Merge consecutive storeys that land on the same section into one
    schedule row (story_low..story_high), matching how a real drawing set
    groups repeated storeys rather than listing every floor separately."""
    if not results:
        return results
    merged: list[ClassStoreyResult] = [results[0]]
    for r in results[1:]:
        prev = merged[-1]
        if r.option.variant_id == prev.option.variant_id:
            prev.story_high = r.story_high
            prev.supported_floors = min(prev.supported_floors, r.supported_floors)
            prev.factored_axial_kn = max(prev.factored_axial_kn, r.factored_axial_kn)
            prev.service_axial_kn = max(prev.service_axial_kn, r.service_axial_kn)
            prev.moment_kn_m = max(prev.moment_kn_m, r.moment_kn_m)
            prev.utilization = max(prev.utilization, r.utilization)
            prev.concrete_volume_m3 += r.concrete_volume_m3
            prev.rebar_mass_kg += r.rebar_mass_kg
        else:
            merged.append(r)
    return merged


# ---------------------------------------------------------------------------
# 3. Top-level orchestration
# ---------------------------------------------------------------------------

@dataclass
class ColumnScheduleTakeoff:
    classification: GridClassification
    tributary: TributaryAreas
    rows: list[ClassStoreyResult]

    @property
    def total_concrete_volume_m3(self) -> float:
        return sum(r.concrete_volume_m3 for r in self.rows)

    @property
    def total_concrete_mass_kg(self) -> float:
        return self.total_concrete_volume_m3 * _CONCRETE_DENSITY_KG_M3

    @property
    def total_rebar_mass_kg(self) -> float:
        return sum(r.rebar_mass_kg for r in self.rows)

    def to_records(self) -> list[dict[str, Any]]:
        out = []
        for r in self.rows:
            out.append({
                "schedule_id": f"{r.column_class.upper()}-{r.story_low}"
                               + (f"to{r.story_high}" if r.story_high != r.story_low else ""),
                "story_range": f"{r.story_low}-{r.story_high}" if r.story_high != r.story_low else str(r.story_low),
                "column_class": r.column_class,
                "count": r.count,
                "tributary_area_m2": r.tributary_area_m2,
                "supported_floors": r.supported_floors,
                "service_axial_kn": r.service_axial_kn,
                "factored_axial_kn": r.factored_axial_kn,
                "eccentricity_m": r.eccentricity_m,
                "moment_kn_m": r.moment_kn_m,
                "family_id": r.option.family_id,
                "variant_id": r.option.variant_id,
                "width_m": r.option.width_m,
                "depth_m": r.option.depth_m,
                "rebar_area_m2_per_m": r.option.rebar_area_m2,
                "utilization": r.utilization,
                "concrete_volume_m3": r.concrete_volume_m3,
                "rebar_mass_kg": r.rebar_mass_kg,
            })
        return out


def build_column_schedule(
    *,
    n_bays_x: int,
    n_bays_y: int,
    bay_x_m: float,
    bay_y_m: float,
    n_storeys: int,
    floor_to_floor_m: float,
    uls_area_load_kpa: float,
    service_area_load_kpa: float,
    options: Sequence[ColumnFamilyOption],
    storeys_by_floor: bool = True,
    classes: Iterable[str] = ("interior", "edge", "corner"),
) -> ColumnScheduleTakeoff:
    classification = classify_grid_nodes(n_bays_x, n_bays_y)
    trib = tributary_areas_m2(bay_x_m, bay_y_m)
    counts = {"interior": classification.interior, "edge": classification.edge, "corner": classification.corner}
    areas = {"interior": trib.interior_m2, "edge": trib.edge_m2, "corner": trib.corner_m2}
    rows: list[ClassStoreyResult] = []
    for cls in classes:
        rows.extend(build_class_schedule(
            column_class=cls,
            count=counts[cls],
            tributary_area_m2_=areas[cls],
            n_storeys=n_storeys,
            floor_to_floor_m=floor_to_floor_m,
            uls_area_load_kpa=uls_area_load_kpa,
            service_area_load_kpa=service_area_load_kpa,
            options=options,
            storeys_by_floor=storeys_by_floor,
        ))
    return ColumnScheduleTakeoff(classification=classification, tributary=trib, rows=rows)


# ---------------------------------------------------------------------------
# 4. Side-by-side comparison against the existing normalized takeoff
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NormalizedTakeoff:
    """The current production single-representative-column result, supplied
    by the caller (e.g. read from an existing run's
    ``components/column/summary_lowest_overall.csv`` or a known reference
    value) rather than recomputed here, so this module has no dependency on
    output-file schema and cannot silently diverge from it."""
    total_column_count: int
    concrete_mass_kg: float
    rebar_mass_kg: float
    representative_section: str


@dataclass(frozen=True)
class ScheduleComparison:
    normalized: NormalizedTakeoff
    reconstructed: ColumnScheduleTakeoff

    @property
    def concrete_mass_delta_kg(self) -> float:
        return self.reconstructed.total_concrete_mass_kg - self.normalized.concrete_mass_kg

    @property
    def concrete_mass_delta_pct(self) -> float:
        base = self.normalized.concrete_mass_kg
        return (self.concrete_mass_delta_kg / base * 100.0) if base else float("nan")

    def summary(self) -> dict[str, Any]:
        return {
            "normalized_total_columns": self.normalized.total_column_count,
            "reconstructed_total_columns": self.reconstructed.classification.total,
            "normalized_concrete_mass_kg": self.normalized.concrete_mass_kg,
            "reconstructed_concrete_mass_kg": self.reconstructed.total_concrete_mass_kg,
            "concrete_mass_delta_kg": self.concrete_mass_delta_kg,
            "concrete_mass_delta_pct": self.concrete_mass_delta_pct,
            "normalized_rebar_mass_kg": self.normalized.rebar_mass_kg,
            "reconstructed_rebar_mass_kg": self.reconstructed.total_rebar_mass_kg,
            "normalized_representative_section": self.normalized.representative_section,
            "interior_count": self.reconstructed.classification.interior,
            "edge_count": self.reconstructed.classification.edge,
            "corner_count": self.reconstructed.classification.corner,
        }


def compare_schedules(normalized: NormalizedTakeoff, reconstructed: ColumnScheduleTakeoff) -> ScheduleComparison:
    return ScheduleComparison(normalized=normalized, reconstructed=reconstructed)


# ---------------------------------------------------------------------------
# 5. Catalog loader (reads the same canonical CSVs EDCA already ships; does
#    not modify them and is not imported by the production pipeline)
# ---------------------------------------------------------------------------

_FT_TO_M = 0.3048
_FT2_TO_M2 = _FT_TO_M ** 2
_PSI_TO_MPA = 0.00689476
_KSI_TO_MPA = 6.89476


def load_family_options(
    family_prefix: str,
    *,
    inputs_dir: str = "inputs/canonical",
) -> list[ColumnFamilyOption]:
    """Load every variant of every column family whose ``column_family_id``
    starts with ``family_prefix`` (e.g. ``"aci_gravity_column"``) from the
    canonical catalog CSVs, converted to SI units.

    This is a read-only, standalone loader duplicated from (not calling)
    ``setup/loaders.py`` so the audit module has no import-time dependency on
    the production catalog-loading pipeline and cannot be affected by
    changes to it (or vice versa).
    """
    import pandas as pd

    variants = pd.read_csv(f"{inputs_dir}/column_variants.csv")
    materials = pd.read_csv(f"{inputs_dir}/materials.csv").set_index("material_id")

    rows = variants[variants["column_family_id"].astype(str).str.startswith(family_prefix)]
    options: list[ColumnFamilyOption] = []
    seen_dims: set[tuple[float, float]] = set()
    for _, row in rows.iterrows():
        width_ft = float(row.get("column_width") or 0.0)
        depth_ft = float(row.get("column_depth") or 0.0)
        if width_ft <= 0 or depth_ft <= 0:
            continue
        dims_key = (round(width_ft, 6), round(depth_ft, 6))
        if dims_key in seen_dims:
            continue  # catalog carries multiple near-duplicate variants per section size
        concrete_id = str(row.get("material_concrete_id") or "")
        rebar_id = str(row.get("material_rebar_id") or "")
        if concrete_id not in materials.index or rebar_id not in materials.index:
            continue
        f_ck_raw = float(materials.loc[concrete_id, "concrete_f_ck"])
        f_yk_raw = float(materials.loc[rebar_id, "steel_fy"])
        f_ck_mpa = f_ck_raw * _PSI_TO_MPA if f_ck_raw > 100.0 else f_ck_raw
        f_yk_mpa = f_yk_raw * _KSI_TO_MPA if f_yk_raw < 100.0 else f_yk_raw
        rebar_area_ft2 = float(row.get("rebar_volume") or 0.0)  # ft2 per linear ft
        seen_dims.add(dims_key)
        options.append(ColumnFamilyOption(
            family_id=str(row["column_family_id"]),
            variant_id=str(row["column_variant_id"]),
            width_m=width_ft * _FT_TO_M,
            depth_m=depth_ft * _FT_TO_M,
            concrete_area_m2=width_ft * depth_ft * _FT2_TO_M2,
            rebar_area_m2=rebar_area_ft2 * _FT2_TO_M2,
            f_c_mpa=f_ck_mpa,
            f_y_mpa=f_yk_mpa,
            is_aci=True,
        ))
    return options
