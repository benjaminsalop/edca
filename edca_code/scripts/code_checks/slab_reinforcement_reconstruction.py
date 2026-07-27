"""
Opt-in, non-production reconstruction of two-way RC flat-plate slab
reinforcement into auditable regions (column strip / middle strip, top /
bottom, integrity, punching-shear studs, perimeter).

WHY THIS MODULE EXISTS
-----------------------
`aci_flatplate.py::check_aci_flat_plate_ddm` (the module actually selected
in production for MKA Design D and UCSB, via the "_punch_" flat-plate
families -- see the Part 1 audit) already performs a genuine ACI 318-19
Direct Design Method calculation for ONE direction (l1): total static
moment, longitudinal (support/midspan) distribution, and column-strip /
middle-strip lateral distribution. It then represents the SECOND orthogonal
direction by doubling that one-direction result (`aci_flatplate.py:282-292`,
`rebar_volume_m3_per_m2 = 2.0 * rebar_volume_one_dir_m3_per_m2`), rather than
running an independent DDM design for l2. It also has no integrity
reinforcement, no discrete bar/spacing detailing, and folds any exterior
edge condition into the same column-strip-negative bucket used everywhere
else.

This module does NOT change any of that. It is a separate, opt-in
reconstruction that:
  1. Runs direction 1 and direction 2 as two independent DDM designs (by
     calling `check_aci_flat_plate_ddm` twice, once with l1/l2 as given and
     once with them swapped), instead of doubling one direction's result.
  2. Splits the result into explicit, auditable regions: column-strip top,
     column-strip bottom, middle-strip top, middle-strip bottom, for each
     direction (8 flexural regions total).
  3. Adds two capabilities absent from every production slab module:
     structural integrity reinforcement (ACI 318-19 8.7.4.2) and discrete
     bar-size/spacing detailing (rather than a smeared mm^2/m rate).
  4. Reuses `check_punching_shear_with_reinforcement` for the punching/stud
     line item (unchanged from production's own math).
  5. Reports an explicit, separate "perimeter/edge" line to make clear that
     exterior-negative moment is already captured at 100% column-strip
     (ACI Table 8.10.5.2, beta_t=0) within the column-strip-top regions
     above, and NOT double-counted as an extra perimeter allowance.
  6. Keeps a purely-optional, clearly-labelled "detailing allowance" (laps,
     anchorage, wastage) as a separate additive line item, never blended
     into the code-required steel mass.

This module is standalone: it is not imported by run_edca.py, does not
alter any catalog row, ranking weight, carbon factor, or selected floor
system, and importing it has zero effect on production output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from edca_code.scripts.code_checks.aci_flatplate import (
    _As_min_slab_mm2_per_m,
    _CS_FRACTION_EXT_NEG,
    _CS_FRACTION_POSITIVE,
    _cs_fraction_negative,
    _flexure_As_mm2_per_m,
    check_aci_flat_plate_ddm,
    check_punching_shear_with_reinforcement,
)

STEEL_DENSITY_KG_M3 = 7850.0

# ACI-metric-equivalent deformed bar diameters (#3 - #8), ascending.
_BAR_SIZES_MM = [9.5, 12.7, 15.9, 19.1, 22.2, 25.4]
_BAR_AREAS_MM2 = {d: math.pi / 4.0 * d ** 2 for d in _BAR_SIZES_MM}
_MIN_PRACTICAL_SPACING_MM = 75.0
_SPACING_ROUND_MM = 5.0

# Typical published rebar take-off allowance for laps/anchorage tails/wastage
# on a slab mat (e.g. CRSI/PCA placing-drawing rules of thumb quote ~5-10%
# for slab reinforcement, higher than a straight development-length
# calculation alone because it also covers off-cuts and chair/support bar
# waste). This is a CONSTRUCTABILITY ALLOWANCE, not an ACI 318 requirement,
# and is reported strictly as a separate, optional line (Scenario C only).
DEFAULT_DETAILING_ALLOWANCE_FRACTION = 0.08


def _select_bar_and_spacing(As_per_m_mm2: float, h_mm: float) -> tuple[float, float]:
    """Pick the smallest standard bar size whose resulting spacing is both
    <= the ACI 318-19 8.7.2.2-style maximum (min(2h, 450mm)) and
    >= a practical minimum placing spacing (75mm)."""
    max_spacing = min(2.0 * h_mm, 450.0)
    if As_per_m_mm2 <= 0:
        return _BAR_SIZES_MM[0], max_spacing
    for d in _BAR_SIZES_MM:
        area = _BAR_AREAS_MM2[d]
        raw_spacing = area * 1000.0 / As_per_m_mm2
        spacing = math.floor(raw_spacing / _SPACING_ROUND_MM) * _SPACING_ROUND_MM
        spacing = min(spacing, max_spacing)
        if spacing >= _MIN_PRACTICAL_SPACING_MM:
            return d, spacing
    # Largest bar still can't reach practical spacing -> use it at the
    # tightest practical spacing (very heavily reinforced section).
    return _BAR_SIZES_MM[-1], _MIN_PRACTICAL_SPACING_MM


@dataclass
class ReinforcementRegion:
    name: str
    direction: str          # "dir1" | "dir2" | "n/a"
    strip: str               # "column_strip" | "middle_strip" | "n/a"
    layer: str                # "top" | "bottom" | "n/a"
    width_m: float = 0.0       # transverse extent the bars are distributed over
    length_m: float = 0.0      # span the bars run parallel to
    repeated_count: int = 0     # number of parallel bars in this region, one panel
    design_moment_kNm: float = 0.0
    As_required_mm2_per_m: float = 0.0   # pre-minimum flexural demand
    As_min_mm2_per_m: float = 0.0        # ACI 24.4.3.2 shrinkage/temperature floor
    As_governing_mm2_per_m: float = 0.0
    governing_reason: str = ""
    bar_size_mm: float = 0.0
    bar_spacing_mm: float = 0.0
    total_bar_length_m: float = 0.0
    steel_mass_kg: float = 0.0     # per one representative panel
    code_required: bool = True
    notes: str = ""


@dataclass
class ReconstructionResult:
    status: str = "OK"
    error: str = ""
    h_m: float = 0.0
    l1_m: float = 0.0
    l2_m: float = 0.0
    panel_count: float = 1.0
    regions: List[ReinforcementRegion] = field(default_factory=list)

    code_required_mass_kg_per_panel: float = 0.0
    code_required_mass_kg_total: float = 0.0
    detailing_allowance_fraction: float = 0.0
    detailing_allowance_mass_kg_total: float = 0.0
    total_with_allowance_mass_kg_total: float = 0.0

    dir1_ddm: Optional[Dict[str, Any]] = None
    dir2_ddm: Optional[Dict[str, Any]] = None
    punching: Optional[Dict[str, Any]] = None

    raw: Dict[str, Any] = field(default_factory=dict)


def _direction_regions(
    *, direction_label: str, h_m: float, l1_m: float, l2_m: float,
    ddm: Dict[str, Any], f_ck_MPa: float, f_yk_MPa: float,
) -> List[ReinforcementRegion]:
    """Rebuild the pre-minimum (flexure-only) demand and the CS/MS widths for
    one DDM direction, mirroring aci_flatplate.py's own distribution steps
    (lines ~239-273) but keeping the pre-clamp flexural value visible so the
    governing reason (flexure vs. minimum) can be reported per region --
    `check_aci_flat_plate_ddm` itself does not expose this distinction."""
    d_m = ddm["d_m"]
    d_mm = d_m * 1000.0
    h_mm = h_m * 1000.0
    M_neg = ddm["M_neg_kNm"]
    M_pos = ddm["M_pos_kNm"]

    l2_over_l1 = l2_m / l1_m if l1_m > 0 else 1.0
    cs_frac_for_ms_sizing = _cs_fraction_negative(l2_over_l1)
    cs_width_m = min(l1_m, l2_m) / 2.0
    ms_width_m = max(l2_m - cs_width_m, 1e-6)

    M_cs_neg = M_neg * _CS_FRACTION_EXT_NEG
    M_ms_neg = M_neg * (1.0 - cs_frac_for_ms_sizing)
    M_cs_pos = M_pos * _CS_FRACTION_POSITIVE
    M_ms_pos = M_pos * (1.0 - _CS_FRACTION_POSITIVE)

    As_min = _As_min_slab_mm2_per_m(1000.0, h_mm, f_yk_MPa)

    specs = [
        ("column_strip", "top", cs_width_m, M_cs_neg),
        ("column_strip", "bottom", cs_width_m, M_cs_pos),
        ("middle_strip", "top", ms_width_m, M_ms_neg),
        ("middle_strip", "bottom", ms_width_m, M_ms_pos),
    ]

    regions: List[ReinforcementRegion] = []
    for strip, layer, width_m, M_kNm in specs:
        As_flex = _flexure_As_mm2_per_m(M_kNm / width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
        if As_flex >= As_min:
            As_gov = As_flex
            reason = "flexural demand governs (ACI 318-19 Ch.22 rectangular stress block)"
        else:
            As_gov = As_min
            reason = "ACI 318-19 24.4.3.2 shrinkage/temperature minimum governs (flexural demand below minimum)"

        bar_mm, spacing_mm = _select_bar_and_spacing(As_gov, h_mm)
        n_bars = max(1, math.ceil(width_m * 1000.0 / spacing_mm))
        total_len_m = n_bars * l1_m if direction_label == "dir1" else n_bars * l1_m
        # NOTE: bars run parallel to the span being designed (the DDM
        # direction's own l1, which is l1_m as passed to this helper --
        # already correctly the swapped value when this is the dir2 call).
        mass_kg = n_bars * l1_m * _BAR_AREAS_MM2[bar_mm] * 1e-6 * STEEL_DENSITY_KG_M3

        regions.append(ReinforcementRegion(
            name=f"{direction_label}_{strip}_{layer}",
            direction=direction_label,
            strip=strip,
            layer=layer,
            width_m=width_m,
            length_m=l1_m,
            repeated_count=n_bars,
            design_moment_kNm=M_kNm,
            As_required_mm2_per_m=As_flex,
            As_min_mm2_per_m=As_min,
            As_governing_mm2_per_m=As_gov,
            governing_reason=reason,
            bar_size_mm=bar_mm,
            bar_spacing_mm=spacing_mm,
            total_bar_length_m=total_len_m,
            steel_mass_kg=mass_kg,
            code_required=True,
            notes="",
        ))
    return regions


def _integrity_region(
    *, direction_label: str, cs_bottom_region: ReinforcementRegion,
    column_dim_m: float, span_m: float,
) -> ReinforcementRegion:
    """ACI 318-19 8.7.4.2: at least two of the column-strip bottom bars/
    wires in each direction shall pass through the region bounded by the
    longitudinal reinforcement of the column and be made continuous through
    or spliced within that region.

    This is a PLACEMENT/CONTINUITY requirement, not an independent strength
    requirement -- it is normally satisfied by bars that are already part
    of the ordinary column-strip bottom mat computed above. This function
    checks whether the already-selected CS-bottom bar spacing puts at least
    two bars within the column's own width; if so, zero additional steel is
    required (and this is reported explicitly, to avoid double-counting
    against the CS-bottom region already listed). If not, the shortfall is
    reported as genuinely additional steel."""
    spacing_mm = cs_bottom_region.bar_spacing_mm
    bar_mm = cs_bottom_region.bar_size_mm
    n_through_column = math.floor(column_dim_m * 1000.0 / spacing_mm) + 1 if spacing_mm > 0 else 0
    required_bars = 2

    if n_through_column >= required_bars:
        return ReinforcementRegion(
            name=f"{direction_label}_integrity",
            direction=direction_label,
            strip="n/a",
            layer="bottom",
            width_m=column_dim_m,
            length_m=span_m,
            repeated_count=0,
            design_moment_kNm=0.0,
            As_required_mm2_per_m=0.0,
            As_min_mm2_per_m=0.0,
            As_governing_mm2_per_m=0.0,
            governing_reason=(
                f"satisfied by existing column-strip bottom steel: {n_through_column} bars "
                f"of the {bar_mm:.1f}mm @ {spacing_mm:.0f}mm CS-bottom mat already cross the "
                f"{column_dim_m*1000:.0f}mm column width (>= 2 required by ACI 318-19 8.7.4.2) "
                "-- no additional steel, not double-counted against the CS-bottom region above"
            ),
            bar_size_mm=bar_mm,
            bar_spacing_mm=spacing_mm,
            total_bar_length_m=0.0,
            steel_mass_kg=0.0,
            code_required=True,
            notes="integrity requirement met by continuity placement of existing CS-bottom bars",
        )

    shortfall = required_bars - n_through_column
    extra_len_m = shortfall * span_m
    extra_mass_kg = shortfall * span_m * _BAR_AREAS_MM2[bar_mm] * 1e-6 * STEEL_DENSITY_KG_M3
    return ReinforcementRegion(
        name=f"{direction_label}_integrity",
        direction=direction_label,
        strip="n/a",
        layer="bottom",
        width_m=column_dim_m,
        length_m=span_m,
        repeated_count=shortfall,
        design_moment_kNm=0.0,
        As_required_mm2_per_m=0.0,
        As_min_mm2_per_m=0.0,
        As_governing_mm2_per_m=0.0,
        governing_reason=(
            f"only {n_through_column} of {required_bars} required continuous bars cross the "
            f"column width at the CS-bottom spacing; {shortfall} additional continuous bar(s) added "
            "per ACI 318-19 8.7.4.2"
        ),
        bar_size_mm=bar_mm,
        bar_spacing_mm=spacing_mm,
        total_bar_length_m=extra_len_m,
        steel_mass_kg=extra_mass_kg,
        code_required=True,
        notes="additional continuous bottom bars beyond the CS-bottom mat",
    )


def _perimeter_region(direction_label: str) -> ReinforcementRegion:
    """Informational line item only: exterior negative moment is already
    carried at 100% column-strip (ACI Table 8.10.5.2, beta_t=0, no edge
    beam) inside the <direction>_column_strip_top region above. No separate
    perimeter/edge steel is added here -- this row exists so the audit
    trail explicitly states that fact rather than silently omitting it."""
    return ReinforcementRegion(
        name=f"{direction_label}_perimeter_edge",
        direction=direction_label,
        strip="n/a",
        layer="top",
        width_m=0.0,
        length_m=0.0,
        repeated_count=0,
        design_moment_kNm=0.0,
        As_required_mm2_per_m=0.0,
        As_min_mm2_per_m=0.0,
        As_governing_mm2_per_m=0.0,
        governing_reason=(
            "already captured at 100% column-strip within "
            f"{direction_label}_column_strip_top (ACI Table 8.10.5.2, beta_t=0); "
            "not a separate area, reported to prevent double counting"
        ),
        bar_size_mm=0.0,
        bar_spacing_mm=0.0,
        total_bar_length_m=0.0,
        steel_mass_kg=0.0,
        code_required=False,
        notes="informational only",
    )


def reconstruct_two_way_flat_plate(
    *,
    h_m: float,
    l1_m: float,
    l2_m: float,
    c1_m: float = 0.4572,
    c2_m: float = 0.4572,
    g_k_kPa: float,
    q_k_kPa: float,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 420.0,
    fyt_MPa: float = 420.0,
    panel_count: float = 1.0,
    column_type: str = "interior",
    include_detailing_allowance: bool = False,
    detailing_allowance_fraction: float = DEFAULT_DETAILING_ALLOWANCE_FRACTION,
) -> Dict[str, Any]:
    """Region-by-region reconstruction of two-way flat-plate reinforcement.

    Unlike `aci_flatplate.check_aci_flat_plate_ddm`, direction 2 is an
    independent DDM run (l1/l2 swapped), not a doubling of direction 1.
    Disabled by default everywhere it might be called -- this function is
    never invoked from run_edca.py or any production code path.
    """
    res = ReconstructionResult(h_m=h_m, l1_m=l1_m, l2_m=l2_m, panel_count=panel_count)

    dir1 = check_aci_flat_plate_ddm(
        h_m=h_m, l1_m=l1_m, l2_m=l2_m, c1_m=c1_m, c2_m=c2_m,
        g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
        log_messages=False,
    )
    dir2 = check_aci_flat_plate_ddm(
        h_m=h_m, l1_m=l2_m, l2_m=l1_m, c1_m=c2_m, c2_m=c1_m,
        g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
        log_messages=False,
    )
    res.dir1_ddm = dir1
    res.dir2_ddm = dir2

    if not dir1["success"] or not dir2["success"]:
        res.status = "FAILED"
        res.error = dir1.get("error") or dir2.get("error") or "DDM check failed"
        return _result_dict(res)

    regions: List[ReinforcementRegion] = []

    dir1_regions = _direction_regions(
        direction_label="dir1", h_m=h_m, l1_m=l1_m, l2_m=l2_m,
        ddm=dir1, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
    )
    dir2_regions = _direction_regions(
        direction_label="dir2", h_m=h_m, l1_m=l2_m, l2_m=l1_m,
        ddm=dir2, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
    )
    regions.extend(dir1_regions)
    regions.extend(dir2_regions)

    cs_bottom_dir1 = next(r for r in dir1_regions if r.strip == "column_strip" and r.layer == "bottom")
    cs_bottom_dir2 = next(r for r in dir2_regions if r.strip == "column_strip" and r.layer == "bottom")
    regions.append(_integrity_region(
        direction_label="dir1", cs_bottom_region=cs_bottom_dir1, column_dim_m=c2_m, span_m=l1_m,
    ))
    regions.append(_integrity_region(
        direction_label="dir2", cs_bottom_region=cs_bottom_dir2, column_dim_m=c1_m, span_m=l2_m,
    ))

    regions.append(_perimeter_region("dir1"))
    regions.append(_perimeter_region("dir2"))

    punching = check_punching_shear_with_reinforcement(
        Vu_kN=dir1["Vu_kN"], d_m=dir1["d_m"], c1_m=c1_m, c2_m=c2_m,
        f_ck_MPa=f_ck_MPa, fyt_MPa=fyt_MPa, column_type=column_type,
        log_messages=False,
    )
    res.punching = punching
    punch_mass = punching.get("total_stud_steel_kg", 0.0) if punching.get("reinforcement_required") else 0.0
    regions.append(ReinforcementRegion(
        name="punching_shear_studs",
        direction="n/a",
        strip="n/a",
        layer="n/a",
        width_m=0.0,
        length_m=0.0,
        repeated_count=punching.get("n_studs_per_line", 0) * punching.get("n_perimeter_lines", 0),
        design_moment_kNm=0.0,
        As_required_mm2_per_m=0.0,
        As_min_mm2_per_m=0.0,
        As_governing_mm2_per_m=0.0,
        governing_reason=(
            "bare-concrete punching envelope insufficient (ACI 318-19 22.6.5.2); headed-stud "
            "reinforcement sized per 22.6.6" if punching.get("reinforcement_required")
            else "bare-concrete punching envelope (ACI 318-19 22.6.5.2) already sufficient; no studs required"
        ),
        bar_size_mm=0.0,
        bar_spacing_mm=punching.get("stud_spacing_m", 0.0) * 1000.0,
        total_bar_length_m=0.0,
        steel_mass_kg=punch_mass,
        code_required=True,
        notes="separate hardware (headed shear studs), not flexural rebar",
    ))

    res.regions = regions
    code_required_mass_per_panel = sum(r.steel_mass_kg for r in regions if r.code_required)
    res.code_required_mass_kg_per_panel = code_required_mass_per_panel
    res.code_required_mass_kg_total = code_required_mass_per_panel * panel_count

    if include_detailing_allowance:
        res.detailing_allowance_fraction = detailing_allowance_fraction
        res.detailing_allowance_mass_kg_total = res.code_required_mass_kg_total * detailing_allowance_fraction
    res.total_with_allowance_mass_kg_total = (
        res.code_required_mass_kg_total + res.detailing_allowance_mass_kg_total
    )

    res.status = "OK"
    return _result_dict(res)


def _result_dict(res: ReconstructionResult) -> Dict[str, Any]:
    return {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "h_m": res.h_m,
        "l1_m": res.l1_m,
        "l2_m": res.l2_m,
        "panel_count": res.panel_count,
        "regions": res.regions,
        "code_required_mass_kg_per_panel": res.code_required_mass_kg_per_panel,
        "code_required_mass_kg_total": res.code_required_mass_kg_total,
        "detailing_allowance_fraction": res.detailing_allowance_fraction,
        "detailing_allowance_mass_kg_total": res.detailing_allowance_mass_kg_total,
        "total_with_allowance_mass_kg_total": res.total_with_allowance_mass_kg_total,
        "dir1_ddm": res.dir1_ddm,
        "dir2_ddm": res.dir2_ddm,
        "punching": res.punching,
    }
