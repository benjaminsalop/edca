"""
ACI 318 Direct Design Method (DDM) check for two-way flat plates
(column-supported, no beams between any supports).

This is the genuine column-strip/middle-strip DDM the existing catalog rows
(`aci_cip_flatplate_9p0in` .. `_12p0in` in floor_systems.csv) describe in
their own `source` field as "Flat slab flexure generated with simplified ACI
Direct Design Method-style strip distribution plus a punching-shear screen"
-- that generation process was never captured in code, so this module
reimplements it from the cited ACI 318-19 provisions directly, rather than
reusing rc_beam.py's EC2 beam-strip approximation (which is dimensionally
and methodologically a different code family and a different structural
idealization -- a two-way flat plate distributes moment between column
strips and middle strips per Ch. 8, not as a single 1D beam strip).

Methodology (ACI 318-19):
  1. Minimum thickness -- Table 8.3.1.1, no-drop-panel, fy=60,000 psi (420
     MPa) baseline, linearly adjusted for other fy per the table's own note.
     Uses the "exterior panel without edge beam" coefficient (ln/30), the
     most conservative of the table's three no-drop-panel cases, since a
     catalog row is reused across every panel position in a floor plate.
  2. Total factored static moment -- §8.10.3.2: Mo = qu*l2*ln^2/8.
  3. Longitudinal distribution -- Table 8.10.4.2, "slab without beams
     between interior supports, without edge beam" row (the applicable case
     for a pure flat plate with no beams anywhere), for both the end-span
     and interior-span conditions; the governing (larger) of the two is
     kept for each of "negative" and "positive" so one catalog row stays
     valid at any panel position, matching how the existing 9-12in rows are
     already used (not tied to a specific panel).
  4. Column-strip / middle-strip lateral distribution -- Table 8.10.5.2
     (negative, l2/l1-dependent) and Table 8.10.5.5 (positive, constant
     60% CS regardless of l2/l1), with beta_t=0 (no edge beam) so exterior
     negative moment is 100% column strip per Table 8.10.5.2.
  5. Per-strip flexural design -- Ch. 22 rectangular stress block,
     phi=0.9 (tension-controlled assumption, consistent with a lightly
     reinforced slab section), As,min per §24.4.3.2 (0.0018*b*h for Grade
     60, scaled for other fy per the section's own note).
  6. Punching shear screen -- simplified one-way-of-three ACI 318M 22.6.5.2
     equation, Vc = (1/3)*sqrt(f_ck_MPa)*bo*d, matching the "punching-shear
     screen" level of rigor already described in the existing catalog rows'
     own documentation (not the full three-equation envelope).

All inputs/outputs are SI (m, kN, MPa, mm^2) to match the rest of this
codebase; only the underlying code clauses are US-customary ACI 318, used
here via their official ACI 318M metric equivalents.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict

logger = logging.getLogger(__name__)

PHI_FLEXURE = 0.90          # ACI 318-19 Table 21.2.2, tension-controlled
PHI_SHEAR = 0.75             # ACI 318-19 Table 21.2.1
FY_BASELINE_MPA = 420.0      # Grade 60 (60,000 psi), the Table 8.3.1.1 baseline grade


@dataclass
class ACIFlatPlateResult:
    status: str = "OK"
    error: str = ""

    h_m: float = 0.0
    h_min_m: float = 0.0
    ln_m: float = 0.0
    l1_m: float = 0.0
    l2_m: float = 0.0
    d_m: float = 0.0

    qu_kPa: float = 0.0
    Mo_kNm: float = 0.0

    M_neg_kNm: float = 0.0
    M_pos_kNm: float = 0.0

    As_cs_neg_mm2_per_m: float = 0.0
    As_ms_neg_mm2_per_m: float = 0.0
    As_cs_pos_mm2_per_m: float = 0.0
    As_ms_pos_mm2_per_m: float = 0.0
    As_min_mm2_per_m: float = 0.0

    rebar_volume_m3_per_m2: float = 0.0

    Vu_kN: float = 0.0
    phiVc_kN: float = 0.0
    punching_pass: bool = True

    # Per-direction audit trail (2026-07-27 direction-2 independence fix --
    # see _ddm_one_direction). dir1 mirrors this dataclass's own top-level
    # M_neg_kNm/M_pos_kNm/As_*/rebar fields (kept for backward
    # compatibility with existing callers, which all pass a single "the
    # direction" design strip); dir2 is now a genuinely independent second
    # DDM run (own ln, Mo, CS/MS split, As) rather than a copy of dir1.
    dir1: Dict[str, Any] = field(default_factory=dict)
    dir2: Dict[str, Any] = field(default_factory=dict)
    governing_condition_dir1: str = ""
    governing_condition_dir2: str = ""
    total_rebar_area_mm2_per_m: float = 0.0

    raw: Dict[str, Any] = field(default_factory=dict)


def aci_min_flat_plate_thickness_m(
    ln_m: float,
    *,
    fy_MPa: float = FY_BASELINE_MPA,
    panel_condition: str = "ext_no_edge_beam",
) -> float:
    """ACI 318-19 Table 8.3.1.1 minimum thickness, no drop panels.

    panel_condition:
        "ext_no_edge_beam" -> ln/30  (most conservative, default)
        "ext_with_edge_beam" or "interior" -> ln/33
    Absolute minimum 0.125 m (5 in), no drop panels (table footnote a).
    fy adjustment per the table's own note: the table is calibrated to
    fy=420 MPa (60,000 psi); scale linearly by (0.8+fy/1380)/(0.8+420/1380)
    for other grades (1380 MPa ~= 200,000 psi, the note's own reference
    modulus-adjacent constant).
    """
    coeff = 30.0 if panel_condition == "ext_no_edge_beam" else 33.0
    h = ln_m / coeff
    if fy_MPa and abs(fy_MPa - FY_BASELINE_MPA) > 1e-6:
        h *= (0.8 + fy_MPa / 1380.0) / (0.8 + FY_BASELINE_MPA / 1380.0)
    return max(h, 0.125)


def _As_min_slab_mm2_per_m(b_mm: float, h_mm: float, fy_MPa: float) -> float:
    """ACI 318-19 24.4.3.2 minimum shrinkage/temperature (= slab flexural
    minimum under DDM) reinforcement, deformed Grade 60 bars: 0.0018*b*h,
    scaled by 0.0018*60000/fy for other grades, floor 0.0014*b*h."""
    fy_psi = fy_MPa / 0.00689476
    ratio = max(0.0018 * 60000.0 / fy_psi, 0.0014)
    return ratio * b_mm * h_mm


def _flexure_As_mm2_per_m(Mu_kNm_per_m: float, b_mm: float, d_mm: float,
                           f_ck_MPa: float, f_yk_MPa: float) -> float:
    """ACI 318 Ch.22 rectangular stress block, phi=0.9 tension-controlled."""
    if Mu_kNm_per_m <= 0 or d_mm <= 0:
        return 0.0
    Mu_Nmm = Mu_kNm_per_m * 1e6
    Rn = Mu_Nmm / (PHI_FLEXURE * b_mm * d_mm ** 2)
    disc = 1.0 - 2.0 * Rn / (0.85 * f_ck_MPa)
    if disc < 0:
        raise ValueError(f"Unfeasible geometry/materials: sqrt arg negative (Rn={Rn:.4g}). Section inadequate.")
    rho = (0.85 * f_ck_MPa / f_yk_MPa) * (1.0 - math.sqrt(disc))
    return rho * b_mm * d_mm


def _cs_fraction_negative(l2_over_l1: float) -> float:
    """Table 8.10.5.2 interior negative moment, % to column strip."""
    x = max(0.5, min(2.0, l2_over_l1))
    if x <= 1.0:
        return 0.75
    return 0.75 + (0.45 - 0.75) * (x - 1.0) / (2.0 - 1.0)


_CS_FRACTION_POSITIVE = 0.60   # Table 8.10.5.5, constant regardless of l2/l1
_CS_FRACTION_EXT_NEG = 1.00    # Table 8.10.5.2 exterior negative, beta_t=0 (no edge beam)


def _ddm_one_direction(
    *,
    h_m: float,
    l1_m: float,
    l2_m: float,
    c1_m: float,
    c2_m: float,
    g_k_kPa: float,
    q_k_kPa: float,
    f_ck_MPa: float,
    f_yk_MPa: float,
    c_nom_mm: float,
    phi_bar_mm: float,
) -> Dict[str, Any]:
    """One complete, independent ACI 318-19 DDM design strip: own ln, own
    minimum-thickness check, own total static moment Mo (§8.10.3.2), own
    longitudinal distribution (Table 8.10.4.2), own column-strip/middle-strip
    lateral distribution (Tables 8.10.5.2/8.10.5.5), own flexural design
    (Ch. 22) and own As,min floor (§24.4.3.2).

    This is exactly the calculation `check_aci_flat_plate_ddm` already
    performed for "direction 1" prior to 2026-07-27 -- extracted verbatim so
    it can be called a SECOND time with l1/l2 (and c1/c2) swapped to obtain
    a genuinely independent direction-2 design, instead of the previous
    `2.0 * direction_1` shortcut. Effective depth d_m is deliberately kept
    direction-independent (same cover/bar-diameter formula for both calls),
    preserving the existing single-mat assumption -- this is the one
    existing ACI design assumption explicitly preserved, not part of the
    direction-2 correction itself.
    """
    if h_m <= 0 or l1_m <= 0 or l2_m <= 0:
        raise ValueError(f"Invalid geometry: h_m={h_m}, l1_m={l1_m}, l2_m={l2_m}")

    ln_m = max(l1_m - c1_m, 0.65 * l1_m)

    h_min_m = aci_min_flat_plate_thickness_m(ln_m, fy_MPa=f_yk_MPa, panel_condition="ext_no_edge_beam")

    d_m = h_m - (c_nom_mm + phi_bar_mm / 2.0) / 1000.0
    if d_m <= 0:
        raise ValueError(f"Effective depth d={d_m*1000:.1f}mm <= 0; check cover/section.")

    # ── ULS load (ACI 318-19 5.3.1a governs for floor live load) ───────
    qu = 1.2 * g_k_kPa + 1.6 * q_k_kPa

    # ── Total factored static moment, §8.10.3.2, THIS direction's own l2/ln ──
    Mo = qu * l2_m * ln_m ** 2 / 8.0

    # ── Longitudinal distribution, Table 8.10.4.2 -- governing (larger) of
    #    end-span/interior-span so one catalog row stays valid anywhere. ──
    M_end_ext_neg = 0.26 * Mo
    M_end_pos = 0.52 * Mo
    M_end_int_neg = 0.70 * Mo
    M_int_neg = 0.65 * Mo
    M_int_pos = 0.35 * Mo

    M_neg = max(M_end_ext_neg, M_end_int_neg, M_int_neg)
    M_pos = max(M_end_pos, M_int_pos)

    # ── Column-strip / middle-strip lateral distribution, Table
    #    8.10.5.2 / 8.10.5.5 (beta_t=0, no edge beam), using THIS
    #    direction's own l2/l1 ratio. ─────────────────────────────────────
    l2_over_l1 = l2_m / l1_m if l1_m > 0 else 1.0
    cs_frac_interior = _cs_fraction_negative(l2_over_l1)
    cs_frac_for_cs_sizing = _CS_FRACTION_EXT_NEG           # 1.00 -> max CS demand
    cs_frac_for_ms_sizing = cs_frac_interior               # e.g. 0.75 -> leaves MS its largest share (1-0.75)
    cs_pos_frac = _CS_FRACTION_POSITIVE

    M_cs_neg = M_neg * cs_frac_for_cs_sizing
    M_ms_neg = M_neg * (1.0 - cs_frac_for_ms_sizing)
    M_cs_pos = M_pos * cs_pos_frac
    M_ms_pos = M_pos * (1.0 - cs_pos_frac)

    cs_width_m = min(l1_m, l2_m) / 2.0
    ms_width_m = max(l2_m - cs_width_m, 1e-6)

    d_mm = d_m * 1000.0

    As_cs_neg_flex = _flexure_As_mm2_per_m(M_cs_neg / cs_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    As_ms_neg_flex = _flexure_As_mm2_per_m(M_ms_neg / ms_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    As_cs_pos_flex = _flexure_As_mm2_per_m(M_cs_pos / cs_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
    As_ms_pos_flex = _flexure_As_mm2_per_m(M_ms_pos / ms_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)

    As_min_per_m = _As_min_slab_mm2_per_m(1000.0, h_m * 1000.0, f_yk_MPa)

    As_cs_neg = max(As_cs_neg_flex, As_min_per_m)
    As_ms_neg = max(As_ms_neg_flex, As_min_per_m)
    As_cs_pos = max(As_cs_pos_flex, As_min_per_m)
    As_ms_pos = max(As_ms_pos_flex, As_min_per_m)

    governs_flexure = (
        As_cs_neg_flex >= As_min_per_m or As_ms_neg_flex >= As_min_per_m
        or As_cs_pos_flex >= As_min_per_m or As_ms_pos_flex >= As_min_per_m
    )
    governing_condition = "flexure" if governs_flexure else "minimum_reinforcement"

    # ── Rebar area, THIS direction only, top+bottom (no 2x here -- the
    #    orthogonal direction is a separate call, combined by the caller). ──
    As_neg_avg = (As_cs_neg * cs_width_m + As_ms_neg * ms_width_m) / l2_m
    As_pos_avg = (As_cs_pos * cs_width_m + As_ms_pos * ms_width_m) / l2_m
    As_total_mm2_per_m = As_neg_avg + As_pos_avg

    return {
        "l1_m": l1_m, "l2_m": l2_m, "c1_m": c1_m, "c2_m": c2_m,
        "ln_m": ln_m, "h_min_m": h_min_m, "d_m": d_m, "qu_kPa": qu,
        "Mo_kNm": Mo, "M_neg_kNm": M_neg, "M_pos_kNm": M_pos,
        "cs_width_m": cs_width_m, "ms_width_m": ms_width_m,
        "As_cs_neg_mm2_per_m": As_cs_neg, "As_ms_neg_mm2_per_m": As_ms_neg,
        "As_cs_pos_mm2_per_m": As_cs_pos, "As_ms_pos_mm2_per_m": As_ms_pos,
        "As_min_mm2_per_m": As_min_per_m,
        "As_total_mm2_per_m": As_total_mm2_per_m,
        "governing_condition": governing_condition,
    }


def check_aci_flat_plate_ddm(
    *,
    h_m: float,
    l1_m: float,
    l2_m: float,
    c1_m: float = 0.4572,   # 18 in default column, matching this catalog's common gravity column
    c2_m: float = 0.4572,
    g_k_kPa: float,
    q_k_kPa: float,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 420.0,
    c_nom_mm: float = 25.0,
    phi_bar_mm: float = 16.0,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Design check for an ACI 318 two-way flat plate via the Direct Design
    Method (no beams between any supports).

    Parameters
    ----------
    h_m : slab overall depth being checked (m)
    l1_m : span in the direction of analysis, center-to-center of supports (m)
    l2_m : transverse span / design-strip width, center-to-center of supports (m)
    c1_m, c2_m : column dimension parallel / transverse to l1 (m)
    g_k_kPa, q_k_kPa : characteristic permanent / live load (kPa = kN/m^2),
        g_k should already include slab self-weight.

    Returns
    -------
    dict with success, status, As_min/CS/MS required reinforcement (all
    direction-1, kept for backward compatibility with existing callers),
    rebar_volume_m3_per_m2 (both directions combined -- direction 1 AND an
    independently-designed direction 2, see `dir2`/`total_rebar_area_mm2_per_m`
    below; NOT the previous `2.0 * direction_1` approximation), and a
    punching-shear pass/fail screen.

    2026-07-27 fix: direction 2 used to be obtained by doubling direction
    1's own top+bottom total (`rebar_volume_m3_per_m2 = 2.0 * ...`), which
    is only exact for a square, symmetric panel (l1==l2, c1==c2) and silently
    wrong for any rectangular bay. Direction 2 is now a fully independent
    second call into `_ddm_one_direction` with l1/l2 and c1/c2 swapped --
    its own ln, Mo, longitudinal distribution, CS/MS split, flexural design,
    and As,min check. For square symmetric panels dir2 is numerically
    identical to dir1 (as it must be); for rectangular panels it differs.
    """
    res = ACIFlatPlateResult(h_m=h_m, l1_m=l1_m, l2_m=l2_m)

    try:
        dir1 = _ddm_one_direction(
            h_m=h_m, l1_m=l1_m, l2_m=l2_m, c1_m=c1_m, c2_m=c2_m,
            g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
            c_nom_mm=c_nom_mm, phi_bar_mm=phi_bar_mm,
        )
        # Independent direction 2: own span/panel-width/tributary-width/
        # support-dimension inputs (l1<->l2, c1<->c2 swapped), not a copy.
        dir2 = _ddm_one_direction(
            h_m=h_m, l1_m=l2_m, l2_m=l1_m, c1_m=c2_m, c2_m=c1_m,
            g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
            c_nom_mm=c_nom_mm, phi_bar_mm=phi_bar_mm,
        )

        # Top-level fields mirror direction 1 (unchanged semantics/values
        # for every existing caller of this function).
        res.ln_m = dir1["ln_m"]
        res.h_min_m = dir1["h_min_m"]
        res.d_m = dir1["d_m"]
        res.qu_kPa = dir1["qu_kPa"]
        res.Mo_kNm = dir1["Mo_kNm"]
        res.M_neg_kNm = dir1["M_neg_kNm"]
        res.M_pos_kNm = dir1["M_pos_kNm"]
        res.As_cs_neg_mm2_per_m = dir1["As_cs_neg_mm2_per_m"]
        res.As_ms_neg_mm2_per_m = dir1["As_ms_neg_mm2_per_m"]
        res.As_cs_pos_mm2_per_m = dir1["As_cs_pos_mm2_per_m"]
        res.As_ms_pos_mm2_per_m = dir1["As_ms_pos_mm2_per_m"]
        res.As_min_mm2_per_m = dir1["As_min_mm2_per_m"]

        if h_m + 1e-6 < res.h_min_m and log_messages:
            logger.warning(
                "[aci_flatplate] h=%.3fm < Table 8.3.1.1 minimum %.3fm for ln=%.3fm",
                h_m, res.h_min_m, res.ln_m,
            )

        res.dir1 = dir1
        res.dir2 = dir2
        res.governing_condition_dir1 = dir1["governing_condition"]
        res.governing_condition_dir2 = dir2["governing_condition"]

        # ── Total reinforcement: genuine sum of two independently-designed
        #    orthogonal directions (dir1's own top+bottom + dir2's own
        #    top+bottom), replacing the old 2.0*dir1 shortcut. ──────────────
        total_As_mm2_per_m = dir1["As_total_mm2_per_m"] + dir2["As_total_mm2_per_m"]
        res.total_rebar_area_mm2_per_m = total_As_mm2_per_m
        res.rebar_volume_m3_per_m2 = total_As_mm2_per_m * 1e-6  # mm^2/m -> m^2/m = m^3/m^2

        # ── Punching shear screen, ACI 318M 22.6.5.2(a) (simplest of the
        #    three governing equations; matches the "punching-shear screen"
        #    rigor already described for the existing 9-12in catalog rows,
        #    not the full three-equation envelope). Punching demand/capacity
        #    do not depend on which direction is "direction 1", so this is
        #    unchanged and uses dir1's own d_m as before. ───────────────────
        d_m = dir1["d_m"]
        d_mm = d_m * 1000.0
        qu = dir1["qu_kPa"]
        bo_m = 2.0 * (c1_m + d_m) + 2.0 * (c2_m + d_m)
        Vu_kN = qu * (l1_m * l2_m - (c1_m + d_m) * (c2_m + d_m))
        Vc_kN = (1.0 / 3.0) * math.sqrt(f_ck_MPa) * (bo_m * 1000.0) * d_mm / 1000.0
        phiVc_kN = PHI_SHEAR * Vc_kN

        res.Vu_kN = Vu_kN
        res.phiVc_kN = phiVc_kN
        res.punching_pass = phiVc_kN >= Vu_kN

        if not res.punching_pass and log_messages:
            logger.warning(
                "[aci_flatplate] punching shear FAIL: Vu=%.1fkN > phiVc=%.1fkN (h=%.3fm, l1=%.2fm, l2=%.2fm)",
                Vu_kN, phiVc_kN, h_m, l1_m, l2_m,
            )

        res.status = "OK"

    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        if log_messages:
            logger.error("[aci_flatplate] check failed: %s", exc)

    return {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "h_m": res.h_m,
        "h_min_m": res.h_min_m,
        "ln_m": res.ln_m,
        "d_m": res.d_m,
        "qu_kPa": res.qu_kPa,
        "Mo_kNm": res.Mo_kNm,
        "M_neg_kNm": res.M_neg_kNm,
        "M_pos_kNm": res.M_pos_kNm,
        "As_cs_neg_mm2_per_m": res.As_cs_neg_mm2_per_m,
        "As_ms_neg_mm2_per_m": res.As_ms_neg_mm2_per_m,
        "As_cs_pos_mm2_per_m": res.As_cs_pos_mm2_per_m,
        "As_ms_pos_mm2_per_m": res.As_ms_pos_mm2_per_m,
        "As_min_mm2_per_m": res.As_min_mm2_per_m,
        "rebar_volume_m3_per_m2": res.rebar_volume_m3_per_m2,
        "Vu_kN": res.Vu_kN,
        "phiVc_kN": res.phiVc_kN,
        "punching_pass": res.punching_pass,
        # Additive diagnostic fields (2026-07-27 direction-2 independence
        # fix) -- existing keys above are all unchanged in name and meaning.
        "dir1": res.dir1,
        "dir2": res.dir2,
        "governing_condition_dir1": res.governing_condition_dir1,
        "governing_condition_dir2": res.governing_condition_dir2,
        "total_rebar_area_mm2_per_m": res.total_rebar_area_mm2_per_m,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Punching shear WITH shear reinforcement (ACI 318-19 22.6.6, headed shear
# stud rails) -- the capability missing from check_aci_flat_plate_ddm's
# simplified screen above. MKA's C and D options both select thicker slabs
# than their own source (~8in/~10in vs EDCA's 12in) purely because thinner
# slabs fail that bare-concrete screen; the source-plausible thicknesses may
# rely on exactly this kind of reinforcement, standard practice for punching-
# critical flat plates.
# ─────────────────────────────────────────────────────────────────────────────

PHI_SHEAR_PUNCHING = 0.75          # ACI 318-19 Table 21.2.1
LAMBDA_NORMAL_WEIGHT = 1.0         # ACI 318-19 19.2.4.2, normal-weight concrete
STUD_RAIL_SPACING_RATIO = 0.75     # s <= 0.75d between peripheral stud lines, ACI 318-19 8.7.7.1.2
VC_REDUCED_WITH_REINF_FACTOR = 0.17  # ACI 318-19 22.6.6.3, concrete contribution once shear reinf present
VN_MAX_STUD_FACTOR = 0.5            # ACI 318-19 22.6.6.4(b), max total vn for headed stud reinforcement
STUD_SHANK_DIA_MM_DEFAULT = 19.0    # a common commercially available stud-rail shank diameter
STUD_STEEL_DENSITY_KG_M3 = 7850.0
STUD_HARDWARE_MASS_ALLOWANCE = 1.15  # 15% allowance for stud heads/base rail steel beyond the bare shank


@dataclass
class PunchingShearReinforcedResult:
    status: str = "OK"
    error: str = ""

    bo_m: float = 0.0
    Vu_kN: float = 0.0
    vc_bare_MPa: float = 0.0
    phiVc_bare_kN: float = 0.0
    bare_concrete_pass: bool = True

    reinforcement_required: bool = False
    vc_reduced_MPa: float = 0.0
    vs_required_MPa: float = 0.0
    vn_MPa: float = 0.0
    vn_max_MPa: float = 0.0
    within_vn_max: bool = True

    n_perimeter_lines: int = 0
    stud_spacing_m: float = 0.0
    outer_perimeter_m: float = 0.0
    Av_per_line_mm2: float = 0.0
    n_studs_per_line: int = 0
    total_stud_steel_kg: float = 0.0

    punching_pass: bool = True

    raw: Dict[str, Any] = field(default_factory=dict)


def _vc_bare_envelope_MPa(*, f_ck_MPa: float, beta: float, alpha_s: float, bo_m: float, d_m: float) -> float:
    """ACI 318-19 22.6.5.2, governing (minimum) of the three bare-concrete
    punching shear stress limits. beta = long/short column side ratio;
    alpha_s = 40 (interior), 30 (edge), 20 (corner) column."""
    lam = LAMBDA_NORMAL_WEIGHT
    v1 = 0.33 * lam * math.sqrt(f_ck_MPa)
    v2 = 0.17 * (1.0 + 2.0 / max(beta, 1.0)) * lam * math.sqrt(f_ck_MPa)
    v3 = 0.083 * (alpha_s * d_m / max(bo_m, 1e-9) + 2.0) * lam * math.sqrt(f_ck_MPa)
    return min(v1, v2, v3)


def check_punching_shear_with_reinforcement(
    *,
    Vu_kN: float,
    d_m: float,
    c1_m: float,
    c2_m: float,
    f_ck_MPa: float,
    fyt_MPa: float = 420.0,
    column_type: str = "interior",
    stud_shank_dia_mm: float = STUD_SHANK_DIA_MM_DEFAULT,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """ACI 318-19 punching shear check with headed shear stud reinforcement.

    Adds shear reinforcement only when the bare-concrete envelope (22.6.5.2)
    is exceeded. When reinforcement is required: reduced concrete
    contribution vc=0.17*lambda*sqrt(f_ck) (22.6.6.3), required stud
    contribution vs to close the gap, checked against the maximum permitted
    total vn=0.5*lambda*sqrt(f_ck) for stud-rail systems (22.6.6.4(b)) --
    exceeding that maximum means the section is genuinely inadequate no
    matter how much reinforcement is added (thickness must increase).
    Reinforcement-zone extent: peripheral stud lines at s<=0.75d
    (8.7.7.1.2) continue outward until the shear stress at the next
    perimeter (governed by the growing perimeter length alone, demand held
    conservatively constant) drops back under the bare-concrete envelope at
    that larger perimeter, per 8.7.7.1.9's own extent requirement.

    column_type: "interior" (alpha_s=40), "edge" (30), or "corner" (20).
    """
    res = PunchingShearReinforcedResult()
    try:
        if Vu_kN <= 0 or d_m <= 0 or c1_m <= 0 or c2_m <= 0:
            raise ValueError(f"Invalid input: Vu={Vu_kN}, d={d_m}, c1={c1_m}, c2={c2_m}")

        alpha_s = {"interior": 40.0, "edge": 30.0, "corner": 20.0}.get(column_type, 40.0)
        beta = max(c1_m, c2_m) / max(min(c1_m, c2_m), 1e-9)

        bo_m = 2.0 * (c1_m + d_m) + 2.0 * (c2_m + d_m) if column_type == "interior" else (
            (c1_m + d_m / 2.0) + 2.0 * (c2_m + d_m) if column_type == "edge" else
            (c1_m + d_m / 2.0) + (c2_m + d_m / 2.0)
        )
        res.bo_m = bo_m
        res.Vu_kN = Vu_kN

        vc_bare = _vc_bare_envelope_MPa(f_ck_MPa=f_ck_MPa, beta=beta, alpha_s=alpha_s, bo_m=bo_m, d_m=d_m)
        res.vc_bare_MPa = vc_bare
        phiVc_bare_kN = PHI_SHEAR_PUNCHING * vc_bare * (bo_m * 1000.0) * (d_m * 1000.0) / 1000.0
        res.phiVc_bare_kN = phiVc_bare_kN
        res.bare_concrete_pass = phiVc_bare_kN >= Vu_kN

        if res.bare_concrete_pass:
            res.reinforcement_required = False
            res.punching_pass = True
            res.status = "OK"
            return _punching_reinf_result_dict(res)

        res.reinforcement_required = True
        vc_reduced = VC_REDUCED_WITH_REINF_FACTOR * LAMBDA_NORMAL_WEIGHT * math.sqrt(f_ck_MPa)
        res.vc_reduced_MPa = vc_reduced
        vn_required = Vu_kN * 1000.0 / (PHI_SHEAR_PUNCHING * bo_m * 1000.0 * d_m * 1000.0)  # MPa
        vs_required = max(vn_required - vc_reduced, 0.0)
        res.vs_required_MPa = vs_required
        vn_max = VN_MAX_STUD_FACTOR * LAMBDA_NORMAL_WEIGHT * math.sqrt(f_ck_MPa)
        res.vn_max_MPa = vn_max
        res.vn_MPa = vc_reduced + vs_required
        res.within_vn_max = res.vn_MPa <= vn_max

        if not res.within_vn_max:
            res.punching_pass = False
            res.status = "OK"
            if log_messages:
                logger.warning(
                    "[aci_flatplate] punching FAILS even with max stud reinforcement: "
                    "vn=%.3f MPa > vn_max=%.3f MPa -- section genuinely inadequate.",
                    res.vn_MPa, vn_max,
                )
            return _punching_reinf_result_dict(res)

        s_m = STUD_RAIL_SPACING_RATIO * d_m
        res.stud_spacing_m = s_m
        Av_per_line_mm2 = vs_required * (bo_m * 1000.0) * (s_m * 1000.0) / fyt_MPa
        res.Av_per_line_mm2 = Av_per_line_mm2

        stud_shank_area_mm2 = math.pi / 4.0 * stud_shank_dia_mm ** 2
        n_studs_per_line = max(1, math.ceil(Av_per_line_mm2 / stud_shank_area_mm2))
        res.n_studs_per_line = n_studs_per_line

        # Outward extent: keep adding peripheral lines until the perimeter at
        # that offset, checked against the BARE-concrete envelope there
        # (8.7.7.1.9 -- reinforcement stops once bare concrete alone suffices
        # at the outer critical section), clears the same (conservatively
        # held constant) demand Vu.
        n_lines = 0
        x_m = d_m / 2.0
        while n_lines < 12:  # hard cap: a 12-line stud rail is already an unusually large system
            n_lines += 1
            x_m += s_m
            bo_x_m = 2.0 * (c1_m + 2.0 * x_m) + 2.0 * (c2_m + 2.0 * x_m) if column_type == "interior" else bo_m + 4.0 * n_lines * s_m
            vc_x = _vc_bare_envelope_MPa(f_ck_MPa=f_ck_MPa, beta=beta, alpha_s=alpha_s, bo_m=bo_x_m, d_m=d_m)
            phiVc_x_kN = PHI_SHEAR_PUNCHING * vc_x * (bo_x_m * 1000.0) * (d_m * 1000.0) / 1000.0
            if phiVc_x_kN >= Vu_kN:
                break
        res.n_perimeter_lines = n_lines
        res.outer_perimeter_m = x_m

        total_studs = n_studs_per_line * n_lines
        total_shank_volume_m3 = total_studs * stud_shank_area_mm2 * 1e-6 * (d_m * 0.85)  # embedded shank length ~0.85d
        res.total_stud_steel_kg = total_shank_volume_m3 * STUD_STEEL_DENSITY_KG_M3 * STUD_HARDWARE_MASS_ALLOWANCE

        res.punching_pass = True
        res.status = "OK"

    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        res.punching_pass = False
        if log_messages:
            logger.error("[aci_flatplate] punching-with-reinforcement check failed: %s", exc)

    return _punching_reinf_result_dict(res)


def _punching_reinf_result_dict(res: "PunchingShearReinforcedResult") -> Dict[str, Any]:
    return {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "bo_m": res.bo_m,
        "Vu_kN": res.Vu_kN,
        "vc_bare_MPa": res.vc_bare_MPa,
        "phiVc_bare_kN": res.phiVc_bare_kN,
        "bare_concrete_pass": res.bare_concrete_pass,
        "reinforcement_required": res.reinforcement_required,
        "vc_reduced_MPa": res.vc_reduced_MPa,
        "vs_required_MPa": res.vs_required_MPa,
        "vn_MPa": res.vn_MPa,
        "vn_max_MPa": res.vn_max_MPa,
        "within_vn_max": res.within_vn_max,
        "n_perimeter_lines": res.n_perimeter_lines,
        "stud_spacing_m": res.stud_spacing_m,
        "outer_perimeter_m": res.outer_perimeter_m,
        "Av_per_line_mm2": res.Av_per_line_mm2,
        "n_studs_per_line": res.n_studs_per_line,
        "total_stud_steel_kg": res.total_stud_steel_kg,
        "punching_pass": res.punching_pass,
    }


def check_aci_flat_plate_with_punching_reinforcement(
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
    c_nom_mm: float = 25.0,
    phi_bar_mm: float = 16.0,
    column_type: str = "interior",
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Combined flat-plate check: reuses check_aci_flat_plate_ddm's own
    flexure/minimum-thickness/DDM result unchanged, then replaces its
    simplified punching screen with the full bare-concrete envelope, adding
    headed-stud reinforcement (check_punching_shear_with_reinforcement)
    whenever the bare envelope alone is insufficient. This is the single
    entry point the catalog-family generator uses."""
    ddm = check_aci_flat_plate_ddm(
        h_m=h_m, l1_m=l1_m, l2_m=l2_m, c1_m=c1_m, c2_m=c2_m,
        g_k_kPa=g_k_kPa, q_k_kPa=q_k_kPa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
        c_nom_mm=c_nom_mm, phi_bar_mm=phi_bar_mm, log_messages=log_messages,
    )
    if not ddm["success"]:
        return {**ddm, "punching_reinf": None, "all_checks_pass": False}

    punching = check_punching_shear_with_reinforcement(
        Vu_kN=ddm["Vu_kN"], d_m=ddm["d_m"], c1_m=c1_m, c2_m=c2_m,
        f_ck_MPa=f_ck_MPa, fyt_MPa=fyt_MPa, column_type=column_type,
        log_messages=log_messages,
    )
    out = dict(ddm)
    out["punching_reinf"] = punching
    out["punching_pass"] = punching["punching_pass"]
    out["all_checks_pass"] = ddm["success"] and punching["success"] and punching["punching_pass"]
    return out
