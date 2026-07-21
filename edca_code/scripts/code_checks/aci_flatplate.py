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
    dict with success, status, As_min/CS/MS required reinforcement,
    rebar_volume_m3_per_m2 (both directions combined, i.e. ready to compare
    directly against a catalog rebar_volume field), and a punching-shear
    pass/fail screen.
    """
    res = ACIFlatPlateResult(h_m=h_m, l1_m=l1_m, l2_m=l2_m)

    try:
        if h_m <= 0 or l1_m <= 0 or l2_m <= 0:
            raise ValueError(f"Invalid geometry: h_m={h_m}, l1_m={l1_m}, l2_m={l2_m}")

        ln_m = max(l1_m - c1_m, 0.65 * l1_m)
        res.ln_m = ln_m

        res.h_min_m = aci_min_flat_plate_thickness_m(ln_m, fy_MPa=f_yk_MPa, panel_condition="ext_no_edge_beam")
        if h_m + 1e-6 < res.h_min_m and log_messages:
            logger.warning(
                "[aci_flatplate] h=%.3fm < Table 8.3.1.1 minimum %.3fm for ln=%.3fm",
                h_m, res.h_min_m, ln_m,
            )

        d_m = h_m - (c_nom_mm + phi_bar_mm / 2.0) / 1000.0
        if d_m <= 0:
            raise ValueError(f"Effective depth d={d_m*1000:.1f}mm <= 0; check cover/section.")
        res.d_m = d_m

        # ── ULS load (ACI 318-19 5.3.1a governs for floor live load) ───────
        qu = 1.2 * g_k_kPa + 1.6 * q_k_kPa
        res.qu_kPa = qu

        # ── Total factored static moment, §8.10.3.2 ─────────────────────────
        Mo = qu * l2_m * ln_m ** 2 / 8.0
        res.Mo_kNm = Mo

        # ── Longitudinal distribution, Table 8.10.4.2 (no beams, no edge
        #    beam) -- take the governing (larger) demand across end-span and
        #    interior-span conditions so one catalog row is valid anywhere
        #    in the floor plate. ───────────────────────────────────────────
        M_end_ext_neg = 0.26 * Mo
        M_end_pos = 0.52 * Mo
        M_end_int_neg = 0.70 * Mo
        M_int_neg = 0.65 * Mo
        M_int_pos = 0.35 * Mo

        M_neg = max(M_end_ext_neg, M_end_int_neg, M_int_neg)
        M_pos = max(M_end_pos, M_int_pos)
        res.M_neg_kNm = M_neg
        res.M_pos_kNm = M_pos

        # ── Column-strip / middle-strip lateral distribution, Table
        #    8.10.5.2 / 8.10.5.5 (beta_t=0, no edge beam) ────────────────────
        # Column strip and middle strip are each sized for their own worst
        # case across the end-span (exterior, 100% CS / 0% MS) and
        # interior-span (~75% CS / ~25% MS) conditions, since a catalog row
        # is reused at both exterior and interior panel positions: the
        # column strip governs at the exterior condition, the middle strip
        # at the interior condition (exterior gives it nothing).
        l2_over_l1 = l2_m / l1_m if l1_m > 0 else 1.0
        cs_frac_interior = _cs_fraction_negative(l2_over_l1)
        cs_frac_for_cs_sizing = _CS_FRACTION_EXT_NEG           # 1.00 -> max CS demand
        cs_frac_for_ms_sizing = cs_frac_interior               # e.g. 0.75 -> leaves MS its largest share (1-0.75)
        cs_pos_frac = _CS_FRACTION_POSITIVE

        M_cs_neg = M_neg * cs_frac_for_cs_sizing
        M_ms_neg = M_neg * (1.0 - cs_frac_for_ms_sizing)
        M_cs_pos = M_pos * cs_pos_frac
        M_ms_pos = M_pos * (1.0 - cs_pos_frac)

        # Column strip / middle strip each nominally span half of l2 (ACI
        # 318-19 8.4.1.5/8.4.1.6: column strip width = min(l1,l2)/4 each
        # side of the column line = min(l1,l2)/2 total; middle strip takes
        # the remaining l2 - min(l1,l2)/2). Moments above are already totals
        # for the full l2 design strip; divide by each strip's own width to
        # get a per-metre-width design moment, then design a standard
        # 1000mm-wide section (the "_mm2_per_m" convention throughout this
        # function) against that intensity.
        cs_width_m = min(l1_m, l2_m) / 2.0
        ms_width_m = max(l2_m - cs_width_m, 1e-6)

        d_mm = d_m * 1000.0

        As_cs_neg = _flexure_As_mm2_per_m(M_cs_neg / cs_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
        As_ms_neg = _flexure_As_mm2_per_m(M_ms_neg / ms_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
        As_cs_pos = _flexure_As_mm2_per_m(M_cs_pos / cs_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
        As_ms_pos = _flexure_As_mm2_per_m(M_ms_pos / ms_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)

        As_min_per_m = _As_min_slab_mm2_per_m(1000.0, h_m * 1000.0, f_yk_MPa)

        As_cs_neg = max(As_cs_neg, As_min_per_m)
        As_ms_neg = max(As_ms_neg, As_min_per_m)
        As_cs_pos = max(As_cs_pos, As_min_per_m)
        As_ms_pos = max(As_ms_pos, As_min_per_m)

        res.As_cs_neg_mm2_per_m = As_cs_neg
        res.As_ms_neg_mm2_per_m = As_ms_neg
        res.As_cs_pos_mm2_per_m = As_cs_pos
        res.As_ms_pos_mm2_per_m = As_ms_pos
        res.As_min_mm2_per_m = As_min_per_m

        # ── Rebar volume, both directions ───────────────────────────────────
        # Top steel (negative) governs at supports, bottom steel (positive)
        # at midspan -- both are present somewhere in every panel, so this
        # is a straight sum of top+bottom, each direction, averaged over CS
        # and MS by strip width (weighted mean back to a per-l2-metre rate),
        # then doubled for the two orthogonal directions (l1 and l2 each
        # carry their own top+bottom mat under DDM).
        As_neg_avg = (As_cs_neg * cs_width_m + As_ms_neg * ms_width_m) / l2_m
        As_pos_avg = (As_cs_pos * cs_width_m + As_ms_pos * ms_width_m) / l2_m
        As_total_mm2_per_m = As_neg_avg + As_pos_avg   # one direction, top+bottom
        rebar_volume_one_dir_m3_per_m2 = As_total_mm2_per_m * 1e-6  # mm^2/m -> m^2/m = m^3/m^2
        res.rebar_volume_m3_per_m2 = 2.0 * rebar_volume_one_dir_m3_per_m2  # both orthogonal directions

        # ── Punching shear screen, ACI 318M 22.6.5.2(a) (simplest of the
        #    three governing equations; matches the "punching-shear screen"
        #    rigor already described for the existing 9-12in catalog rows,
        #    not the full three-equation envelope). ──────────────────────────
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
    }
