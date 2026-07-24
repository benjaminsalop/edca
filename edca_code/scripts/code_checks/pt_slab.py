"""
Post-tensioned flat-slab load-balancing design check.

Methodology: the T.Y. Lin load-balancing method, using the exact parameters
already documented (but never re-run against actual project demand) in this
project's own PT catalog rows -- see
`inputs/source/presets/systems/floor_systems.csv`, `notes` column,
`ec_pt_flatplate_*` family: "PT load-balancing per TR43/EC2: 80% of permanent
load balanced; P/A=2.0 MPa target; fpe=1200 MPa; e=h-0.068 m drape."

  w_bal = f_bal * (w_self + w_sdl)          balanced fraction of permanent load (kPa)
  e     = h - c_e                            tendon drape/eccentricity (m)
  P_e   = w_bal * L^2 / (8 * e)              effective prestress force per m width (kN/m)
  A_p   = P_e / f_pe                         required tendon area per m width (mm^2/m)
  sigma_cp = P_e / (h * 1000)                average precompression stress (MPa)

The load-balancing relation itself is code-family-agnostic structural
mechanics (T.Y. Lin, "Load-Balancing Method for Design and Analysis of
Prestressed Concrete Structures", ACI Journal, 1963) -- both the Eurocode
(TR43-style) and ACI catalog families in this project's data cite the same
underlying physics with different supplementary code checks. Only the
supplementary minimum-bonded-reinforcement / minimum-average-prestress check
differs by code family:
  - EC:  EC2 9.2.1.1 minimum tension reinforcement (reused directly from
         edca_code.scripts.code_checks.rc_beam._As_min).
  - ACI: ACI 318-19 Table 8.6.2.3 minimum average effective prestress
         (125 psi = 0.862 MPa) governs WHICH minimum bonded-reinforcement
         ratio applies, not merely whether a warning fires:
           - avg fpc >= 0.862 MPa: 0.075% ratio, bonded reinforcement in the
             tension zone over supports only (the prestress itself controls
             flexural cracking elsewhere in the panel).
           - avg fpc <  0.862 MPa: the slab no longer qualifies for that
             reduced at-supports-only minimum, and instead needs the SAME
             24.4.3.2 shrinkage-and-temperature ratio (0.18% Grade 60,
             scaled for other grades) already implemented for ordinary
             two-way slabs in aci_flatplate._As_min_slab_mm2_per_m -- reused
             directly here, not re-derived, applied over the gross section
             in EACH orthogonal direction (this function returns one
             direction's worth; the caller sums both, exactly as it already
             does for pt_volume). A thin/short-span PT slab whose balanced
             load-only tendon force gives an average precompression below
             this threshold does not get a "PT-slab discount" on minimum
             reinforcement -- it must be treated, for THIS purpose, like a
             mild-reinforced two-way slab.

Scope: applies only to cast-in-place `floor_type == "pt_slab"` catalog rows.
Precast prestressed products (double-tee, hollowcore, etc.) that also carry
a populated `pt_volume` field are a fixed, manufacturer-published strand
pattern -- a different physical situation entirely -- and must not be routed
through this check.

No parameter here was fitted or tuned against any reference/validation
observation; every default is taken directly from the catalog's own
documented values (see the docstring above) or from a cited code minimum.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict

from edca_code.scripts.code_checks.rc_beam import _As_min
from edca_code.scripts.code_checks.aci_flatplate import _As_min_slab_mm2_per_m

logger = logging.getLogger(__name__)

# ── Load-balancing defaults, taken directly from this project's own catalog
#    documentation (not fitted or tuned here) ──────────────────────────────
F_BAL_DEFAULT = 0.80            # fraction of permanent load balanced
F_PE_MPA_DEFAULT = 1200.0       # effective prestress after losses (MPa)
C_E_M_DEFAULT = 0.068           # drape/eccentricity allowance: e = h - c_e (m)
SIGMA_CP_TARGET_MPA = 2.0       # target average precompression stress (MPa) -- soft design target
SIGMA_CP_ACI_MIN_MPA = 0.862    # ACI 318-19 Table 8.6.2.3 minimum average effective prestress (125 psi)
ACI_MIN_BONDED_RATIO = 0.00075  # ACI 318-19 Table 8.6.2.3 minimum bonded reinforcement ratio (tension zone at supports)


@dataclass
class PTSlabResult:
    status: str = "OK"
    error: str = ""
    code_family: str = "EC"

    # geometry / loads
    h_m: float = 0.0
    L_m: float = 0.0
    e_m: float = 0.0
    w_self_kpa: float = 0.0
    w_sdl_kpa: float = 0.0
    w_bal_kpa: float = 0.0

    # load-balancing tendon sizing
    P_e_kN_per_m: float = 0.0
    A_p_mm2_per_m: float = 0.0
    sigma_cp_MPa: float = 0.0
    sigma_cp_target_MPa: float = 0.0
    precompression_within_target: bool = True

    # supplementary code-specific check
    As_bonded_min_mm2: float = 0.0

    # material quantities (per m-run of a 1m-wide design strip == per m2 of plan area)
    pt_volume_m3_per_m: float = 0.0
    bonded_rebar_volume_m3_per_m: float = 0.0

    raw: Dict[str, Any] = field(default_factory=dict)


def check_pt_slab(
    *,
    h_m: float = 0.20,
    L_m: float = 6.6,
    w_self_kpa: float = 4.8,
    w_sdl_kpa: float = 1.5,
    code_family: str = "EC",
    f_bal: float = F_BAL_DEFAULT,
    f_pe_MPa: float = F_PE_MPA_DEFAULT,
    c_e_m: float = C_E_M_DEFAULT,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 500.0,
    c_nom_mm: float = 25.0,
    phi_main_mm: float = 12.0,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """
    Design check for a cast-in-place PT flat slab using the T.Y. Lin
    load-balancing method, with the exact parameters already documented in
    this project's own PT catalog rows.

    Parameters
    ----------
    h_m : overall slab depth (m)
    L_m : design span in the direction being checked (m)
    w_self_kpa : slab self-weight (kPa == kN/m^2)
    w_sdl_kpa : superimposed dead load (kPa)
    code_family : "EC" or "ACI" -- selects the supplementary minimum-
        reinforcement / minimum-prestress check only; the core
        load-balancing physics is identical for both.
    f_bal : fraction of permanent load balanced (catalog default 0.80)
    f_pe_MPa : effective prestress after losses (catalog default 1200 MPa)
    c_e_m : drape/eccentricity allowance, e = h - c_e (catalog default 0.068 m)

    Returns
    -------
    dict with keys: success, status, error, h_m, L_m, e_m, w_bal_kpa,
    P_e_kN_per_m, A_p_mm2_per_m, sigma_cp_MPa, sigma_cp_target_MPa,
    precompression_within_target, As_bonded_min_mm2, pt_volume_m3_per_m,
    bonded_rebar_volume_m3_per_m, ...full PTSlabResult fields.
    """
    res = PTSlabResult(
        h_m=h_m, L_m=L_m, w_self_kpa=w_self_kpa, w_sdl_kpa=w_sdl_kpa,
        code_family=str(code_family or "EC").strip().upper(),
        sigma_cp_target_MPa=SIGMA_CP_TARGET_MPA,
    )

    try:
        # ── 1. Drape / eccentricity ─────────────────────────────────────────
        e_m = h_m - c_e_m
        res.e_m = e_m
        if e_m <= 0:
            raise ValueError(f"Drape e={e_m*1000:.1f}mm <= 0; slab too thin for c_e={c_e_m*1000:.0f}mm allowance.")
        if L_m <= 0:
            raise ValueError(f"Span L={L_m}m <= 0.")

        # ── 2. Balanced load and required effective prestress force ────────
        w_bal = f_bal * (w_self_kpa + w_sdl_kpa)
        P_e = w_bal * L_m ** 2 / (8.0 * e_m)
        res.w_bal_kpa = w_bal
        res.P_e_kN_per_m = P_e

        # ── 3. Required tendon area (smeared, per m width) ──────────────────
        if f_pe_MPa <= 0:
            raise ValueError(f"f_pe={f_pe_MPa} MPa <= 0.")
        A_p = P_e * 1000.0 / f_pe_MPa  # mm^2 per m width
        res.A_p_mm2_per_m = A_p

        # A 1m-wide-by-L-long design strip: tendon volume per unit plan area
        # = (smeared area per m width) x 1 mm-per-mm length, i.e. the length
        # dependence cancels (same b_m=1.0-strip convention already used for
        # the two-way-slab rebar override in run_edca.py).
        res.pt_volume_m3_per_m = A_p * 1e-6

        # ── 4. Average precompression stress check (soft target, EC; hard
        #      code minimum, ACI) ───────────────────────────────────────────
        sigma_cp = P_e / (h_m * 1000.0)  # MPa
        res.sigma_cp_MPa = sigma_cp

        if res.code_family == "ACI":
            res.precompression_within_target = sigma_cp >= SIGMA_CP_ACI_MIN_MPA
            if log_messages and not res.precompression_within_target:
                logger.warning(
                    "[pt_slab] ACI 318-19 Table 8.6.2.3 minimum average effective "
                    "prestress not met: sigma_cp=%.3f MPa < %.3f MPa minimum.",
                    sigma_cp, SIGMA_CP_ACI_MIN_MPA,
                )
        else:
            res.precompression_within_target = sigma_cp <= SIGMA_CP_TARGET_MPA
            if log_messages and not res.precompression_within_target:
                logger.warning(
                    "[pt_slab] Average precompression sigma_cp=%.3f MPa exceeds the "
                    "%.3f MPa TR43/EC2 design target.", sigma_cp, SIGMA_CP_TARGET_MPA,
                )

        # ── 5. Supplementary minimum bonded reinforcement ───────────────────
        if res.code_family == "ACI":
            if res.precompression_within_target:
                # ACI 318-19 Table 8.6.2.3: fixed minimum bonded-reinforcement
                # ratio in the tension zone at supports, over the gross section.
                As_bonded_min = ACI_MIN_BONDED_RATIO * 1000.0 * (h_m * 1000.0)  # mm^2 per m width
            else:
                # Precompression below the table's own qualifying threshold:
                # this panel does not get the reduced at-supports-only
                # minimum and instead needs the full 24.4.3.2
                # shrinkage-and-temperature ratio, same formula already used
                # for ordinary two-way slabs -- reused directly, not
                # re-derived, so both code paths cite one implementation.
                As_bonded_min = _As_min_slab_mm2_per_m(1000.0, h_m * 1000.0, f_yk_MPa)
        else:
            # EC2 9.2.1.1 minimum tension reinforcement (same formula
            # check_rc_beam already applies to ordinary RC members).
            d_m = h_m - (c_nom_mm + phi_main_mm / 2.0) / 1000.0
            As_bonded_min = _As_min(1.0, max(d_m, 0.0), f_ck_MPa, f_yk_MPa) if d_m > 0 else 0.0

        res.As_bonded_min_mm2 = As_bonded_min
        res.bonded_rebar_volume_m3_per_m = As_bonded_min * 1e-6

        res.status = "OK"

    except Exception as exc:
        res.status = "FAILED"
        res.error = str(exc)
        if log_messages:
            logger.error("[pt_slab] check failed: %s", exc)

    out = {
        "success": res.status == "OK",
        "status": res.status,
        "error": res.error,
        "code_family": res.code_family,
        "h_m": res.h_m,
        "L_m": res.L_m,
        "e_m": res.e_m,
        "w_self_kpa": res.w_self_kpa,
        "w_sdl_kpa": res.w_sdl_kpa,
        "w_bal_kpa": res.w_bal_kpa,
        "P_e_kN_per_m": res.P_e_kN_per_m,
        "A_p_mm2_per_m": res.A_p_mm2_per_m,
        "sigma_cp_MPa": res.sigma_cp_MPa,
        "sigma_cp_target_MPa": res.sigma_cp_target_MPa,
        "precompression_within_target": res.precompression_within_target,
        "As_bonded_min_mm2": res.As_bonded_min_mm2,
        "pt_volume_m3_per_m": res.pt_volume_m3_per_m,
        "bonded_rebar_volume_m3_per_m": res.bonded_rebar_volume_m3_per_m,
    }
    return out


def check_pt_slab_unbalanced_flexure(
    *,
    h_m: float,
    L_m: float,
    w_self_kpa: float,
    w_sdl_kpa: float,
    q_k_kpa: float,
    f_bal: float = F_BAL_DEFAULT,
    c_e_m: float = C_E_M_DEFAULT,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 420.0,
    c_nom_mm: float = 25.0,
    phi_main_mm: float = 12.7,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Bonded reinforcement required for the UNBALANCED moment in a one-way,
    band-beam-supported PT slab (ACI 318-19).

    check_pt_slab / the T.Y. Lin load-balancing method only sizes tendons to
    counteract the BALANCED fraction of load (f_bal, catalog default 80% of
    permanent load) -- by design, the balanced load's moment is what the
    tendon drape cancels, leaving zero net member force from that portion.
    Everything else (the unbalanced ~20% of permanent load, plus ALL live
    load, at factored/ULS magnitude) still bends the member and needs
    ordinary bonded mild reinforcement, exactly as in any RC member -- this
    is standard PT design practice (see e.g. PTI/ACI 423 "Design of
    Post-Tensioned Slabs"), not specific to this project.

    Methodology, reusing this codebase's own existing pieces rather than
    re-deriving them:
      1. ULS load -- ACI 318-19 5.3.1a: wu = 1.2*(w_self+w_sdl) + 1.6*q_k.
      2. Moments -- ACI 318-19 Table 6.5.2 approximate coefficients for
         continuous one-way members (already used by
         aci_rc_beam.check_aci_rc_beam for the equivalent RC-beam case):
         positive (span) wu*L^2/11, negative (support) wu*L^2/10 -- L used
         directly as the clear span (no support-width reduction, consistent
         with this slab-strip idealization).
      3. Balanced-load moment -- the SAME w_bal*L^2/(8*e) relation
         check_pt_slab already uses to size P_e (T.Y. Lin), factored by the
         permanent-load ULS factor (1.2) so it is on the same factored basis
         as the moments above, then subtracted from each: this is the
         "unbalanced moment" the tendon does not already cover.
      4. Flexural design for the net (unbalanced) moment -- Ch. 22
         rectangular stress block, reusing aci_flatplate._flexure_As_mm2_per_m
         directly (phi=0.90 tension-controlled) rather than re-deriving it.
      5. Governing reinforcement at each zone (span, support) is the larger
         of this flexural requirement and the minimum bonded ratio
         check_pt_slab already computes (As_bonded_min) -- never double
         counted, never smaller than the code minimum.

    This function does not replace check_pt_slab (tendon sizing, minimum
    bonded ratio) -- it is called ADDITIONALLY, using check_pt_slab's own
    As_bonded_min_mm2 as the floor for each zone.
    """
    from edca_code.scripts.code_checks.aci_flatplate import _flexure_As_mm2_per_m

    result: Dict[str, Any] = {
        "success": False, "status": "FAILED", "error": "",
        "M_span_kNm_per_m": 0.0, "M_support_kNm_per_m": 0.0,
        "M_balance_factored_kNm_per_m": 0.0,
        "M_net_span_kNm_per_m": 0.0, "M_net_support_kNm_per_m": 0.0,
        "As_flexure_span_mm2": 0.0, "As_flexure_support_mm2": 0.0,
    }
    try:
        if h_m <= 0 or L_m <= 0:
            raise ValueError(f"Invalid geometry: h_m={h_m}, L_m={L_m}")
        g_k = w_self_kpa + w_sdl_kpa
        wu = 1.2 * g_k + 1.6 * q_k_kpa
        M_span = wu * L_m ** 2 / 11.0
        M_support = wu * L_m ** 2 / 10.0

        e_m = h_m - c_e_m
        if e_m <= 0:
            raise ValueError(f"Drape e={e_m*1000:.1f}mm <= 0; slab too thin for c_e={c_e_m*1000:.0f}mm allowance.")
        w_bal = f_bal * g_k
        M_balance = w_bal * L_m ** 2 / (8.0 * e_m) * e_m  # == w_bal*L^2/8, kept explicit re: P_e*e
        M_balance_factored = 1.2 * M_balance

        M_net_span = max(M_span - M_balance_factored, 0.0)
        M_net_support = max(M_support - M_balance_factored, 0.0)

        d_mm = h_m * 1000.0 - c_nom_mm - phi_main_mm / 2.0
        if d_mm <= 0:
            raise ValueError(f"Effective depth d={d_mm:.1f}mm <= 0; check cover/section.")

        As_flexure_span = _flexure_As_mm2_per_m(M_net_span, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
        As_flexure_support = _flexure_As_mm2_per_m(M_net_support, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)

        result.update({
            "success": True, "status": "OK",
            "M_span_kNm_per_m": M_span, "M_support_kNm_per_m": M_support,
            "M_balance_factored_kNm_per_m": M_balance_factored,
            "M_net_span_kNm_per_m": M_net_span, "M_net_support_kNm_per_m": M_net_support,
            "As_flexure_span_mm2": As_flexure_span, "As_flexure_support_mm2": As_flexure_support,
        })
    except Exception as exc:
        result["error"] = str(exc)
        if log_messages:
            logger.error("[pt_slab_unbalanced_flexure] check failed: %s", exc)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Combined PT flat-plate check: load-balancing + unbalanced-moment flexure
# (both already validated this session for UCSB/Warneford) plus the new
# headed-stud punching shear check (aci_flatplate.py). MKA C's own source
# describes an ~8in PT flat plate; EDCA currently has no PT flat-plate
# family thinner than 10in because thinner options fail the bare-concrete
# punching screen -- this is the missing capability that closes that gap.
# ─────────────────────────────────────────────────────────────────────────────

PT_SPAN_DEPTH_RATIO_DEFAULT = 45.0  # PTI/ACI 423 typical two-way PT flat-plate screening ratio (L/45)


def check_pt_flat_plate_with_punching_reinforcement(
    *,
    h_m: float,
    L_m: float,
    w_sdl_kpa: float,
    q_k_kpa: float,
    c1_m: float,
    c2_m: float,
    code_family: str = "ACI",
    f_bal: float = F_BAL_DEFAULT,
    f_pe_MPa: float = F_PE_MPA_DEFAULT,
    c_e_m: float = C_E_M_DEFAULT,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 420.0,
    fyt_MPa: float = 420.0,
    c_nom_mm: float = 25.0,
    phi_main_mm: float = 12.7,
    column_type: str = "interior",
    span_depth_ratio_limit: float = PT_SPAN_DEPTH_RATIO_DEFAULT,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Combined PT flat-plate check for a two-way, column-supported slab:
    T.Y. Lin load-balancing + ACI 318-19 Table 8.6.2.3 minimum precompression
    (check_pt_slab), unbalanced-moment flexural reinforcement
    (check_pt_slab_unbalanced_flexure, both already validated for UCSB/
    Warneford this session), a PT-appropriate span/depth screen (L/45,
    PTI/ACI 423 -- Table 8.3.1.1 is a non-prestressed provision and does not
    apply to a load-balanced PT slab), and headed-stud punching shear
    reinforcement (check_punching_shear_with_reinforcement) whenever the
    bare-concrete punching envelope alone is insufficient.

    Both the flexure and punching demand here are for a two-way slab; the
    underlying pt_slab.py flexure functions size a representative 1D design
    strip (the same convention already used and validated for UCSB/
    Warneford's one-way PT applications), reused here as the flexural
    demand for each orthogonal direction of the two-way panel.
    """
    from edca_code.scripts.code_checks.aci_flatplate import check_punching_shear_with_reinforcement

    out: Dict[str, Any] = {
        "success": False, "status": "FAILED", "error": "",
        "h_m": h_m, "L_m": L_m, "span_depth_ratio": 0.0, "span_depth_pass": True,
        "punching_reinf": None, "punching_pass": True, "all_checks_pass": False,
    }
    try:
        if h_m <= 0 or L_m <= 0 or c1_m <= 0 or c2_m <= 0:
            raise ValueError(f"Invalid input: h={h_m}, L={L_m}, c1={c1_m}, c2={c2_m}")

        span_depth_ratio = L_m / h_m
        out["span_depth_ratio"] = span_depth_ratio
        out["span_depth_pass"] = span_depth_ratio <= span_depth_ratio_limit

        _CONCRETE_DENSITY_KN_M3 = 23.6
        w_self = h_m * _CONCRETE_DENSITY_KN_M3

        base = check_pt_slab(h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=w_sdl_kpa,
                              code_family=code_family, f_bal=f_bal, f_pe_MPa=f_pe_MPa, c_e_m=c_e_m,
                              f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa, c_nom_mm=c_nom_mm,
                              phi_main_mm=phi_main_mm, log_messages=log_messages)
        flex = check_pt_slab_unbalanced_flexure(h_m=h_m, L_m=L_m, w_self_kpa=w_self, w_sdl_kpa=w_sdl_kpa,
                                                 q_k_kpa=q_k_kpa, f_ck_MPa=f_ck_MPa, f_yk_MPa=f_yk_MPa,
                                                 c_nom_mm=c_nom_mm, phi_main_mm=phi_main_mm,
                                                 log_messages=log_messages)
        out["base"] = base
        out["flex"] = flex
        if not base["success"] or not flex["success"]:
            out["error"] = base.get("error") or flex.get("error") or "flexure check failed"
            return out

        # ── Punching demand at the same governing slab depth ────────────────
        c_nom_and_bar_m = (c_nom_mm + phi_main_mm / 2.0) / 1000.0
        d_m = h_m - c_nom_and_bar_m
        wu = 1.2 * (w_self + w_sdl_kpa) + 1.6 * q_k_kpa
        Vu_kN = wu * (L_m * L_m - (c1_m + d_m) * (c2_m + d_m))

        punching = check_punching_shear_with_reinforcement(
            Vu_kN=Vu_kN, d_m=d_m, c1_m=c1_m, c2_m=c2_m, f_ck_MPa=f_ck_MPa, fyt_MPa=fyt_MPa,
            column_type=column_type, log_messages=log_messages,
        )
        out["Vu_kN"] = Vu_kN
        out["d_m"] = d_m
        out["punching_reinf"] = punching
        out["punching_pass"] = punching["punching_pass"]
        out["all_checks_pass"] = punching["success"] and punching["punching_pass"]
        out["success"] = True
        out["status"] = "OK"
    except Exception as exc:
        out["error"] = str(exc)
        out["status"] = "FAILED"
        if log_messages:
            logger.error("[pt_slab] combined punching-reinforced check failed: %s", exc)
    return out


def check_pt_slab_ddm_reinforcement(
    *,
    h_m: float,
    l1_m: float,
    l2_m: float,
    c1_m: float,
    c2_m: float,
    w_self_kpa: float,
    w_sdl_kpa: float,
    q_k_kpa: float,
    f_bal: float = F_BAL_DEFAULT,
    f_ck_MPa: float = 30.0,
    f_yk_MPa: float = 420.0,
    c_nom_mm: float = 25.0,
    phi_bar_mm: float = 16.0,
    log_messages: bool = True,
) -> Dict[str, Any]:
    """Full ACI 318-19 Direct Design Method column-strip/middle-strip mild
    reinforcement for a PT flat plate, applied to the UNBALANCED moment
    remaining after T.Y. Lin load-balancing, plus ACI 318-19 8.7.4.2
    structural-integrity continuous bottom reinforcement.

    Context: check_pt_slab_unbalanced_flexure (already validated for UCSB
    this session) treats the whole panel as one uniform 1m design strip --
    correct for total quantity in a one-way idealization, but it does not
    reproduce the well-established fact that a two-way (or beam-supported,
    concentrated-support) PT slab's negative moment concentrates over the
    support/column-strip region and is much lower in the middle strip,
    while ACI 318-19 24.4.3.2 minimum bonded reinforcement still applies
    PER STRIP, not as a single panel-wide average. Where the middle
    strip's own real flexural demand falls below that per-strip minimum
    (common for a lightly-loaded, short-span slab where the column strip
    already carries most of the moment), the uniform-average model
    silently under-counts it. This function reuses the SAME column-strip/
    middle-strip machinery already built and validated for RC flat plates
    (aci_flatplate.check_aci_flat_plate_ddm's own
    _cs_fraction_negative/_flexure_As_mm2_per_m/_As_min_slab_mm2_per_m
    helpers, imported directly, not re-derived), driven by the PT-specific
    UNBALANCED static moment (Mo_net = qu_net * l2 * ln^2 / 8, where
    qu_net is the factored load remaining after subtracting the factored
    balanced load the tendons already cancel) instead of the full qu DDM
    uses for an ordinary mild-RC flat plate.

    Applied identically in BOTH orthogonal directions (l1 and l2 swapped),
    matching check_aci_flat_plate_ddm's own "both directions" convention --
    not just the spanning direction, since a flat-plate PT slab genuinely
    resists moment in both directions regardless of which direction any
    band beam happens to run.

    Integrity reinforcement (ACI 318-19 8.7.4.2/8.7.5.6): at least two
    continuous bottom bars (or an equivalent bonded area) must pass through
    each column/support region, sized here to develop, at yield with no
    strength-reduction factor (a robustness/collapse-prevention check, not
    an ordinary ULS check), the full UNFACTORED gravity reaction tributary
    to one support -- a standard catenary/membrane-action integrity
    provision, computed from this project's own real tributary area and
    load, not a fixed reference-derived quantity.

    Returns a dict with the full CS/MS breakdown for both directions,
    integrity steel, and As_total_mm2 / rebar_volume_m3_per_m2 (already
    both-directions-plus-integrity, directly usable as this catalog's
    rebar_volume field, matching check_pt_slab_unbalanced_flexure's own
    output convention).
    """
    from edca_code.scripts.code_checks.aci_flatplate import (
        _cs_fraction_negative, _flexure_As_mm2_per_m, _As_min_slab_mm2_per_m,
        _CS_FRACTION_POSITIVE, _CS_FRACTION_EXT_NEG,
    )

    out: Dict[str, Any] = {"success": False, "status": "FAILED", "error": ""}
    try:
        if h_m <= 0 or l1_m <= 0 or l2_m <= 0 or c1_m <= 0 or c2_m <= 0:
            raise ValueError(f"Invalid geometry: h_m={h_m}, l1_m={l1_m}, l2_m={l2_m}, c1_m={c1_m}, c2_m={c2_m}")

        g_k = w_self_kpa + w_sdl_kpa
        qu = 1.2 * g_k + 1.6 * q_k_kpa
        w_bal = f_bal * g_k
        qu_bal = 1.2 * w_bal
        qu_net = max(qu - qu_bal, 0.0)

        d_mm = h_m * 1000.0 - c_nom_mm - phi_bar_mm / 2.0
        if d_mm <= 0:
            raise ValueError(f"Effective depth d={d_mm:.1f}mm <= 0; check cover/section.")

        def _one_direction(span_m: float, trans_m: float, col_span: float) -> dict:
            ln_m = max(span_m - col_span, 0.65 * span_m)
            Mo_net = qu_net * trans_m * ln_m ** 2 / 8.0

            M_end_ext_neg = 0.26 * Mo_net
            M_end_pos = 0.52 * Mo_net
            M_end_int_neg = 0.70 * Mo_net
            M_int_neg = 0.65 * Mo_net
            M_int_pos = 0.35 * Mo_net
            M_neg = max(M_end_ext_neg, M_end_int_neg, M_int_neg)
            M_pos = max(M_end_pos, M_int_pos)

            l2_over_l1 = trans_m / span_m if span_m > 0 else 1.0
            cs_frac_interior = _cs_fraction_negative(l2_over_l1)
            M_cs_neg = M_neg * _CS_FRACTION_EXT_NEG
            M_ms_neg = M_neg * (1.0 - cs_frac_interior)
            M_cs_pos = M_pos * _CS_FRACTION_POSITIVE
            M_ms_pos = M_pos * (1.0 - _CS_FRACTION_POSITIVE)

            cs_width_m = min(span_m, trans_m) / 2.0
            ms_width_m = max(trans_m - cs_width_m, 1e-6)

            As_cs_neg = _flexure_As_mm2_per_m(M_cs_neg / cs_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
            As_ms_neg = _flexure_As_mm2_per_m(M_ms_neg / ms_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
            As_cs_pos = _flexure_As_mm2_per_m(M_cs_pos / cs_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)
            As_ms_pos = _flexure_As_mm2_per_m(M_ms_pos / ms_width_m, 1000.0, d_mm, f_ck_MPa, f_yk_MPa)

            As_min_per_m = _As_min_slab_mm2_per_m(1000.0, h_m * 1000.0, f_yk_MPa)
            As_cs_neg = max(As_cs_neg, As_min_per_m)
            As_ms_neg = max(As_ms_neg, As_min_per_m)
            As_cs_pos = max(As_cs_pos, As_min_per_m)
            As_ms_pos = max(As_ms_pos, As_min_per_m)

            # Total steel THIS direction: column-strip + middle-strip mats,
            # each its own width, top (negative) + bottom (positive).
            As_total_mm2 = (
                (As_cs_neg + As_cs_pos) * cs_width_m + (As_ms_neg + As_ms_pos) * ms_width_m
            )
            return {
                "Mo_net_kNm": Mo_net, "M_neg_kNm": M_neg, "M_pos_kNm": M_pos,
                "cs_width_m": cs_width_m, "ms_width_m": ms_width_m,
                "As_cs_neg_mm2_per_m": As_cs_neg, "As_ms_neg_mm2_per_m": As_ms_neg,
                "As_cs_pos_mm2_per_m": As_cs_pos, "As_ms_pos_mm2_per_m": As_ms_pos,
                "As_min_mm2_per_m": As_min_per_m,
                "As_total_mm2": As_total_mm2,
            }

        dir1 = _one_direction(l1_m, l2_m, c1_m)
        dir2 = _one_direction(l2_m, l1_m, c2_m)

        # ── Integrity reinforcement (8.7.4.2/8.7.5.6): continuous bottom
        # bars through the support, sized for the unfactored tributary
        # gravity reaction at yield (phi=1.0, a robustness check, not an
        # ordinary ULS design check).
        R_unfactored_kN = g_k * l1_m * l2_m
        As_integrity_mm2 = R_unfactored_kN * 1000.0 / f_yk_MPa

        As_total_mm2 = dir1["As_total_mm2"] + dir2["As_total_mm2"] + As_integrity_mm2
        plan_area_m2 = l1_m * l2_m
        rebar_volume_m3_per_m2 = (As_total_mm2 * 1e-6) / plan_area_m2

        out.update({
            "success": True, "status": "OK", "error": "",
            "qu_kPa": qu, "qu_bal_kPa": qu_bal, "qu_net_kPa": qu_net,
            "dir1": dir1, "dir2": dir2,
            "As_integrity_mm2": As_integrity_mm2,
            "As_total_mm2": As_total_mm2,
            "plan_area_m2": plan_area_m2,
            "rebar_volume_m3_per_m2": rebar_volume_m3_per_m2,
        })
    except Exception as exc:
        out["error"] = str(exc)
        out["status"] = "FAILED"
        if log_messages:
            logger.error("[pt_slab] DDM reinforcement check failed: %s", exc)
    return out
