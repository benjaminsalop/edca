"""Geometry-only enumeration under the author-approved V5.1 specification.

Basis: INDEPENDENT_ACI_RC_PT_DESIGN_SPACE_SPECIFICATION.md §§1–10,
SHA256 cb14964e4e79b86698034b44651701c9d007fd40e9fd0ba11361ab5373892f12.
These are search candidates, NOT admitted structural designs. No quantities,
load ratings, span windows, or calibration/validation inputs are generated.
Production integration must supply every required structural check first.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

INCH_M = 0.0254
RC_MIN_WIDTH_IN = 10
RC_MIN_DEPTH_IN = 12
RC_WIDTH_STEP_IN = 2
RC_DEPTH_CHANGE_IN = 24
RC_SHALLOW_DEPTH_STEP_IN = 2
RC_DEEP_DEPTH_STEP_IN = 3
RC_MAX_DEPTH_SPAN_DIVISOR = 6
RC_MAX_WIDTH_DEPTH_RATIO = 2
PT_STEP_IN = 0.5
PT_MIN_DEPTH_SPAN_DIVISOR = 48
PT_SEED_DEPTH_SPAN_DIVISOR = 45
PT_MAX_DEPTH_SPAN_DIVISOR = 30

# ── V5.2 repair R-B (pre-registration + Amendment 01 A01.3) ──────────────────
# PRIMARY BASIS -- fail-closed serviceability.  The span/45 figure is PTI /
# ACI 423 *preliminary* guidance that the design-space specification itself
# states is "always subject to explicit deflection/stress verification".  EDCA
# performs no such verification (see independent_rc_pt_catalog.PT_LIMITATION:
# no transfer-stage stress and no long-term prestressed-deflection check), so a
# candidate thinner than the guidance seed is an unverified admission.  It is
# refused, exactly as integral band beams are already refused in the same
# module for a missing transverse-detailing check.
PT_FAIL_CLOSED_BELOW_SEED = True

# SECONDARY, PROTECTIVE floor -- a practical detailing minimum, not a claim
# that a mandatory stacked code geometry produces exactly this number.  A
# post-tensioned slab must still accommodate cover to the tendon and to the
# bonded mild reinforcement required by ACI 318-19 8.6.2.3 (Table 20.5.1.3.1
# gives 3/4 in cover for cast-in-place prestressed slabs not exposed to weather
# or ground) together with an unbonded tendon between them, and be built to a
# realistic thickness tolerance.  3.5 in is the plausibility floor adopted for
# that.  It never selects a candidate on its own at any span in the current
# corpus -- the seed rule governs everywhere -- so it is protective only.
PT_PRACTICAL_MIN_THICKNESS_IN = 3.5

# The former hard span/30 ceiling has no code basis: PT slab thickness can be
# governed by punching shear, fire or vibration, none of which scale with span.
# It is replaced by a wide enumeration bound that keeps the grid finite without
# truncating physically reachable thicknesses.  Coverage only -- ranking still
# selects the lightest admitted candidate, so this cannot change a selection.
PT_ENUMERATION_MAX_SPAN_DIVISOR = 20
PT_ENUMERATION_MIN_RANGE_IN = 4.0

# ---------------------------------------------------------------------------
# V5.2 repair R-B: absolute and fail-closed bounds on the PT thickness ladder.
#
# (B2) Absolute detailing floor, independent of span.  ACI 318-19 Table
#      20.5.1.3.1 (cast-in-place prestressed, not exposed to weather or in
#      contact with ground; slabs): 3/4 in cover to prestressing steel and to
#      reinforcement.  A section must simultaneously accommodate, through its
#      depth: cover + bonded mild bar (ACI 318-19 8.6.2.3 minimum bonded
#      reinforcement, #4) + the unbonded tendon (0.5 in strand in its sheathing,
#      ~0.6 in OD) + bonded mild bar + cover.  ACI 117-10 4.5.2 then allows a
#      -3/8 in thickness tolerance on slabs, which must not eat into that stack.
PT_COVER_IN = 0.75
PT_BONDED_BAR_IN = 0.5          # #4 bonded reinforcement, ACI 318-19 8.6.2.3
PT_TENDON_OD_IN = 0.6           # 0.5 in strand in unbonded sheathing
PT_THICKNESS_TOLERANCE_IN = 0.375   # ACI 117-10 4.5.2, slabs
PT_ABSOLUTE_MIN_IN = (
    2 * PT_COVER_IN + 2 * PT_BONDED_BAR_IN + PT_TENDON_OD_IN + PT_THICKNESS_TOLERANCE_IN
)   # = 3.475 in

# (B3) span/30 is retained as the ordinary enumeration ceiling, but it is a
#      search bound, not a design limit -- no code caps slab thickness, and
#      punching shear, fire rating and vibration can all govern a thickness that
#      does not scale with span.  At short spans span/30 can fall at or below the
#      floor, leaving no choice at all, so a minimum headroom above the floor is
#      guaranteed.  Three inches is six steps of the 0.5 in grid.
PT_ENUMERATION_MAX_SPAN_DIVISOR = 30
PT_ENUMERATION_MIN_HEADROOM_IN = 3.0


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def reinforcement_fit_width_in(n_bars: int = 2) -> float:
    """§3: 1.5in cover, #4 stirrups, #7 bars, 3/4in aggregate.

    The default gives 6.75in, NOT the 10in search-space minimum. This is a
    single-layer geometry bound; actual required reinforcement still needs
    a design and fit check, including layer/stirrup detailing where used.
    """
    if isinstance(n_bars, bool) or not isinstance(n_bars, int) or n_bars < 2:
        raise ValueError("n_bars must be an integer >= 2")
    clear = max(1.0, 0.875, 4.0 / 3.0 * 0.75)
    return 2 * 1.5 + 2 * 0.5 + n_bars * 0.875 + (n_bars - 1) * clear


@dataclass(frozen=True)
class BeamGeometry:
    family: str
    width_in: int
    depth_in: int


def enumerate_rc_geometry(*, span_m: float, tributary_width_m: float) -> tuple[BeamGeometry, ...]:
    """Enumerate the entire declared envelope; do not prune using residuals.

    §1's tributary-width-derived cap is implemented as the actual tributary
    width, with §7's tighter per-candidate b <= 2h bound. No fixed formwork
    cap is invented. Rectangular b<=h versus integral-band b>h is a physical
    bookkeeping split, not a code aspect-ratio limit. The approximate
    0.35–0.67 width/depth guidance is not a hard admission rule.

    Include depths below the deflection-exemption seed; production must
    explicitly check their deflection rather than admit them on strength.
    No band-beam span/depth ratio is introduced.
    """
    span_in = _positive(span_m, "span_m") / INCH_M
    trib_in = _positive(tributary_width_m, "tributary_width_m") / INCH_M
    out = []
    h = RC_MIN_DEPTH_IN
    while h <= span_in / RC_MAX_DEPTH_SPAN_DIVISOR + 1e-10:
        b_max = min(trib_in, RC_MAX_WIDTH_DEPTH_RATIO * h)
        for b in range(RC_MIN_WIDTH_IN, math.floor(b_max + 1e-10) + 1, RC_WIDTH_STEP_IN):
            family = "rectangular" if b <= h else "integral_band_beam"
            out.append(BeamGeometry(family, b, h))
        h += RC_SHALLOW_DEPTH_STEP_IN if h < RC_DEPTH_CHANGE_IN else RC_DEEP_DEPTH_STEP_IN
    return tuple(out)


def pt_minimum_thickness_in(*, span_m: float) -> float:
    """Lowest admissible PT slab thickness (in), on the half-inch grid.

    V5.2 repair R-B.  Two independent bounds, both taken at their maximum:

    (B1) Fail-closed serviceability bound.  ``pt_seed_thickness_in`` is the
         PTI / ACI 423.3R preliminary span-to-depth guidance value (span/45).
         That guidance is explicitly a *starting* thickness, valid only subject
         to an explicit deflection and transfer-stress verification -- see
         INDEPENDENT_ACI_RC_PT_DESIGN_SPACE_SPECIFICATION.md section 9 and
         ACI 318-19 24.5.3.2 / Ch. 24.  EDCA performs neither check
         (``independent_rc_pt_catalog.PT_LIMITATION``).  Admitting a thickness
         below the seed would therefore admit an unverified design, which is the
         same class of unverified admission that this module already refuses for
         integral band beams ("Fail closed; no L/h invention").  Until an
         explicit deflection/transfer check exists, the seed is the floor.

    (B2) Absolute detailing bound ``PT_ABSOLUTE_MIN_IN``, independent of span:
         the cover/bar/tendon stack of ACI 318-19 Table 20.5.1.3.1 and 8.6.2.3
         plus the ACI 117-10 slab thickness tolerance.

    Neither bound was chosen by inspecting a validation residual.
    """
    seed = pt_seed_thickness_in(span_m=span_m)
    absolute = math.ceil(PT_ABSOLUTE_MIN_IN / PT_STEP_IN - 1e-10) * PT_STEP_IN
    return max(seed, absolute)


def enumerate_pt_thickness_in(*, span_m: float) -> tuple[float, ...]:
    """Half-inch PT thickness grid between the R-B floor and the enumeration cap.

    The lower bound is ``pt_minimum_thickness_in`` (see there).  The upper bound
    is an enumeration cap, not a design limit: it is the deeper of span/20 and
    the floor plus ``PT_ENUMERATION_MIN_HEADROOM_IN``, so that short spans -- where
    thickness is governed by punching shear, fire or vibration rather than by
    span -- still have candidates above the floor to choose from.
    """
    span_in = _positive(span_m, "span_m") / INCH_M
    lo_in = pt_minimum_thickness_in(span_m=span_m)
    hi_in = max(
        span_in / PT_ENUMERATION_MAX_SPAN_DIVISOR,
        lo_in + PT_ENUMERATION_MIN_HEADROOM_IN,
    )
    lo = math.ceil(lo_in / PT_STEP_IN - 1e-10)
    hi = math.floor(hi_in / PT_STEP_IN + 1e-10)
    return tuple(i * PT_STEP_IN for i in range(lo, hi + 1))


def pt_seed_thickness_in(*, span_m: float) -> float:
    span_in = _positive(span_m, "span_m") / INCH_M
    return math.ceil(span_in / PT_SEED_DEPTH_SPAN_DIVISOR / PT_STEP_IN - 1e-10) * PT_STEP_IN
