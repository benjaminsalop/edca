"""Shear-reinforcement (stirrup/link) bar geometry and steel volume.

V5.2 repairs R-C and R-D (pre-registration + Amendment 01, 2026-09-01).

R-C -- two-leg counting.  Both RC beam checkers previously computed link steel as

    A_sw/s [mm2/mm] * 1000 [mm/m] * perimeter [mm] / 1e9

``A_sw`` (EN 1992-1-1 6.2.3) and ``A_v`` (ACI 318-19 22.5.8) are both defined as
the *total* cross-sectional area of shear reinforcement crossing the assumed
crack at one spacing, i.e. ``n_legs * A_bar``.  The steel volume contributed by
one stirrup is ``A_bar * L_bar``, not ``A_sw * L_bar``::

    stirrups per metre           = 1000 / s
    steel volume per stirrup     = A_bar * L_bar = (A_sw / n_legs) * L_bar
    steel volume per metre [mm3] = (1000 / n_legs) * (A_sw / s) * L_bar

For the standard two-leg closed stirrup the multiplier is 500, not 1000, so the
previous formulation billed link steel at exactly 2.00x.

R-D -- bar length from the real section.  ``rc_beam.py`` hard-coded the stirrup
leg height as 400 mm irrespective of beam depth; ``aci_rc_beam.py`` subtracted
the cover once per dimension instead of twice and ignored the link diameter.
Both are replaced by the closed-stirrup centreline perimeter of the actual
section plus the code family's own standard link anchorage extension.

Per Amendment 01 no universal seismic (135 deg, 10 d_b) hook allowance is
applied.  The extension is the generally applicable one for each code family:

===========  ==================================  ==============  ==========================
code family  standard link anchorage             extension/hook  source
===========  ==================================  ==============  ==========================
ACI          90 deg stirrup hook, #3-#5 bars     6 d_b           ACI 318-19 Table 25.3.2
EC           135 deg bend                        5 phi, >= 50mm  EN 1992-1-1 8.5, Fig 8.5(a)
===========  ==================================  ==============  ==========================

The four corner bend arcs are deliberately not added: the sharp-corner
centreline perimeter already over-runs the true arc length at every corner, so
adding only the anchorage extension is the neutral treatment.

No quantity in this module is fitted to any validation reference.
"""
from __future__ import annotations

HOOKS_PER_CLOSED_STIRRUP = 2
DEFAULT_LEGS = 2

# Anchorage extension beyond the bend, expressed in link-bar diameters.
_HOOK_EXTENSION_DIAMETERS = {"ACI": 6.0, "EC": 5.0}
# EN 1992-1-1 8.5 also imposes an absolute minimum extension.
_HOOK_EXTENSION_MIN_MM = {"ACI": 0.0, "EC": 50.0}


def normalize_link_code_family(value: object) -> str:
    """Map any code-family label onto the two link-detailing conventions."""
    token = str(value or "").strip().upper()
    if token.startswith(("ACI", "ASCE", "US", "IBC", "IMPERIAL")):
        return "ACI"
    return "EC"


def hook_extension_mm(link_diameter_mm: float, code_family: object = "EC") -> float:
    """Total anchorage extension for both hooks of one closed stirrup."""
    fam = normalize_link_code_family(code_family)
    per_hook = max(
        _HOOK_EXTENSION_DIAMETERS[fam] * float(link_diameter_mm),
        _HOOK_EXTENSION_MIN_MM[fam],
    )
    return HOOKS_PER_CLOSED_STIRRUP * per_hook


def stirrup_bar_length_mm(
    *,
    b_mm: float,
    h_mm: float,
    cover_mm: float,
    link_diameter_mm: float,
    code_family: object = "EC",
) -> float:
    """Centreline length of one closed rectangular stirrup, including anchorage.

    ``cover_mm`` is the clear cover to the link itself (ACI 318-19 Table
    20.5.1.3.1 / EN 1992-1-1 4.4.1), so the link centreline sits
    ``cover + phi_link/2`` inside each face and the stirrup centreline
    dimensions are ``b - 2c - phi_L`` by ``h - 2c - phi_L``.

    A section whose cover consumes the whole width or depth returns 0.0 rather
    than a negative length.
    """
    b_core = float(b_mm) - 2.0 * float(cover_mm) - float(link_diameter_mm)
    h_core = float(h_mm) - 2.0 * float(cover_mm) - float(link_diameter_mm)
    if b_core <= 0.0 or h_core <= 0.0:
        return 0.0
    return 2.0 * (b_core + h_core) + hook_extension_mm(link_diameter_mm, code_family)


def link_volume_m3_per_m(
    *,
    asw_over_s_mm2_per_mm: float,
    b_mm: float,
    h_mm: float,
    cover_mm: float,
    link_diameter_mm: float,
    code_family: object = "EC",
    legs: int = DEFAULT_LEGS,
) -> float:
    """Steel volume of shear reinforcement, m3 per linear metre of member.

    ``asw_over_s_mm2_per_mm`` is A_sw/s (EN 1992-1-1) or A_v/s (ACI 318-19):
    the total area of *all* legs at one spacing, divided by that spacing.
    """
    if int(legs) < 1:
        raise ValueError("legs must be >= 1")
    asw_s = float(asw_over_s_mm2_per_mm)
    if asw_s <= 0.0:
        return 0.0
    bar_length_mm = stirrup_bar_length_mm(
        b_mm=b_mm,
        h_mm=h_mm,
        cover_mm=cover_mm,
        link_diameter_mm=link_diameter_mm,
        code_family=code_family,
    )
    if bar_length_mm <= 0.0:
        return 0.0
    # (1000 mm/m / legs) * (A_sw/s) [mm2/mm] * L_bar [mm] -> mm3/m -> m3/m
    return (1000.0 / float(legs)) * asw_s * bar_length_mm / 1e9
