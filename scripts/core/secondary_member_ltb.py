"""Transparent EC3 elastic LTB screening for diagnostic UB member studies.

The calculation uses SCI major/minor inertias, torsion and warping constants.
It deliberately exposes restraint rather than inferring it from attached deck.
"""
from __future__ import annotations
import math
from typing import Mapping
from scripts.core.secondary_member_classification import classify_ub

E = 210e9
G = 81e9
FY = 355e6

def ltb_check(section: Mapping[str, float | str], *, unbraced_length_m: float | None,
              moment_factor: float = 1.13, curve: str = "b",
              load_height_assumption: str = "through_shear_centre") -> dict[str, float | str]:
    """EC3 6.3.2.2 resistance using a conservative simply-supported Mcr form.

    ``load_height_assumption`` is reported because destabilising load-height
    terms require connection geometry not held by the experimental catalogue;
    this baseline neither credits nor invents that term.
    """
    classification = classify_ub(section)
    section_class = classification["section_class"]
    if section_class == "4":
        raise ValueError("Class 4 UB requires effective-section resistance; excluded from diagnostic selector")
    resistance_basis = classification["resistance_basis"]
    modulus = float(section["wpl_y_m3"] if resistance_basis == "plastic" else section["wel_y_m3"])
    m_pl = modulus * FY / 1000
    if unbraced_length_m is None:
        return {"ltb_status": "continuous_restraint_upper_bound", "unbraced_length_m": 0.0,
                "mcr_knm": float("inf"), "lambda_lt": 0.0, "alpha_lt": 0.0,
                "chi_lt": 1.0, "ltb_resistance_knm": m_pl, "section_class": section_class,
                "resistance_basis": resistance_basis,
                "buckling_curve": "not_applicable", "load_height_assumption": load_height_assumption,
                "major_axis_resistance_knm": m_pl}
    l = float(unbraced_length_m); iz = float(section["iz_m4"]); it = float(section["it_m4"]); iw = float(section["iw_m6"])
    mcr = moment_factor * math.pi**2 * E * iz / l**2 * math.sqrt(iw / iz + l**2 * G * it / (math.pi**2 * E * iz)) / 1000
    lam = math.sqrt(m_pl / mcr)
    alpha = {"a": .21, "b": .34, "c": .49, "d": .76}[curve]
    phi = .5 * (1 + alpha * (lam - .2) + lam**2)
    chi = min(1., 1 / (phi + math.sqrt(phi**2-lam**2)))
    return {"ltb_status": "ec3_elastic_mcr_shear_centre_baseline", "unbraced_length_m": l, "mcr_knm": mcr,
            "lambda_lt": lam, "alpha_lt": alpha, "chi_lt": chi, "ltb_resistance_knm": chi*m_pl,
            "section_class": section_class, "resistance_basis": resistance_basis, "buckling_curve": curve,
            "load_height_assumption": load_height_assumption, "major_axis_resistance_knm": m_pl,
            "minor_axis_inertia_m4": iz, "torsional_constant_m4": it, "warping_constant_m6": iw}
