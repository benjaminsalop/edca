"""Preliminary flat-plate analysis assumptions kept separate from EC2 resistance.

These coefficients are not presented as provisions of EN 1992.  They provide a
bounded concept-stage gravity-moment envelope until an elastic/equivalent-frame
analysis is implemented.
"""
from __future__ import annotations


ANALYSIS_BASIS = "preliminary_coefficient_envelope_not_an_ec2_analysis_provision"


def preliminary_longitudinal_moment_envelope(total_static_moment_knm: float) -> tuple[float, float]:
    """Return governing negative and positive moments from a declared envelope."""
    mo = max(float(total_static_moment_knm), 0.0)
    negative = max(0.26 * mo, 0.70 * mo, 0.65 * mo)
    positive = max(0.52 * mo, 0.35 * mo)
    return negative, positive


def preliminary_flat_plate_overall_depth_m(clear_span_m: float) -> float:
    """Concept-stage depth assumption, not an EN 1992 minimum-thickness rule."""
    return max(float(clear_span_m) / 31.2, 0.125)

