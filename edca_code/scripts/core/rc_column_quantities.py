"""EC2 RC column reinforcement quantities shared by the component and
assembly stages (added 2026-12-04).

The component stage designs each RC column before the floor system is known,
so its axial demand excludes the floor/beam self-weight.  The assembly stage
re-verifies the selected column against the self-weight-inclusive demand
(``recheck_ec2_column``) using exactly the same quantity rules defined here,
so the two stages cannot drift apart.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

from edca_code.scripts.early_design_assumptions.reinforcement import (
    COLUMN_DETAILING_FACTOR,
    COLUMN_LINK_TO_LONGITUDINAL_VOLUME_RATIO,
    COLUMN_PRACTICAL_LONGITUDINAL_RATIO,
    COLUMN_PRACTICAL_MINIMUM_BAR_AREA_MM2,
)


def ec2_column_rebar_per_m(check_result: Dict[str, Any], b_m: float, h_m: float) -> Dict[str, float]:
    """Code, allowance and analytical rebar volumes (m3 per m of column)."""
    code_long = float(check_result.get("rebar_volume_m3_per_m", 0.0) or 0.0)
    code_links = float(check_result.get("link_rebar_volume_m3_per_m", 0.0) or 0.0)
    ac_mm2 = (h_m * 1000.0) * (b_m * 1000.0)
    practical_long = max(
        code_long,
        max(COLUMN_PRACTICAL_LONGITUDINAL_RATIO * ac_mm2, COLUMN_PRACTICAL_MINIMUM_BAR_AREA_MM2) / 1e6,
    )
    practical_links = max(code_links, practical_long * COLUMN_LINK_TO_LONGITUDINAL_VOLUME_RATIO)
    code_total = code_long + code_links
    practical_total = practical_long + practical_links
    engineering = max(practical_total - code_total, 0.0)
    detailing = practical_total * (COLUMN_DETAILING_FACTOR - 1.0)
    return {
        "code_total": code_total,
        "engineering_allowance": engineering,
        "detailing_allowance": detailing,
        "analytical": code_total + engineering + detailing,
    }


def _f(row: Any, key: str) -> Optional[float]:
    try:
        v = row.get(key)
    except Exception:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def is_ec2_rc_column_row(row: Any) -> bool:
    return (
        str(row.get("rc_column_code_family", "") or "").strip().upper() == "EC2"
        and all(_f(row, k) for k in ("rc_column_b_m", "rc_column_h_m",
                                     "rc_column_f_ck_MPa", "rc_column_f_yk_MPa",
                                     "rc_column_clear_height_m"))
    )


def recheck_ec2_column(row: Any, *, N_Ed_kN: float, M_02_kNm: float,
                       bay_area_m2: float) -> Optional[Dict[str, float]]:
    """Re-verify an EC2 RC column row at an assembly-stage axial demand.

    Returns None when the column fails (or is slender) at ``N_Ed_kN``.
    Otherwise returns the additional rebar volume per metre (never negative:
    the component-stage quantity is retained when it is already larger) and
    the corresponding A1-A3 carbon per m2 of floor, scaled exactly as the
    component stage scaled the column (one column per bay, one storey).
    Rows that are not EC2 RC columns are returned unchanged (zero adjustment).
    """
    if not is_ec2_rc_column_row(row):
        return {"extra_rebar_m3_per_m": 0.0, "extra_carbon_per_m2": 0.0, "checked": 0.0}
    from edca_code.scripts.code_checks.rc_column import check_rc_column

    b_m = _f(row, "rc_column_b_m")
    h_m = _f(row, "rc_column_h_m")
    clear_h = _f(row, "rc_column_clear_height_m")
    result = check_rc_column(
        h_m=h_m, b_m=b_m, clear_height_m=clear_h,
        N_Ed_kN=float(N_Ed_kN), M_02_kNm=float(M_02_kNm),
        f_ck_MPa=_f(row, "rc_column_f_ck_MPa"), f_yk_MPa=_f(row, "rc_column_f_yk_MPa"),
        reject_slender=True, log_messages=False,
    )
    if not result.get("success") or result.get("is_slender"):
        return None
    need = ec2_column_rebar_per_m(result, b_m, h_m)["analytical"]
    used = _f(row, "rebar_volume_analytical") or _f(row, "rebar_volume") or 0.0
    extra = max(need - used, 0.0)
    ec = _f(row, "rc_column_rebar_ec_a1a3_per_m3") or 0.0
    extra_c = extra * clear_h / bay_area_m2 * ec if bay_area_m2 > 0 else 0.0
    return {"extra_rebar_m3_per_m": extra, "extra_carbon_per_m2": extra_c, "checked": 1.0}
