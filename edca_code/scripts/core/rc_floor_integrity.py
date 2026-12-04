"""Reject missing reinforcement quantities, never infer them from residuals."""
from __future__ import annotations
import math

CIP_RC_TYPES = {"waffle_slab", "joist_slab", "flat_slab", "flat_slab_drop_panel",
                "two_way_slab", "solid_slab", "pt_slab", "pt_flat_plate",
                "pt_banded_slab", "pt_flat_slab_drop_panel", "pt_one_way_slab"}


def rc_floor_reinforcement_status(row, bom):
    floor_type = str(row.get("floor_type", "")).strip().lower()
    requires = str(row.get("requires_rebar", "")).strip().lower() in {"true", "1", "yes"}
    if floor_type not in CIP_RC_TYPES and not requires:
        return "supported_or_not_applicable"
    rebar = [float(q) for key, q in bom.items() if str(key).split(":")[0] in {"rebar", "rebar_m3", "rebar_kg"}]
    if not rebar or not all(math.isfinite(q) and q >= 0 for q in rebar) or sum(rebar) <= 0:
        return ("waffle_reinforcement_design_unavailable" if floor_type == "waffle_slab"
                else "rc_floor_reinforcement_design_unavailable")
    return "supported_or_not_applicable"
