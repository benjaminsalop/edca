"""Reusable per-component reference-vs-model reconciliation framework.

Every prior validation pass in this project built its own one-off
decomposition table per case study (e.g. the now-stale
outputs/resync_20260721/validation_ucsb_decomposition.csv, validation_mka_decomposition.csv,
validation_warneford_typology_totals.csv, ...), each with a slightly
different schema and each hand-assembled. This module replaces that pattern
with a single, generic reconciliation function usable for any case study:
it takes a modeled-quantity lookup and a list of reference-boundary
declarations and produces one row per declared component -- never combining
components to paper over a boundary mismatch, and never assuming an
undocumented reference field's boundary.

Design principles (see the calling convention below):
  - A `ComponentSpec` declares, PER COMPONENT, whether the reference
    document's boundary is actually known. `boundary_known=False` produces
    an explicit "unknown_boundary" acceptance_status rather than a
    fabricated comparison -- this is the mechanism that prevents silently
    assuming e.g. that mild reinforcement includes PT tendon steel.
  - Combined quantities (e.g. "slab + beam concrete") are only ever
    ADDITIONAL rows layered on top of the disaggregated ones, never a
    replacement for them -- see `combined_specs` below.
  - Every row reports both the reference boundary description and the
    model boundary description in plain text, so a human reviewer can see
    at a glance whether they were actually comparing the same thing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pandas as pd

# Default acceptance threshold, matching this study's own declared
# frame-mass deviation target. Override per call when a component has a
# different documented tolerance.
DEFAULT_ACCEPTANCE_BAND_PCT = 20.0


@dataclass
class ComponentSpec:
    """One reference-vs-model comparison declaration for a single component.

    component: short stable identifier, e.g. "floor_concrete", "pt_tendon_steel"
    reference_value: the reference document's reported quantity, or None if
        the reference does not report this component at all (still emit the
        row -- with modeled value shown and reference explicitly blank/unknown).
    reference_unit: unit string for reference_value (e.g. "kip", "ft3", "kg")
    reference_boundary: plain-language description of exactly what the
        reference document's figure includes (e.g. "whole-building, 2 floors,
        mild reinforcement only -- workbook does not state whether PT strand
        is included").
    boundary_known: False means the reference document does not clearly state
        the scope/boundary of this figure -- the comparison must be reported
        as unknown_boundary, never silently assumed comparable.
    model_value_fn: callable(modeled_row) -> float | None, computing the
        modeled quantity in the SAME units as reference_value from whatever
        modeled data source is passed to `build_component_reconciliation`.
    model_boundary: plain-language description of what the model actually
        computes for this component.
    acceptance_band_pct: tolerance band for this specific component, if it
        differs from the default.
    """

    component: str
    reference_value: Optional[float]
    reference_unit: str
    reference_boundary: str
    model_value_fn: Callable[[Any], Optional[float]]
    model_boundary: str
    boundary_known: bool = True
    acceptance_band_pct: float = DEFAULT_ACCEPTANCE_BAND_PCT
    boundary_mismatch_reason: str = ""


@dataclass
class CombinedSpec:
    """An additional, explicitly-combined row layered on top of (never
    replacing) the disaggregated ComponentSpec rows it sums."""

    component: str
    source_components: list[str]
    reference_value: Optional[float]
    reference_unit: str
    reference_boundary: str
    boundary_known: bool = True
    acceptance_band_pct: float = DEFAULT_ACCEPTANCE_BAND_PCT


def _acceptance_status(signed_error_pct: Optional[float], band_pct: float, boundary_known: bool) -> str:
    if not boundary_known:
        return "unknown_boundary"
    if signed_error_pct is None:
        return "no_reference_value"
    return "in_band" if abs(signed_error_pct) <= band_pct else "out_of_band"


def build_component_reconciliation(
    *,
    case_id: str,
    modeled_row: Any,
    specs: list[ComponentSpec],
    combined_specs: Optional[list[CombinedSpec]] = None,
) -> pd.DataFrame:
    """Build the per-component reconciliation table for one case study.

    Returns one row per ComponentSpec plus, if provided, one additional row
    per CombinedSpec (clearly a sum of the disaggregated rows above it, never
    a substitute for reporting them). Columns:
        case_id, component, model_boundary, reference_boundary,
        boundaries_match, modeled_quantity, reference_quantity, unit,
        signed_error_pct, acceptance_status, boundary_mismatch_reason
    """
    rows: list[dict[str, Any]] = []
    modeled_by_component: dict[str, Optional[float]] = {}

    for spec in specs:
        modeled_value = spec.model_value_fn(modeled_row)
        modeled_by_component[spec.component] = modeled_value

        signed_error_pct: Optional[float] = None
        if modeled_value is not None and spec.reference_value not in (None, 0) and spec.boundary_known:
            signed_error_pct = (modeled_value - spec.reference_value) / spec.reference_value * 100.0

        rows.append({
            "case_id": case_id,
            "component": spec.component,
            "model_boundary": spec.model_boundary,
            "reference_boundary": spec.reference_boundary,
            "boundaries_match": spec.boundary_known,
            "modeled_quantity": modeled_value,
            "reference_quantity": spec.reference_value,
            "unit": spec.reference_unit,
            "signed_error_pct": signed_error_pct,
            "acceptance_status": _acceptance_status(signed_error_pct, spec.acceptance_band_pct, spec.boundary_known),
            "boundary_mismatch_reason": spec.boundary_mismatch_reason,
        })

    for combo in (combined_specs or []):
        parts = [modeled_by_component.get(c) for c in combo.source_components]
        modeled_value = sum(p for p in parts if p is not None) if any(p is not None for p in parts) else None
        signed_error_pct = None
        if modeled_value is not None and combo.reference_value not in (None, 0) and combo.boundary_known:
            signed_error_pct = (modeled_value - combo.reference_value) / combo.reference_value * 100.0
        rows.append({
            "case_id": case_id,
            "component": combo.component,
            "model_boundary": f"sum of: {', '.join(combo.source_components)}",
            "reference_boundary": combo.reference_boundary,
            "boundaries_match": combo.boundary_known,
            "modeled_quantity": modeled_value,
            "reference_quantity": combo.reference_value,
            "unit": combo.reference_unit,
            "signed_error_pct": signed_error_pct,
            "acceptance_status": _acceptance_status(signed_error_pct, combo.acceptance_band_pct, combo.boundary_known),
            "boundary_mismatch_reason": "",
        })

    return pd.DataFrame(rows)
