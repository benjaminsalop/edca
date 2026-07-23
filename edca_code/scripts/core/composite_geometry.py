"""Explicit composite-deck concrete volume accounting.

Catalogs sometimes provide the whole concrete volume per unit plan area and
sometimes provide the topping above the deck and the concrete inside the deck
flutes separately.  This module keeps those quantities in volume units; mass
conversion remains the responsibility of the material takeoff so a steel deck
can never accidentally receive concrete density.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompositeDeckConcrete:
    """Concrete volumes in m³ per m² of plan area."""

    above_deck_m3_per_m2: float
    deck_flutes_m3_per_m2: float

    @property
    def total_m3_per_m2(self) -> float:
        return self.above_deck_m3_per_m2 + self.deck_flutes_m3_per_m2


def concrete_breakdown(
    *,
    above_deck_m3_per_m2: float,
    deck_flutes_m3_per_m2: float,
) -> CompositeDeckConcrete:
    """Validate and return a composite concrete volume decomposition."""
    if above_deck_m3_per_m2 < 0 or deck_flutes_m3_per_m2 < 0:
        raise ValueError("composite-deck concrete volumes must be non-negative")
    return CompositeDeckConcrete(above_deck_m3_per_m2, deck_flutes_m3_per_m2)
