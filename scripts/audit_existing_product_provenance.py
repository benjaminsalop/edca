#!/usr/bin/env python3
"""Audit retained source evidence for V3 floor-product catalogue rows.

This reads the legacy source catalogue only.  It deliberately does not infer
manufacturer evidence from row order, validation data, or quantity magnitude.
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    d = pd.read_csv(ROOT / "inputs/source/presets/systems/floor_systems.csv", low_memory=False)
    for floor_type in ("composite_deck", "hollowcore", "waffle_slab"):
        rows = d[d.floor_type.fillna("").astype(str).str.lower().eq(floor_type)].copy()
        source = rows.source.fillna("").astype(str).str.strip()
        rows["retained_provenance_status"] = "named_source_retained"
        rows.loc[source.eq(""), "retained_provenance_status"] = "source_flattened_or_not_retained"
        rows.loc[source.str.lower().eq("heuristic"), "retained_provenance_status"] = "explicitly_labelled_heuristic"
        # This is deliberately evidence-status, not an assertion that every
        # blank source was generated heuristically.
        result = (rows.groupby(["manufacturer", "floor_system_id", "retained_provenance_status"], dropna=False)
                    .agg(rows=("floor_system_id", "size"), source=("source", "first"), notes=("notes", "first"),
                         deck_depth=("deck_depth", "first"), rib_depth=("rib_depth", "first"),
                         slab_depth=("slab_depth", "first"), overall_depth=("overall_depth", "first"),
                         concrete_volume=("concrete_volume", "first"), steel_volume=("steel_volume", "first"))
                    .reset_index())
        out = ROOT / "diagnostics" / f"V3_{floor_type}_legacy_provenance_audit.csv"
        out.parent.mkdir(exist_ok=True)
        result.to_csv(out, index=False)
        print(out)


if __name__ == "__main__":
    main()
