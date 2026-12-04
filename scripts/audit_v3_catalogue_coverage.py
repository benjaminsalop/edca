#!/usr/bin/env python3
"""Report product-evidence coverage without running EDCA or validation."""
from __future__ import annotations
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edca_code.scripts.core.physical_quantity_provisions import floor_physical_quantity_status

SYSTEMS = ("composite_deck", "hollowcore", "waffle_slab", "flat_slab", "pt_slab", "clt_floor")
df = pd.read_csv("inputs/canonical/floor_systems.csv", low_memory=False)
print("| System | Rows before V3 | Rows with required evidence | Rows eligible | Coverage % | Missing-data reason |")
print("|---|---:|---:|---:|---:|---|")
for system in SYSTEMS:
    rows = df[df.floor_type.fillna("").astype(str).str.lower().eq(system)]
    statuses = rows.apply(floor_physical_quantity_status, axis=1)
    eligible = int(sum(s.supported for s in statuses))
    missing = statuses.map(lambda s: s.status).loc[lambda s: s.ne("SUPPORTED")].value_counts()
    reason = "; ".join(f"{k} ({v})" for k, v in missing.items()) or "—"
    print(f"| {system} | {len(rows)} | {eligible} | {eligible} | {100*eligible/len(rows):.1f} | {reason} |")
