#!/usr/bin/env python3
"""Classify every expected case after the clean run; fail closed on omissions."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) != 2: raise SystemExit(f"usage: {sys.argv[0]} OUTPUT_ROOT")
root = Path(sys.argv[1]); inventory = pd.read_csv(Path(__file__).parent / "EXPECTED_CASE_INVENTORY.csv")
statuses=[]
for row in inventory.itertuples(index=False):
    out = root / row.expected_output_directory
    log = root / "logs" / f"{row.case_id}.log"
    ranked, mass, materials = (out / x for x in ["summary_assemblies_ranked.csv", "summary_assemblies_ranked_mass.csv", "materials_per_floor_expanded.csv"])
    if not log.exists(): status="NOT_INVOKED"
    elif not ranked.exists() or not mass.exists() or not materials.exists(): status="OUTPUT_INCOMPLETE"
    else:
        d=pd.read_csv(ranked, low_memory=False)
        status="ZERO_FEASIBLE_ASSEMBLY" if d.empty or ("eligible_for_ranking" in d and not d.eligible_for_ranking.fillna(False).any()) else "COMPLETED"
    statuses.append({**row._asdict(), "actual_output_directory":str(out), "post_run_status":status})
out=pd.DataFrame(statuses); out.to_csv(root / "CASE_RUN_MANIFEST.csv", index=False)
bad=out.post_run_status.isin(["NOT_INVOKED","OUTPUT_INCOMPLETE","EXECUTION_FAILED"])
print(out.post_run_status.value_counts().to_string())
if bad.any(): raise SystemExit("FAIL: missing, incomplete, or failed expected cases")
