#!/usr/bin/env python3
"""Render the requested human-review audit from the immutable crosswalk."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inputs" / "validation" / "observation_crosswalk.csv"
OUT = ROOT / "diagnostics" / "corrected_analytical_baseline_v2" / "observation_crosswalk_audit.csv"


def main() -> None:
    data = pd.read_csv(SOURCE, keep_default_na=False)
    audit = pd.DataFrame({
        "observation_id": data["observation_id"],
        "reference source": data["reference_source"],
        "reference quantity": data["reference_quantity"],
        "EDCA case": data["edca_case_id"],
        "EDCA output": data["edca_output_field"],
        "scope match": data["edca_scope"],
        "mapping evidence": data["mapping_evidence"],
        "status": data["mapping_status"],
        "manual_review_reason": data["mapping_reason"],
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(OUT, index=False)
    print(f"Wrote {len(audit)} rows to {OUT}")


if __name__ == "__main__":
    main()
