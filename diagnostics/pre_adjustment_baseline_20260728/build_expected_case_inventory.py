#!/usr/bin/env python3
"""Write the immutable inventory for the clean all-controls baseline run."""
from __future__ import annotations
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()

def main() -> None:
    controls = sorted((ROOT / "setup/control_files").glob("control_file_*.yaml"))
    controls = [p for p in controls if "PROVISIONAL" not in p.name]
    rows = []
    for p in controls:
        case_id = p.stem.removeprefix("control_file_")
        rows.append({"case_id":case_id, "control_file_path":str(p.relative_to(ROOT)), "control_sha256":sha(p),
                     "expected_output_directory":f"cases/{case_id}", "expected_structural_system_class":"ALL_ELIGIBLE_PRODUCTION_ASSEMBLIES",
                     "zero_feasible_assembly_accepted":case_id in {"zeitz_mass_timber", "zeitz_timber"},
                     "expected_validation_mapping":"AUTHORITATIVE_VALIDATION_POPULATION.csv where applicable",
                     "required_output_files":"summary_assemblies_ranked.csv;summary_assemblies_ranked_mass.csv;materials_per_floor_expanded.csv",
                     "post_run_status":"NOT_INVOKED"})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "EXPECTED_CASE_INVENTORY.csv", index=False)
    frame[["case_id", "control_file_path"]].to_csv(OUT / "EXPECTED_CASE_INVENTORY.tsv", index=False, sep="\t")
    print(f"Wrote {len(rows)} expected controls")
if __name__ == "__main__": main()
