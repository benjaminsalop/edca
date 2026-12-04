"""Decompose every scored V5.1 prediction into per-component mass atoms."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs/validation_v5_1_workbook/V5_1_validation_comparisons_corrected.csv"
OUT = ROOT / "outputs/industry_calibration_v5_1_pass2"

PARTS = ["floor", "primary_beam", "secondary_beam", "column", "lateral"]
MATS = ["concrete", "rebar", "steel", "timber", "pt", "screed"]
TOTALMAP = {"total_concrete_mass_kg": "concrete", "total_rebar_mass_kg": "rebar",
            "total_structural_steel_mass_kg": "steel", "total_timber_mass_kg": "timber",
            "total_pt_mass_kg": "pt", "total_screed_mass_kg": "screed"}
KEEP = ["assembly_id", "structural_class", "floor_family", "floor_variant", "beam_variant",
        "secondary_beam_variant", "column_variant", "normalization_area_m2", "gfa_m2"] + \
       [f"{p}_{m}_mass_kg" for p in PARTS for m in MATS] + list(TOTALMAP) + ["total_material_mass_kg"]


def main() -> None:
    rows = [r for r in csv.DictReader(RAW.open(encoding="utf-8-sig")) if r["status"] == "comparable"]
    tables: dict[str, pd.DataFrame] = {}
    for path in sorted({r["output_file"] for r in rows}):
        frame = pd.read_csv(ROOT / path, low_memory=False)
        tables[path] = frame[[c for c in KEEP if c in frame.columns]].set_index("assembly_id")

    def value(assembly, name):
        v = assembly.get(name)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return v if math.isfinite(v) else 0.0

    out, mismatches = [], []
    for row in rows:
        assembly = tables[row["output_file"]].loc[int(row["assembly_id"])]
        atoms: dict[str, float] = {}
        for field in row["output_fields"].split("+"):
            if field in TOTALMAP:
                mat = TOTALMAP[field]
                parts = {f"{p}|{mat}": value(assembly, f"{p}_{mat}_mass_kg") for p in PARTS}
                if not math.isclose(sum(parts.values()), value(assembly, field), rel_tol=1e-6, abs_tol=1e-3):
                    mismatches.append((row["observation_id"], field))
                for k, v in parts.items():
                    atoms[k] = atoms.get(k, 0.0) + v
            elif field == "total_material_mass_kg":
                for p in PARTS:
                    for m in MATS:
                        atoms[f"{p}|{m}"] = atoms.get(f"{p}|{m}", 0.0) + value(assembly, f"{p}_{m}_mass_kg")
            else:
                part, _, rest = field.partition("_")
                if field.startswith(("primary_beam", "secondary_beam")):
                    part = "_".join(field.split("_")[:2])
                mat = field[len(part) + 1:].replace("_mass_kg", "")
                atoms[f"{part}|{mat}"] = atoms.get(f"{part}|{mat}", 0.0) + value(assembly, field)
        total = sum(atoms.values()) / 1000.0
        if not math.isclose(total, float(row["prediction_t"]), rel_tol=1e-9, abs_tol=1e-9):
            mismatches.append((row["observation_id"], "SUM"))
        out.append(dict(
            observation_id=row["observation_id"], source=row["source"], project=row["project"],
            case_id=row["case_id"], component=row["component"], component_class=row["component_class"],
            material=row["material"], structural_system=row["structural_system"],
            physical_tuple=row["physical_tuple"], output_fields=row["output_fields"],
            assembly_id=row["assembly_id"], rank=row["rank"], output_file=row["output_file"],
            floor_variant=str(assembly.get("floor_variant") or ""),
            floor_family=str(assembly.get("floor_family") or ""),
            area_m2=value(assembly, "normalization_area_m2") or value(assembly, "gfa_m2"),
            reference_t=float(row["reference_t"]), raw_prediction_t=float(row["prediction_t"]),
            raw_signed=float(row["signed_error"]), raw_ape=float(row["ape"]),
            atoms={k: v for k, v in atoms.items() if v > 0}))
    (OUT / "_atoms.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"rows": len(out), "mismatches": len(mismatches),
                      "examples": mismatches[:5]}, indent=2))


if __name__ == "__main__":
    main()
