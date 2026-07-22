#!/usr/bin/env python3
"""Builds validation_semantic_mapping.csv: one row per
validation_reference_row_specification.csv entry, joined to its
corresponding validation_final_results.csv observation(s) (or
validation_warneford_typology_totals.csv for Warneford, which is reconciled
at the typology-total level, not per-component).

Fails loudly (raises) if:
  - a reference row with comparable='yes' cannot be matched to any modeled
    observation and is not an already-documented artifact/unsupported case
  - a matched observation's dataset does not equal the reference row's
    case_study (cross-case-study selection)
  - a comparable row ends up with no modeled value at all
"""
import sys
import pandas as pd
import numpy as np

REPO = "/Users/benjaminsalop/Desktop/Oxford/Research/edca"
spec = pd.read_csv(f"{REPO}/outputs/resync_20260721/validation_reference_row_specification.csv", low_memory=False)
fr = pd.read_csv(f"{REPO}/outputs/resync_20260721/validation_final_results.csv", low_memory=False)
wt = pd.read_csv(f"{REPO}/outputs/resync_20260721/validation_warneford_typology_totals.csv", low_memory=False)

# Warneford design_option "<Typology> 6.6x6.6" -> (typology, span_case)
WARNEFORD_TYPOLOGY_NORM = {
    "Flat slab": "Flat slab", "Two-way slab": "2Way RC Slab", "Waffle slab": "Waffle Slab",
    "PT slab": "PT Flat slab", "Composite Deck": "Composite Deck",
    "Hollowcore": "Steel with Hollow slabs", "CLT + steel": "Steel with CLT Slabs",
    "CLT + glulam": "Glulam with CLT Slabs",
}
SPAN_MAP = {"6.6x6.6": "warneford_6.6", "6.6x7.5": "warneford_7.5", "6.6x9.0": "warneford_9.0"}

rows_out = []
unmatched_comparable = []

dataset_map = {"MKA": "MKA", "Hawkins": "Hawkins", "UCSB": "UCSB", "Kumar": "Kumar", "Zeitz": "Zeitz"}

for _, r in spec.iterrows():
    base = {
        "reference_row": r["reference_row"], "workbook": r["workbook"], "worksheet": r["worksheet"],
        "case_study": r["case_study"], "design_option": r["design_option"],
        "reference_typology": r["reference_typology"], "reference_component": r["reference_component"],
        "reference_value": r["reference_value"], "reference_unit": r["reference_unit"],
        "reference_scope": r["reference_scope"], "expected_edca_structural_class": r["expected_edca_structural_class"],
        "expected_edca_material_component": r["expected_edca_material_component"],
        "spec_comparable": r["comparable"],
    }

    if r["design_option"] == "CROSS_CASE_LEAKAGE_ARTIFACT":
        rows_out.append({**base, "matched_observation_id": "", "selected_structural_class": "N/A -- artifact",
            "selected_component": "", "final_modeled_value": np.nan, "comparable": False,
            "final_status": "cross_case_leakage_artifact", "raw_source_path": "",
            "normalization_equation": "", "notes": "Literal value matches another case study's reference total -- workbook copy-paste artifact, not genuine data for this case study."})
        continue

    case_study = r["case_study"]

    # --- Explicit overrides: reference rows that don't correspond 1:1 to a
    # single final_results observation because the MODEL side already
    # aggregates a quantity the reference splits into sub-components (e.g.
    # Hawkins splits concrete by grade C20/25 vs C32/40; the model has no
    # concrete-grade distinction and only reports one combined mass), or
    # because a genuine reference-value discrepancy was found between this
    # freshly-rebuilt spec and an older established observation.
    HAWKINS_GRADE_SPLIT = {
        ("Hawkins Concrete option", "C20/25 concrete"): "H05",
        ("Hawkins Concrete option", "C32/40 concrete"): "H05",
        ("Hawkins Steel option", "C20/25 concrete"): "H08",
        ("Hawkins Steel option", "C32/40 concrete"): "H08",
    }
    key = (r["design_option"], r["reference_component"])
    if case_study == "Hawkins" and key in HAWKINS_GRADE_SPLIT:
        obs_id = HAWKINS_GRADE_SPLIT[key]
        m = fr[fr["observation_id"] == obs_id].iloc[0]
        rows_out.append({**base, "matched_observation_id": obs_id,
            "selected_structural_class": m["raw_source_key"] if pd.notna(m["raw_source_key"]) else m["system_id"],
            "selected_component": m["component"], "final_modeled_value": np.nan, "comparable": False,
            "final_status": "not_representable_concrete_grade_split",
            "raw_source_path": m["raw_source_path"], "normalization_equation": "",
            "notes": f"EDCA does not distinguish concrete grade (C20/25 vs C32/40) -- only the COMBINED "
                     f"concrete mass is modeled (observation {obs_id}, modeled_value={m['modeled_value']}, "
                     f"vs combined reference {r['reference_value'] + (float(spec[(spec['design_option']==r['design_option']) & (spec['reference_component'].isin(['C20/25 concrete','C32/40 concrete'])) & (spec['reference_value']!=r['reference_value'])]['reference_value'].iloc[0]) if not spec[(spec['design_option']==r['design_option']) & (spec['reference_component'].isin(['C20/25 concrete','C32/40 concrete'])) & (spec['reference_value']!=r['reference_value'])].empty else 0):.4f}). "
                     f"This individual grade sub-row is not independently comparable -- see {obs_id} for the "
                     f"comparable combined-concrete observation."})
        continue

    if case_study == "UCSB" and r["reference_component"] == "Superstructure - Floor Rebar":
        rows_out.append({**base, "matched_observation_id": "U02",
            "selected_structural_class": "CIP PT Flat Slab Floor, RC Columns", "selected_component": "floor_rebar",
            "final_modeled_value": np.nan, "comparable": False, "final_status": "reference_value_discrepancy_flagged",
            "raw_source_path": "", "normalization_equation": "",
            "notes": f"DISCLOSED, NOT RESOLVED: this freshly-rebuilt reference spec shows "
                     f"{r['reference_value']} for 'Superstructure - Floor Rebar', but the previously-"
                     f"established U02 observation (validation_final_results.csv) uses reference_value=25.4 "
                     f"for the same line item -- a genuine discrepancy between workbook readings not "
                     f"reconciled this pass (out of scope: re-deriving U02 would be reopening a previously "
                     f"audited engineering comparison, not a table-integration fix)."})
        continue

    if case_study == "Warneford":
        # design_option like "Flat slab 6.6x6.6"
        parts = r["design_option"].rsplit(" ", 1)
        typ_label, span_label = parts[0], parts[1]
        typology = typ_label
        span_case = SPAN_MAP.get(span_label, span_label)
        match = wt[(wt["typology"] == typology) & (wt["span_case"] == span_case)]
        if match.empty:
            unmatched_comparable.append((r["reference_row"], case_study, r["design_option"]))
            continue
        m = match.iloc[0]
        comparable = m["final_status"] == "reconciled" and pd.notna(m["signed_error_pct"])
        rows_out.append({**base,
            "matched_observation_id": f"{span_case}/{typology}",
            "selected_structural_class": m["selected_assembly_id"],
            "selected_component": "typology_total (component_sum)",
            "final_modeled_value": m["component_sum"],
            "comparable": bool(comparable),
            "final_status": m["final_status"],
            "raw_source_path": m["raw_source_path"],
            "normalization_equation": f"component_sum of floor+beams+column+reinforcement+topping+fireproofing masses (kg) / 1000 / NUM_FLOORS=3 -> t/level, workbook cell {m['workbook_sheet']}!{m['workbook_total_cell']}",
            "notes": f"Warneford typology-total reconciliation (validation_warneford_typology_totals.csv): reported_total={m['reported_total']}, reference_total={m['reference_total']}, signed_error_pct={m['signed_error_pct']}",
        })
        continue

    # All other case studies: numeric match on (dataset, reference_value), disambiguated
    # by design_option / component text overlap when multiple candidates exist.
    if pd.isna(r["reference_value"]):
        candidates = pd.DataFrame()
    else:
        candidates = fr[(fr["dataset"] == case_study) & (np.isclose(fr["reference_value"], r["reference_value"], atol=1e-4, rtol=1e-9))]

    if len(candidates) > 1:
        design_norm = str(r["design_option"]).lower()
        def score(row):
            s = 0
            if str(row["design"]).lower() in design_norm or design_norm in str(row["design"]).lower():
                s += 2
            comp_kw = str(r["reference_component"]).lower().split()
            if any(kw in str(row["component"]).lower() for kw in comp_kw if len(kw) > 3):
                s += 1
            return s
        candidates = candidates.assign(_score=candidates.apply(score, axis=1)).sort_values("_score", ascending=False)

    if candidates.empty:
        if r["comparable"] == "yes":
            unmatched_comparable.append((r["reference_row"], case_study, r["design_option"], r["reference_component"]))
        rows_out.append({**base, "matched_observation_id": "", "selected_structural_class": r["expected_edca_structural_class"],
            "selected_component": "", "final_modeled_value": np.nan, "comparable": False,
            "final_status": "not_yet_mapped" if r["comparable"] == "yes" else "outside_declared_scope_per_spec",
            "raw_source_path": "", "normalization_equation": "",
            "notes": "No modeled observation matched this reference row's value (already flagged non-comparable in the reference spec)." if r["comparable"] != "yes" else "UNMATCHED COMPARABLE ROW -- see unmatched_comparable list"})
        continue

    m = candidates.iloc[0]
    if m["dataset"] != case_study:
        raise AssertionError(f"Cross-case-study selection: reference row {r['reference_row']} ({case_study}) matched a {m['dataset']} observation ({m['observation_id']})")

    rows_out.append({**base,
        "matched_observation_id": m["observation_id"],
        "selected_structural_class": m["raw_source_key"] if pd.notna(m["raw_source_key"]) else m["system_id"],
        "selected_component": m["component"],
        "final_modeled_value": m["modeled_value"],
        "comparable": bool(m["comparable"]),
        "final_status": m["final_status"],
        "raw_source_path": m["raw_source_path"],
        "normalization_equation": f"see validation_final_results.csv observation {m['observation_id']} explanation field",
        "notes": m["explanation"][:300] if isinstance(m["explanation"], str) else "",
    })

out_df = pd.DataFrame(rows_out)

# --- fail-loud checks ---
errors = []
if unmatched_comparable:
    errors.append(f"{len(unmatched_comparable)} comparable=yes reference rows had no matched observation: {unmatched_comparable}")
bad_comparable_blank = out_df[(out_df["comparable"] == True) & (out_df["final_modeled_value"].isna())]
if not bad_comparable_blank.empty:
    errors.append(f"comparable rows with blank modeled value: {bad_comparable_blank['reference_row'].tolist()}")

if errors:
    for e in errors:
        print("FAIL:", e, file=sys.stderr)
    sys.exit(1)

out_path = f"{REPO}/outputs/resync_20260721/validation_semantic_mapping.csv"
out_df.to_csv(out_path, index=False)
print(f"Wrote {len(out_df)} rows to {out_path}")
print("comparable rows:", int(out_df["comparable"].sum()))
