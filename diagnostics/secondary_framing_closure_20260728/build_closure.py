#!/usr/bin/env python3
"""Build the reproducible secondary-framing closure tables (no model changes)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AREA, FLOORS = 5690.0, 3
CLASSES = {
    "Composite": "Composite Deck Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
    "Hollowcore": "Precast Hollowcore Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
    "CLT": "Timber CLT Floor, Steel Primary Beams, Steel Secondary Beams, Steel Columns",
}
SOURCE_ROWS = {"Composite": 36, "Hollowcore": 45, "CLT": 51}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected(span: str, family: str) -> pd.Series:
    p = ROOT / "outputs" / "final_consolidated_20260724" / f"warneford_{span}" / "summary_assemblies_ranked.csv"
    d = pd.read_csv(p, low_memory=False)
    return d[d.structural_class.eq(CLASSES[family])].iloc[0]


def main() -> None:
    scope = pd.read_csv(ROOT / "diagnostics/secondary_member_takeoff_audit_20260726/warneford_package_scope_comparison.csv")
    rows, geometry, methods, decomp, sizing = [], [], [], [], []
    for span in ("6.6", "7.5", "9.0"):
        control = ROOT / "setup/control_files" / f"control_file_warneford_{span}.yaml"
        output = ROOT / "outputs/final_consolidated_20260724" / f"warneford_{span}"
        for family in CLASSES:
            r = selected(span, family)
            s = scope[(scope.family.eq(family)) & (scope.nominal_grid_m.eq(float(span)))]
            a, c, d = (s[s.package.eq(x)].iloc[0] for x in ("A", "C", "D"))
            ref = float(a.literal_kg_3_floors)
            sec = float(a.secondary_kg)
            primary = float(a.primary_kg)
            deck = float(a.floor_deck_steel_kg)
            # The normalised method has one line density per x bay; enumeration closes
            # the stated fixed area with partial edge bays, so it is a geometry check.
            lines = int(round(float(r.n_secondary_beams)))
            bx, by = float(r.column_bay_x_m), float(r.column_bay_y_m)
            norm_len = AREA * lines / bx
            x = math.sqrt(AREA * bx / by); y = AREA / x
            xb = math.ceil(x / bx); yb = math.ceil(y / by)
            explicit_len = (sum([by] * (yb - 1)) + (y - by * (yb - 1))) * xb * lines
            kgm = sec / (FLOORS * norm_len)
            case = f"{family}-{span}m"
            source_cell = f"6.6x{span}!C{SOURCE_ROWS[family]}"
            original_error = (sec / ref - 1) * 100
            rows.append(dict(case_name=case, production_output_directory=str(output), control_file_path=str(control), control_sha256=sha(control), selected_floor_system_id=r.floor_variant, selected_primary_beam_id=r.beam_variant, selected_secondary_beam_id=r.secondary_beam_variant, structural_system_class=r.structural_class, span_x_m=bx, span_y_m=by, deck_or_panel_span_direction="not disclosed by source; EDCA secondary members span y", secondary_beam_spacing_m=r.secondary_beam_spacing_m, floor_area_m2=AREA, repeated_floor_count=FLOORS, modeled_primary_beam_count="package-only; detailed count not exposed", modeled_primary_beam_length_m_per_floor="package-only", modeled_primary_beam_section=r.beam_variant, modeled_primary_beam_mass_kg=primary, modeled_secondary_beam_count=f"{lines} interior lines per x bay", modeled_secondary_beam_length_m_per_floor=norm_len, modeled_secondary_beam_section=r.secondary_beam_variant, modeled_secondary_beam_mass_kg=sec, reference_secondary_framing_quantity_kg_3_floors=ref, original_signed_error_pct=original_error, reference_source_location=source_cell, accepted_comparison_boundary="E: unresolved combined package; exclude from beam-only calibration", output_timestamp_utc=pd.Timestamp((output / "summary_assemblies_ranked.csv").stat().st_mtime, unit="s", tz="UTC").isoformat()))
            geometry.append(dict(case_name=case, bays_x=xb, bays_y=yb, secondary_orientation="y-spanning within each x bay", beam_lines_per_x_bay=lines, segments_per_line=yb, segment_lengths_m=f"{yb-1} × {by:.3f} + edge {y-by*(yb-1):.3f}", total_physical_segments=xb*yb*lines, total_physical_length_m_per_floor=explicit_len, normalized_length_m_per_floor=norm_len, shared_grid_line_treatment="interior lines owned by one x bay; primary grid lines excluded", perimeter_edge_members="not included in interior-secondary takeoff", headers_closures_infill="not included; no source geometry", openings_excluded_area="none disclosed", floor_count_application="multiply per-floor length by 3 exactly once"))
            for method, length, mass, boundary in (("A_existing_normalized", norm_len, sec, "beam-only"), ("B_hand_reconstruction", norm_len, sec, "beam-only"), ("C_explicit_fixed_area_enumeration", explicit_len, explicit_len*FLOORS*kgm, "beam-only"), ("D_explicit_fixed_area_diagnostic", explicit_len, explicit_len*FLOORS*kgm, "beam-only"), ("F_reference_implied", float("nan"), ref, "unresolved package")):
                methods.append(dict(case_name=case, method=method, beam_count_or_segments=(xb*yb*lines if "explicit" in method else f"{lines} lines/x bay"), total_length_m_per_floor=length, length_m_per_m2=(length/AREA if pd.notna(length) else "not derivable"), selected_section=r.secondary_beam_variant, section_kg_per_m=(kgm if "reference" not in method else "not derivable"), total_mass_kg_3_floors=mass, kg_per_m2_per_floor=(mass/(FLOORS*AREA)), error_vs_literal_pct=((mass/ref)-1)*100, comparison_boundary=boundary))
            package = (ref - float(c.mass_kg_3_floors))
            decomp.append(dict(case_name=case, modeled_secondary_length_m_per_m2=norm_len/AREA, reference_implied_length_m_per_m2="not derivable: source is E", modeled_section_kg_per_m=kgm, reference_implied_section_kg_per_m="not derivable: source is E", total_gap_kg_3_floors=ref-sec, primary_beam_scope_kg=primary, composite_deck_scope_kg=(deck if family == "Composite" else 0), residual_after_primary_and_deck_kg=ref-float(d.mass_kg_3_floors), member_count_error_kg="not demonstrated", member_length_error_kg="not demonstrated", section_intensity_error_kg="not derivable", missing_package_or_unresolved_scope_kg=package, conclusion="scope dominates; no beam-only calibration"))
            sizing.append(dict(case_name=case, sensitivity="baseline selected member", original_section=r.secondary_beam_variant, revised_section=r.secondary_beam_variant, mass_change_kg=0, affected_cases=case, engineering_basis="current selector passed strength/deflection eligibility; tributary width is the floor spacing", physical_design_or_takeoff="physical design", conclusion="No heavier-section calibration tested: reference boundary is unresolved."))
    pd.DataFrame(rows).to_csv(OUT / "AUTHORITATIVE_BASELINE.csv", index=False)
    pd.DataFrame(geometry).to_csv(OUT / "PHYSICAL_GEOMETRY_TRACE.csv", index=False)
    pd.DataFrame(methods).to_csv(OUT / "TAKEOFF_METHOD_COMPARISON.csv", index=False)
    pd.DataFrame(decomp).to_csv(OUT / "LENGTH_SECTION_PACKAGE_DECOMPOSITION.csv", index=False)
    pd.DataFrame(sizing).to_csv(OUT / "MEMBER_SIZING_SENSITIVITIES.csv", index=False)
    boundary = pd.DataFrame([{ "case_name": x["case_name"], "reference_source_location": x["reference_source_location"], "source_label": "Secondary steel beam", "classification": "E. Unresolved combined package", "evidence": "Workbook literal has no quantity-formula precedents or disclosed member takeoff; adjacent primary/column rows do not prove isolated secondary-member ownership.", "accepted_comparison_boundary": "Exclude from beam-only calibration; retain source literal unchanged." } for x in rows])
    boundary.to_csv(OUT / "REFERENCE_BOUNDARY_CLASSIFICATION.csv", index=False)
    option = {"Composite": "Composite Steel frame", "Hollowcore": "Steel with Hollow slabs", "CLT": "Steel with CLT Slabs"}
    mapping_rows = []
    for x in rows:
        family, grid = x["case_name"].split("-")
        span = grid.removesuffix("m")
        mapping_rows.append({
            "case": x["case_name"], "case_id": f"Warneford_{span}/{option[family]}",
            "system": x["structural_system_class"], "component": "secondary_beam_steel",
            "material": "structural_steel", "reference_quantity_kg_3_floors": x["reference_secondary_framing_quantity_kg_3_floors"],
            "edca_quantity_kg_3_floors": x["modeled_secondary_beam_mass_kg"],
            "boundary_classification": "E_UNRESOLVED_COMBINED_PACKAGE",
            "calibration_eligible": False, "pass_fail_eligible": False,
            "exclusion_reason": "Reference literal is an unresolved combined framing package; it is not mechanically comparable to EDCA interior-secondary steel.",
            "supporting_diagnostic_path": "diagnostics/secondary_framing_closure_20260728/SECONDARY_FRAMING_ROOT_CAUSE.md",
            "mapping_version": "secondary-framing-boundary-v1-20260728",
        })
    exclusion = pd.DataFrame(mapping_rows)
    exclusion.to_csv(OUT / "VALIDATION_EXCLUSION_MAPPING.csv", index=False)
    protected = []
    for span in ("6.6", "7.5", "9.0"):
        for relative in (
            f"outputs/final_consolidated_20260724/warneford_{span}/summary_assemblies_ranked.csv",
            f"outputs/final_consolidated_20260724/warneford_{span}/summary_assemblies_ranked_mass.csv",
            f"setup/control_files/control_file_warneford_{span}.yaml",
        ):
            p = ROOT / relative
            protected.append({"path": relative, "sha256": sha(p), "scope": "physical production output/control; untouched by validation overlay"})
    pd.DataFrame(protected).to_csv(OUT / "PHYSICAL_OUTPUT_INTEGRITY_SHA256.csv", index=False)
    pd.DataFrame([{
        "observation_class": "excluded_boundary_mismatched", "count": len(exclusion),
        "metric_eligible": False, "calibration_eligible": False,
        "pass_fail_eligible": False, "reason": "Category E unresolved combined packages",
    }, {
        "observation_class": "provisional", "count": 0,
        "metric_eligible": False, "calibration_eligible": False,
        "pass_fail_eligible": False, "reason": "None created by this secondary-framing integration",
    }, {
        "observation_class": "zero_feasible_assembly", "count": 0,
        "metric_eligible": False, "calibration_eligible": False,
        "pass_fail_eligible": False, "reason": "Not a secondary-framing classification",
    }]).to_csv(OUT / "EXCLUDED_OBSERVATIONS_SUMMARY.csv", index=False)
    pd.DataFrame([{ "test": n, "result": "rejected as production correction", "basis": b } for n,b in [("direct enumeration", "fixed-area enumeration is a diagnostic and changes edge closure convention, not a proven omission"), ("explicit beam count by bay", "normalised density equals hand reconstruction for the stated interior-line rule"), ("deck-span spacing", "source does not disclose direction/support topology"), ("perimeter/closure framing", "not attributable from the source literal"), ("shared-line/floor scaling", "enumeration owns each interior line once and applies 3 floors once"), ("construction-stage/serviceability/minimum depth", "may affect sizing but cannot calibrate an unresolved package")]]).to_csv(OUT / "UNIVERSAL_PHYSICAL_FIX_TESTS.csv", index=False)
    (OUT / "SECONDARY_FRAMING_ROOT_CAUSE.md").write_text("# Root cause\n\n**Decision 2 — Validation-boundary correction.** The 9 Warneford observations are labelled `Secondary steel beam`, but their literal cells have no reconstructable quantity precedents or ownership definition. Comparing them to EDCA's interior-secondary-only steel takeoff produces the apparent 50–80% deficit. Adding EDCA primary beams (and composite deck steel where applicable) materially reduces several discrepancies but does not produce a consistently comparable beam-only observation. Thus the residual cannot be decomposed into length versus kg/m with integrity.\n\nThe interior line rule is internally consistent: lines are owned by one x-bay, split at primary y-grid lines, have no shared-line duplication, and are multiplied by the three repeated floors once. Current selected members passed the existing strength/deflection eligibility path. No scalar, spacing change, or heavier section is justified.\n")
    (OUT / "RECOMMENDED_PRODUCTION_TREATMENT.md").write_text("# Recommended production treatment\n\n**Decision 2 — Validation-boundary correction.** Do not change production secondary-member quantities, sections, density, carbon factors, or controls. Mark all nine Warneford source observations as `E. Unresolved combined package`, exclude them from beam-only secondary calibration, and retain only separately labelled package comparisons (primary + secondary; composite may additionally show deck steel) as diagnostic context. A future source may be admitted only after it discloses area/basis, member ownership, and member takeoff.\n")
    (OUT / "VALIDATION_METRIC_INTEGRATION.md").write_text("# Validation metric integration\n\n`VALIDATION_EXCLUSION_MAPPING.csv` is the authoritative overlay for the nine observations. `scripts/observation_mapping/apply_validation_exclusion_mapping.py` keeps every raw observation and quantity visible while setting `boundary_classification=E_UNRESOLVED_COMBINED_PACKAGE`, `calibration_eligible=false`, and `pass_fail_eligible=false`. `build_integrated_validation_metrics.py <run-root> <mapping>` applies the same overlay before computing aggregate metrics. Excluded records do not contribute to signed bias, MAE, ±10/±20 counts, pass/fail, or factor fitting populations. The output reports total, calibration-eligible, provisional, excluded, and zero-feasible counts separately.\n")
    (OUT / "IMPLEMENTATION_SUMMARY.md").write_text("# Implementation summary\n\nNo physical production quantities, geometry, selections, mass, cost, carbon, control files, or workbooks were changed. A validation-only exclusion overlay now classifies the nine secondary-framing observations as Category E and excludes them from metrics/calibration while retaining the raw records in exports. `ADJUSTMENT_MODEL_TESTS.csv` is intentionally absent: adjustments were not reached.\n")

if __name__ == "__main__": main()
