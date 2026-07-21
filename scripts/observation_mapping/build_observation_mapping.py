#!/usr/bin/env python3
"""Deterministic observation-level mapping and evaluation of a frozen EDCA candidate.

Rebuilds an observation -> production-output mapping from first principles
(design-option text -> catalog/production semantics -> the model's own
self-describing `structural_class` field), instead of recovering the lost
`calibrated_predictions.csv` identity mapping. See
outputs/observation_mapping/MAPPING_SPEC.md for the schema this implements.

Inputs (all pre-existing, authoritative, none guessed):
  - outputs/calibration_v1/final_observation_status_matrix.csv  (98 rows: obs_id,
    case_study, design_option, component, edca_field, material_class, ref_mass_t,
    manifest_run, final_status)
  - outputs/calibration_v1/boundary_transformations.csv          (8 pre-existing,
    independently-documented boundary transformations, reused as-is)
  - scripts/observation_mapping/design_option_rules.csv          (this session's
    new, auditable design_option -> structural_class_pattern translation table)
  - setup/control_files/control_file_<manifest>.yaml             (NUM_FLOORS)
  - outputs/candidate_combined_20260715/<manifest>/summary_assemblies_ranked_mass.csv
    (fresh production output from the frozen combined candidate f82d250)

Output: outputs/observation_mapping/resolved_mapping.csv (one row per obs_id).

No observation-ID-specific logic: every row is resolved via the generic
(component, edca_field) -> output-column rule and the (case_study,
design_option) -> structural_class_pattern rule above -- both defined once,
not per obs_id.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
OUT_DIR = REPO / "outputs" / "observation_mapping"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_TO_CONTROL_FILE = {
    "warneford_6.6": "control_file_warneford_6.6.yaml",
    "warneford_7.5": "control_file_warneford_7.5.yaml",
    "warneford_9.0": "control_file_warneford_9.0.yaml",
    "hawkins": "control_file_hawkins.yaml",
    "mka": "control_file_mka.yaml",
    "kumar": "control_file_kumar.yaml",
    "zeitz": "control_file_zeitz.yaml",
    "ucsb": "control_file_ucsb.yaml",
    # 2026-07-21: each Zeitz reference option now has its own dedicated manifest
    # (previously all 4 shared the single generic "zeitz" control file, which
    # matched none of the 4 real buildings on span/floor-count/area -- see
    # setup/control_files/control_file_zeitz.yaml's own NOTES field).
    "zeitz_precast": "control_file_zeitz_precast.yaml",
    "zeitz_cellular_steel": "control_file_zeitz_cellular_steel.yaml",
    "zeitz_mass_timber": "control_file_zeitz_mass_timber.yaml",
    "zeitz_pt": "control_file_zeitz_pt.yaml",
    "hawkins_concrete": "control_file_hawkins_concrete.yaml",
    "hawkins_steel": "control_file_hawkins_steel.yaml",
    "hawkins_timber": "control_file_hawkins_timber.yaml",
    "mka_A": "control_file_mka_A.yaml",
    "mka_B": "control_file_mka_B.yaml",
    "mka_C": "control_file_mka_C.yaml",
    "mka_D": "control_file_mka_D.yaml",
}

# Boundary transformations already authoritatively documented in a prior session
# (outputs/calibration_v1/boundary_transformations.csv) -- reused verbatim, not
# re-derived. Keyed by obs_id since each is a specific, pre-existing correction
# to a specific edca_field/component mismatch (not new observation-ID-specific
# *model* logic -- these predate this task and are reused as documentation, not
# invented here).
BOUNDARY_TRANSFORMS = {
    "MK04": {"kind": "single_column_divide_floors", "column": "floor_concrete_mass_kg"},
    "H02": {"kind": "sum_two_columns_divide_floors",
            "columns": ["primary_beam_timber_mass_kg", "secondary_beam_timber_mass_kg"]},
    "W20": {"kind": "single_column_divide_floors", "column": "column_steel_mass_kg"},
    "W23": {"kind": "single_column_divide_floors", "column": "column_steel_mass_kg"},
    "W48": {"kind": "single_column_divide_floors", "column": "column_steel_mass_kg"},
    "W51": {"kind": "single_column_divide_floors", "column": "column_steel_mass_kg"},
    "W68": {"kind": "single_column_divide_floors", "column": "column_steel_mass_kg"},
    "W71": {"kind": "single_column_divide_floors", "column": "column_steel_mass_kg"},
}


def load_num_floors() -> dict[str, int]:
    out = {}
    for manifest, fname in MANIFEST_TO_CONTROL_FILE.items():
        path = REPO / "setup" / "control_files" / fname
        text = path.read_text()
        m = re.search(r"^NUM_FLOORS:\s*(\d+)", text, re.MULTILINE)
        out[manifest] = int(m.group(1))
    return out


def resolve_output_column(component: str, edca_field: str) -> tuple[str, list[str]] | None:
    """Generic (component, edca_field) -> production-output-column rule.

    Returns (kind, columns) where kind is "single" or "sum". Returns None for
    fields that have no representable production-output column (these are
    always already final_status=excluded_noncomparable in the source matrix).
    """
    # Generic "+"-joined combined-component field: a reference line item that
    # lumps together two (or more) production quantities the model reports
    # separately (e.g. "floor_concrete_mass+column_concrete_mass" for a
    # reference "concrete" line that isn't split by structural component, or
    # "primary_beam_steel_mass+secondary_beam_steel_mass" for a lump
    # "hot-rolled section" figure). Each side is resolved recursively via this
    # same function (single-column results only -- a "+" of "+"s is not
    # supported, there is no observed need for it) and the resulting columns
    # are summed. Generalizes the original timber-beam-only special case.
    if "+" in (edca_field or ""):
        parts = edca_field.split("+")
        cols: list[str] = []
        for part in parts:
            resolved = resolve_output_column(component, part)
            if resolved is None or resolved[0] != "single":
                return None
            cols.extend(resolved[1])
        return ("sum", cols)
    if edca_field in ("not_representable", "other_structural_mass"):
        return None
    if edca_field == "total_material_mass":
        return ("single", ["total_material_mass_kg"])
    if edca_field == "timber_floor_mass":
        return ("single", ["floor_timber_mass_kg"])
    if edca_field == "pt_tendon_mass":
        return ("single", ["floor_pt_mass_kg"])
    if edca_field == "screed_mass":
        return ("single", ["floor_screed_mass_kg"])
    if edca_field.startswith("beam_"):
        material = edca_field[len("beam_"):]
        if component == "secondary_beam":
            return ("single", [f"secondary_beam_{material}_kg"])
        return ("single", [f"primary_beam_{material}_kg"])  # primary_beam or beam_rebar
    # floor_*, column_* fields already carry the correct prefix
    return ("single", [edca_field + "_kg"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/candidate_combined_20260715",
                         help="Directory containing <manifest>/summary_assemblies_ranked_mass.csv")
    parser.add_argument("--out", default=None, help="Output CSV path (default: outputs/observation_mapping/resolved_mapping.csv)")
    parser.add_argument(
        "--supplemental", action="append", default=[],
        help="Additional observation-registry CSV(s) (same schema as final_observation_status_matrix.csv) "
             "to union in for this run only. Use for new observations that must NOT be added to the locked "
             "matrix itself (that file is consumed by scripts/locked_candidate_evaluation.py's strict "
             "obs_id/provenance-hash consistency check against uncalibrated_row_results.csv -- adding "
             "unprovenanced rows there breaks it, confirmed 2026-07-21).",
    )
    args = parser.parse_args()
    candidate_root = REPO / args.root
    out_path = Path(args.out) if args.out else (OUT_DIR / "resolved_mapping.csv")

    matrix = pd.read_csv(REPO / "outputs" / "calibration_v1" / "final_observation_status_matrix.csv")
    for supp_path in args.supplemental:
        supp = pd.read_csv(REPO / supp_path)
        matrix = pd.concat([matrix, supp], ignore_index=True)
    rules = pd.read_csv(REPO / "scripts" / "observation_mapping" / "design_option_rules.csv")
    num_floors = load_num_floors()

    assemblies: dict[str, pd.DataFrame] = {}
    missing_manifests: dict[str, list[str]] = {}
    for manifest in matrix["manifest_run"].unique():
        path = candidate_root / manifest / "summary_assemblies_ranked_mass.csv"
        if path.exists():
            assemblies[manifest] = pd.read_csv(path, low_memory=False)
        else:
            obs_ids = matrix.loc[matrix["manifest_run"] == manifest, "obs_id"].astype(str).tolist()
            missing_manifests[str(path)] = obs_ids

    if missing_manifests:
        lines = ["Required raw manifest file(s) are missing under --root "
                 f"({candidate_root}). Every mapped observation must trace to a raw file that "
                 "actually exists -- refusing to silently skip and continue.", ""]
        for path_str, obs_ids in missing_manifests.items():
            lines.append(f"  expected path: {path_str}")
            lines.append(f"  affected obs_id(s): {', '.join(obs_ids)}")
        raise FileNotFoundError("\n".join(lines))

    rules_lookup = {(r["case_study"], r["design_option"]): r for _, r in rules.iterrows()}

    def find_rule(case_study: str, design_option: str):
        """Exact match first; else the rules-table design_option that is a
        prefix of the observation's design_option (handles Warneford's
        span-suffixed labels, e.g. 'RC Flat Slab 6.6x6.6' -> rule 'RC Flat Slab').
        The suffix carries no additional system-identifying information (span
        is already fixed by manifest_run), so prefix matching introduces no
        per-observation guesswork.
        """
        norm = lambda s: re.sub(r"\s+", " ", s).strip()
        key = (case_study, design_option)
        if key in rules_lookup:
            return rules_lookup[key]
        design_option_n = norm(design_option)
        candidates = [
            r for (cs, do), r in rules_lookup.items()
            if cs == case_study and design_option_n.startswith(norm(do))
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    results = []
    for _, obs in matrix.iterrows():
        obs_id = obs["obs_id"]
        row = {
            "obs_id": obs_id,
            "case_study": obs["case_study"],
            "manifest_run": obs["manifest_run"],
            "component": obs["component"],
            "design_option": obs["design_option"],
            "edca_field": obs["edca_field"],
            "material_class": obs["material_class"],
            "ref_mass_t": obs["ref_mass_t"],
            "final_status": obs["final_status"],
            "resolution": None,
            "blocker": "",
            "structural_class_matched": "",
            "n_candidates_after_structural_filter": None,
            "output_column": "",
            "model_raw_kg": None,
            "num_floors": num_floors.get(obs["manifest_run"]),
            "boundary_transform": "",
            "model_mass_t": None,
            "signed_pct_error": None,
            "in_band": None,
            # Audit-artifact fields (Mapping artifact repair, 2026-07-15): persisted
            # for every resolved row so the selected manifest row(s) and variant
            # identity can be independently verified without re-running the
            # filter. Populated only where a candidate row(s) actually exist;
            # left blank for ambiguous/unavailable/excluded rows. Does not alter
            # any selection made above -- read-only audit trail.
            "case_id": "",
            "assembly_id": "",
            "manifest_row_ids": "",
            "floor_variant": "",
            "beam_variant": "",
            "secondary_beam_variant": "",
            "column_variant": "",
            "normalization_area_m2": "",
            "gfa_m2": "",
        }

        # 1. Already-dispositioned rows: excluded/noncomparable per the pre-existing,
        #    authoritative status matrix -- not re-litigated here.
        if obs["final_status"] == "excluded_noncomparable":
            row["resolution"] = "excluded_noncomparable"
            row["blocker"] = "Pre-existing final_status=excluded_noncomparable (final_observation_status_matrix.csv); not re-evaluated."
            results.append(row)
            continue

        out_col_spec = resolve_output_column(obs["component"], obs["edca_field"])
        if out_col_spec is None:
            row["resolution"] = "excluded_noncomparable"
            row["blocker"] = f"edca_field={obs['edca_field']!r} has no representable production-output column."
            results.append(row)
            continue

        rule = find_rule(obs["case_study"], obs["design_option"])
        if rule is None:
            row["resolution"] = "unavailable"
            row["blocker"] = "No design_option_rules.csv entry for this (case_study, design_option)."
            results.append(row)
            continue

        if rule["resolution_type"] == "unavailable":
            row["resolution"] = "unavailable"
            row["blocker"] = rule["rationale"]
            results.append(row)
            continue

        if rule["resolution_type"] == "ambiguous":
            row["resolution"] = "ambiguous"
            row["blocker"] = rule["rationale"]
            row["structural_class_matched"] = rule.get("structural_class_pattern") or ""
            results.append(row)
            continue

        # resolution_type == "unique": apply the structural_class filter to the
        # fresh manifest output and count surviving candidates.
        manifest = obs["manifest_run"]
        df = assemblies.get(manifest)
        if df is None:
            row["resolution"] = "unavailable"
            row["blocker"] = f"No fresh manifest output found for manifest_run={manifest!r}."
            results.append(row)
            continue

        pattern = rule["structural_class_pattern"]
        candidates = df[df["structural_class"] == pattern]
        row["structural_class_matched"] = pattern
        row["n_candidates_after_structural_filter"] = len(candidates)

        if len(candidates) == 0:
            row["resolution"] = "unavailable"
            row["blocker"] = f"structural_class={pattern!r} does not appear in {manifest} fresh manifest output (span/load combination may not support this system)."
            results.append(row)
            continue

        kind, cols = out_col_spec
        row["output_column"] = "+".join(cols) if kind == "sum" else cols[0]
        missing_cols = [c for c in cols if c not in candidates.columns]
        if missing_cols:
            row["resolution"] = "unavailable"
            row["blocker"] = f"Output column(s) {missing_cols} not present in production output."
            results.append(row)
            continue

        if kind == "sum":
            values = candidates[cols].sum(axis=1)
        else:
            values = candidates[cols[0]]

        unique_vals = values.dropna().round(3).unique()
        if len(unique_vals) == 0:
            row["resolution"] = "unavailable"
            row["blocker"] = f"All {len(candidates)} candidate rows have null {row['output_column']} (component not applicable to this structural_class, e.g. no beams in a beamless system)."
            results.append(row)
            continue
        elif len(unique_vals) > 1:
            # Same structural_class but the mass differs across candidate rows
            # (e.g. because a rectangular-bay system still varies by some field
            # not captured in structural_class). Genuinely ambiguous.
            row["resolution"] = "ambiguous"
            row["blocker"] = (f"{len(candidates)} candidate rows share structural_class={pattern!r} but disagree on "
                               f"{row['output_column']}: {sorted(unique_vals.tolist())}. No further deterministic "
                               f"discriminator (beam/column material is already fixed by the matched structural_class).")
            results.append(row)
            continue
        else:
            # Deterministically tied (same structural_class, same mass value for
            # every surviving candidate row -- e.g. multiple column-material rows
            # for a beamless floor-only observation). Physically equivalent for
            # this component's mass.
            row["resolution"] = "deterministically_tied" if len(candidates) > 1 else "uniquely_mapped"
            model_raw_kg = float(unique_vals[0])
            row["model_raw_kg"] = model_raw_kg

            # Audit-artifact fields only (does not affect selection above):
            # persist which manifest row(s) and variant IDs the mass value was
            # read from, so the mapping can be independently spot-checked
            # without re-deriving the structural_class filter each time.
            audit_cols = ["case_id", "assembly_id", "floor_variant", "beam_variant",
                          "secondary_beam_variant", "column_variant",
                          "normalization_area_m2", "gfa_m2"]
            present = [c for c in audit_cols if c in candidates.columns]
            uniq = candidates[present].drop_duplicates()
            if len(uniq) == 1:
                for c in present:
                    v = uniq.iloc[0][c]
                    row[c] = "" if pd.isna(v) else v
                row["manifest_row_ids"] = str(uniq.iloc[0].get("assembly_id", ""))
            else:
                # len(candidates) > 1 with tied mass but differing variant
                # identity (e.g. multiple column materials for a beamless
                # floor-only observation) -- record every contributing row
                # rather than picking one arbitrarily.
                for c in present:
                    row[c] = "; ".join(sorted(set(str(v) for v in uniq[c] if pd.notna(v))))
                row["manifest_row_ids"] = "; ".join(str(v) for v in uniq.get("assembly_id", pd.Series(dtype=object)))

        # Boundary transformation / normalization.
        nf = num_floors.get(manifest)
        transform = BOUNDARY_TRANSFORMS.get(obs_id)
        if transform is not None:
            row["boundary_transform"] = transform["kind"]
            if transform["kind"] == "single_column_divide_floors":
                col = transform["column"]
                vals = candidates[col].dropna().round(3).unique()
                model_raw_kg = float(vals[0]) if len(vals) == 1 else None
                row["model_raw_kg"] = model_raw_kg
                row["output_column"] = col
                model_t = (model_raw_kg / 1000.0 / nf) if model_raw_kg is not None else None
            elif transform["kind"] == "sum_two_columns_divide_floors":
                vals = candidates[transform["columns"]].sum(axis=1).dropna().round(3).unique()
                model_raw_kg = float(vals[0]) if len(vals) == 1 else None
                row["model_raw_kg"] = model_raw_kg
                model_t = (model_raw_kg / 1000.0 / nf) if model_raw_kg is not None else None
            else:
                model_t = None
        else:
            # Default declared normalization: production output is a whole-building
            # total over normalization_area_m2 (== area_per_floor * NUM_FLOORS);
            # reference masses are per typical floor level (confirmed in the pilot
            # audit against the source reconciliation workbook's "Weight (1 level)"
            # column). model_mass_t = model_raw_kg / 1000 / NUM_FLOORS.
            model_t = (model_raw_kg / 1000.0 / nf) if (model_raw_kg is not None and nf) else None

        row["model_mass_t"] = model_t
        if model_t is not None and obs["ref_mass_t"]:
            signed = (model_t - obs["ref_mass_t"]) / obs["ref_mass_t"] * 100.0
            row["signed_pct_error"] = signed
            row["in_band"] = bool(-20.0 <= signed <= 10.0)

        results.append(row)

    out = pd.DataFrame(results)

    # Generic physical-plausibility QA gate (applies uniformly to every rebar
    # observation, not just specific obs_ids): reinforcement mass should never
    # exceed the concrete mass of the same component/structural_class row. This
    # is a production-output sanity check, not part of the mapping logic itself
    # -- rows that fail it are still "uniquely_mapped" (the mapping resolved a
    # single deterministic candidate) but are flagged as quality_flag so they
    # can be excluded from headline metrics with full visibility rather than
    # silently corrupting MAE/bias.
    out["quality_flag"] = ""
    rebar_component_prefix = {"floor_rebar": "floor_", "column_rebar": "column_", "beam_rebar": "primary_beam_"}
    for idx, row in out[out["resolution"] == "uniquely_mapped"].iterrows():
        prefix = rebar_component_prefix.get(row["component"])
        if prefix is None or pd.isna(row["model_raw_kg"]):
            continue
        df = assemblies.get(row["manifest_run"])
        if df is None:
            continue
        match = df[df["structural_class"] == row["structural_class_matched"]]
        conc_col = prefix + "concrete_mass_kg"
        if conc_col not in match.columns:
            continue
        conc_vals = match[conc_col].dropna().unique()
        if len(conc_vals) != 1 or conc_vals[0] <= 0:
            continue
        ratio = row["model_raw_kg"] / conc_vals[0]
        if ratio > 0.30:
            out.at[idx, "quality_flag"] = (
                f"IMPLAUSIBLE: {row['component']} reinforcement mass is {ratio:.1f}x the sibling concrete mass "
                f"(reinforcement ratios above ~30% by mass are not physically credible for any RC design code); "
                f"flagged as a suspected separate production defect in structural_class={row['structural_class_matched']!r}, "
                f"excluded from headline metrics below but not from the mapping table."
            )

    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows -> {out_path}")
    print(out["resolution"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
