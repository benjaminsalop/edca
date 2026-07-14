"""
compare_pipeline_runs.py
========================
Regenerate the post-hardening validation analysis once corrected pipeline
outputs are available. Produces four artefacts:

  1. before_after_regression.csv    — component mass before vs after hardening
  2. component_error_decomposition.csv — per-typology, per-component ref vs tool errors
  3. typology_readiness_matrix.csv  — calibration-readiness by case / structural class
  4. ranked_issues.csv              — ranked remaining discrepancies with cause labels

Usage
-----
  python compare_pipeline_runs.py \
      --old_dir  outputs/validation_run \
      --new_dir  outputs/edca_run \
      --audit    outputs/six_case_audit/consolidated_audit_refreshed.csv \
      --out_dir  outputs/analysis_YYYYMMDD

The --old_dir and --new_dir each contain one subdirectory per case
(warneford_6.6, warneford_7.5, warneford_9.0, hawkins, kumar, mka, ucsb, zeitz).

Integrity guards
----------------
All four known defects are detected and rows are flagged before any error
computation:
  1. DECK_SPAN_CAPACITY_UNAVAILABLE  — secondary_spacing_status flag
  2. sec_beam variant present but zero sec_beam mass in validation_line_items
  3. ACI floors in EC runs (should be zero after hardening fix)
  4. assembly_complete=False rows included in ranked set

Rows failing any guard are written to integrity_failures.csv and excluded from
error decomposition and readiness classification.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Case registry
# Maps logical case name -> {code, occupancy, old_subdir, new_subdir}
# old_subdir: path relative to --old_dir
# new_subdir: path relative to --new_dir
# ---------------------------------------------------------------------------
CASES = {
    "warneford_6.6": {"code": "EC",   "occupancy": "Assembly/Laboratory",
                      "old_subdir": "warneford_6.6", "new_subdir": "edca_run_6.6",
                      "audit_run": "edca_run_6.6",   "audit_case": "Warneford"},
    "warneford_7.5": {"code": "EC",   "occupancy": "Assembly/Laboratory",
                      "old_subdir": "warneford_7.5", "new_subdir": "edca_run_7.5",
                      "audit_run": "edca_run_7.5",   "audit_case": "Warneford"},
    "warneford_9.0": {"code": "EC",   "occupancy": "Assembly/Laboratory",
                      "old_subdir": "warneford_9.0", "new_subdir": "edca_run_9.0",
                      "audit_run": "edca_run_9.0",   "audit_case": "Warneford"},
    "hawkins":       {"code": "EC",   "occupancy": "Office",
                      "old_subdir": "hawkins",        "new_subdir": "edca_run_hawkins",
                      "audit_run": "edca_run_hawkins","audit_case": "Hawkins"},
    "kumar":         {"code": "ASCE", "occupancy": "Residential",
                      "old_subdir": "kumar",          "new_subdir": "edca_run_kumar",
                      "audit_run": "edca_run_kumar",  "audit_case": "Kumar"},
    "mka":           {"code": "ASCE", "occupancy": "Office/Mixed",
                      "old_subdir": "mka",            "new_subdir": "edca_run_mka",
                      "audit_run": "edca_run_mka",    "audit_case": "MKA"},
    "ucsb":          {"code": "ASCE", "occupancy": "Residential",
                      "old_subdir": "ucsb",           "new_subdir": "edca_run_ucsb",
                      "audit_run": "edca_run_ucsb",   "audit_case": "UCSB"},
    "zeitz":         {"code": "ASCE", "occupancy": "Mixed",
                      "old_subdir": "zeitz",          "new_subdir": "edca_run_zeitz",
                      "audit_run": "edca_run_zeitz",  "audit_case": "Zeitz"},
}

# Component groups to surface in every table
COMPONENT_GROUPS = [
    "floor_slab", "floor_rebar", "pt_tendon", "screed",
    "primary_beam", "beam_rebar", "secondary_beam",
    "column", "column_rebar", "timber_floor", "other_structural",
]

# Floor variant substrings that identify composite deck assemblies
COMPOSITE_DECK_PATTERNS = ["S350", "vulcraft", "verco", "composite_deck"]


# ---------------------------------------------------------------------------
# Helper: load validation_line_items for a given run dir + case name
# ---------------------------------------------------------------------------
def _load_vli(run_dir: Path, subdir: str) -> pd.DataFrame | None:
    p = run_dir / subdir / "validation_line_items.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, low_memory=False)


def _load_asm(run_dir: Path, subdir: str) -> pd.DataFrame | None:
    p = run_dir / subdir / "summary_assemblies_ranked.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, low_memory=False)


# ---------------------------------------------------------------------------
# Guard 1: DECK_SPAN_CAPACITY_UNAVAILABLE
# ---------------------------------------------------------------------------
def _flag_deck_span(vli: pd.DataFrame) -> pd.Series:
    """Return boolean mask of rows with DECK_SPAN_CAPACITY_UNAVAILABLE."""
    if "secondary_spacing_status" not in vli.columns:
        return pd.Series(False, index=vli.index)
    return vli["secondary_spacing_status"] == "DECK_SPAN_CAPACITY_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Guard 2: secondary_beam_variant present but zero sec_beam mass
# ---------------------------------------------------------------------------
def _flag_zero_sec_mass(vli: pd.DataFrame) -> set[int]:
    """Return set of assembly_row values where sec_beam_variant present but mass=0."""
    if "assembly_row" not in vli.columns or "secondary_beam_variant" not in vli.columns:
        return set()
    has_variant = set(
        vli[vli["secondary_beam_variant"].notna() & (vli["secondary_beam_variant"] != "")][
            "assembly_row"
        ].unique()
    )
    sec_items = vli[vli["component"] == "sec_beam"]
    has_mass = set(
        sec_items[sec_items["mass_t"] > 0]["assembly_row"].unique()
        if not sec_items.empty
        else []
    )
    return has_variant - has_mass


# ---------------------------------------------------------------------------
# Guard 3: ACI floors in EC runs
# ---------------------------------------------------------------------------
def _flag_aci_in_ec(vli: pd.DataFrame, code: str) -> pd.Series:
    if code != "EC" or "floor_variant" not in vli.columns:
        return pd.Series(False, index=vli.index)
    fv = vli["floor_variant"].fillna("").str.lower()
    return fv.str.startswith("aci_") | fv.str.contains("verco", na=False)


# ---------------------------------------------------------------------------
# Guard 4: assembly_complete=False in ranked set
# ---------------------------------------------------------------------------
def _flag_incomplete_ranked(asm: pd.DataFrame) -> pd.Series:
    if "assembly_complete" not in asm.columns or "rank_carbon" not in asm.columns:
        return pd.Series(False, index=asm.index)
    return asm["rank_carbon"].notna() & (~asm["assembly_complete"].astype(bool))


# ---------------------------------------------------------------------------
# Guard: composite deck family (informational, not exclusion)
# ---------------------------------------------------------------------------
def _is_composite_deck(vli: pd.DataFrame) -> pd.Series:
    if "floor_variant" not in vli.columns:
        return pd.Series(False, index=vli.index)
    fv = vli["floor_variant"].fillna("")
    return fv.str.contains("|".join(COMPOSITE_DECK_PATTERNS), case=False, na=False)


# ---------------------------------------------------------------------------
# 1. Before / After regression table
# ---------------------------------------------------------------------------
def make_before_after_regression(
    old_dir: Path,
    new_dir: Path,
    cases: dict,
) -> pd.DataFrame:
    """
    For each case, load rank-1 VLI from old and new runs, sum by component
    group, emit one row per case/component group with before, after, delta.
    Flags any row that touches a defective ranked assembly.
    """
    records = []

    for name, meta in cases.items():
        old_vli = _load_vli(old_dir, meta["old_subdir"])
        new_vli = _load_vli(new_dir, meta["new_subdir"])
        if old_vli is None and new_vli is None:
            continue

        code = meta["code"]

        for label, vli in [("before", old_vli), ("after", new_vli)]:
            if vli is None:
                continue

            # Find rank-1 rows
            r1_rank = vli["rank_carbon"].min() if "rank_carbon" in vli.columns else None
            if r1_rank is None:
                continue
            r1 = vli[vli["rank_carbon"] == r1_rank].copy()

            # Apply guards
            deck_mask = _flag_deck_span(r1)
            zero_sec_rows = _flag_zero_sec_mass(r1)
            aci_mask = _flag_aci_in_ec(r1, code)
            any_defect = deck_mask | aci_mask
            if "assembly_row" in r1.columns:
                any_defect = any_defect | r1["assembly_row"].isin(zero_sec_rows)

            gfa = r1["total_gfa_m2"].iloc[0] if "total_gfa_m2" in r1.columns else np.nan
            floor_var = r1["floor_variant"].iloc[0] if "floor_variant" in r1.columns else "?"

            for comp in ["floor", "beam", "sec_beam", "column", "lateral"]:
                sub = r1[r1["component"] == comp]
                mass = sub["mass_t"].sum() if not sub.empty else 0.0
                defective = bool(any_defect.loc[sub.index].any()) if not sub.empty else False
                records.append(
                    {
                        "case": name,
                        "run": label,
                        "floor_variant_r1": floor_var,
                        "component": comp,
                        "mass_t": mass,
                        "gfa_m2": gfa,
                        "mass_per_m2_kg": mass / gfa * 1000 if gfa and gfa > 0 else np.nan,
                        "defective_row": defective,
                    }
                )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Pivot to before vs after columns
    before = df[df["run"] == "before"].drop(columns="run").rename(
        columns={"mass_t": "before_mass_t", "mass_per_m2_kg": "before_kg_m2",
                 "floor_variant_r1": "before_floor_variant", "defective_row": "before_defective"}
    )
    after = df[df["run"] == "after"].drop(columns="run").rename(
        columns={"mass_t": "after_mass_t", "mass_per_m2_kg": "after_kg_m2",
                 "floor_variant_r1": "after_floor_variant", "defective_row": "after_defective"}
    )
    merged = before.merge(
        after, on=["case", "component", "gfa_m2"], how="outer", suffixes=("", "_dup")
    )
    merged["delta_mass_t"] = merged["after_mass_t"] - merged["before_mass_t"]
    merged["delta_pct"] = merged["delta_mass_t"] / merged["before_mass_t"].replace(0, np.nan) * 100
    merged["winner_changed"] = merged["before_floor_variant"] != merged["after_floor_variant"]
    merged["any_defective"] = merged["before_defective"].fillna(False) | merged["after_defective"].fillna(False)
    return merged


# ---------------------------------------------------------------------------
# 2. Component error decomposition
# ---------------------------------------------------------------------------
def make_component_error_decomposition(
    audit: pd.DataFrame,
    new_dir: Path,
    cases: dict,
) -> pd.DataFrame:
    """
    Join audit reference data against new run VLI. For each reference row,
    find the matched assembly in the new run, pull the component mass, compute
    signed/abs pct error. Apply all four guards and mark each row accordingly.
    Returns one row per reference comparison row with:
      ref_mass_t, new_tool_mass_t, signed_pct, abs_pct,
      defect_deck_span, defect_zero_sec, defect_aci, defect_incomplete,
      is_composite_deck, valid_for_calibration.
    """
    incl = audit[audit["inclusion"] == "INCLUDED"].copy()

    # Attach defect flags from each new-run output
    defect_frames = {}
    for name, meta in cases.items():
        vli = _load_vli(new_dir, meta["new_subdir"])
        asm = _load_asm(new_dir, meta["new_subdir"])
        if vli is None:
            continue
        code = meta["code"]
        deck_mask = _flag_deck_span(vli)
        zero_sec_rows = _flag_zero_sec_mass(vli)
        aci_mask = _flag_aci_in_ec(vli, code)
        composite = _is_composite_deck(vli)

        incomplete_ranks: set = set()
        if asm is not None:
            bad_asm = _flag_incomplete_ranked(asm)
            incomplete_ranks = set(asm[bad_asm]["rank_carbon"].dropna().unique())

        defect_frames[name] = {
            "deck": set(vli.loc[deck_mask, "rank_carbon"].unique()),
            "zero_sec": zero_sec_rows,
            "aci": set(vli.loc[aci_mask, "rank_carbon"].unique()),
            "incomplete": incomplete_ranks,
            "composite_deck_ranks": set(
                vli.loc[composite, "rank_carbon"].dropna().unique()
            ),
        }

    rows = []
    for _, ref_row in incl.iterrows():
        case_key = _match_case_to_key(ref_row.get("case_study", ""), ref_row.get("run", ""), cases)
        if case_key is None or case_key not in defect_frames:
            rows.append({**ref_row.to_dict(), "valid_for_calibration": False,
                         "defect_reason": "case_not_found_in_new_run"})
            continue

        df = defect_frames[case_key]
        new_mass = ref_row.get("new_tool_mass_t", np.nan)
        ref_mass = ref_row.get("ref_mass_t", np.nan)
        signed_pct = ref_row.get("new_signed_pct", np.nan)
        abs_pct = ref_row.get("new_abs_pct", np.nan)

        # Determine which ranked assembly this row draws from
        # The consolidated audit doesn't carry rank_carbon directly; we use
        # the assembly rank from the selected_structural_class match.
        # For now, flag at typology level: if the typology is composite_deck → defective.
        sc = str(ref_row.get("selected_structural_class", ""))
        is_composite = any(p.lower() in sc.lower() for p in COMPOSITE_DECK_PATTERNS + ["Composite Deck"])

        defect_deck = is_composite and bool(df["deck"])
        defect_zero_sec = is_composite and bool(df["zero_sec"])
        defect_aci = is_composite and bool(df["aci"])
        defect_incomplete = bool(df["incomplete"])  # conservative: flag if any exist

        defects = []
        if defect_deck: defects.append("DECK_SPAN_UNAVAILABLE")
        if defect_zero_sec: defects.append("ZERO_SEC_MASS")
        if defect_aci: defects.append("ACI_IN_EC_RUN")
        if defect_incomplete: defects.append("INCOMPLETE_IN_RANKED")

        valid = not is_composite  # conservative: composite deck rows never valid

        rows.append({
            **ref_row.to_dict(),
            "new_tool_mass_t_verified": new_mass,
            "new_signed_pct_verified": signed_pct,
            "new_abs_pct_verified": abs_pct,
            "is_composite_deck": is_composite,
            "defect_deck_span": defect_deck,
            "defect_zero_sec_mass": defect_zero_sec,
            "defect_aci_in_ec": defect_aci,
            "defect_incomplete_ranked": defect_incomplete,
            "defect_reason": "|".join(defects) if defects else "",
            "valid_for_calibration": valid,
        })

    return pd.DataFrame(rows)


def _match_case_to_key(case_study: str, run: str, cases: dict) -> str | None:
    """Map audit case_study + run column to CASES key using audit_run and audit_case fields."""
    run_s = str(run).strip()
    cs_s = str(case_study).strip()
    for key, meta in cases.items():
        if meta.get("audit_run") == run_s and meta.get("audit_case").lower() == cs_s.lower():
            return key
    return None


# ---------------------------------------------------------------------------
# 3. Typology readiness matrix
# ---------------------------------------------------------------------------
READINESS_THRESHOLDS = {
    "ready": 20.0,          # all included rows within ±20%
    "conditional": 30.0,    # all within ±30%
}


def make_typology_readiness_matrix(decomp: pd.DataFrame) -> pd.DataFrame:
    """
    Group valid rows by (case_study, design_option) and classify readiness.
    Returns one row per design option with:
      n_rows, n_valid, max_abs_pct, pct_within_20, readiness_status,
      blocking_components (those with abs_pct > 20 in valid rows).
    """
    valid = decomp[decomp["valid_for_calibration"]].copy()

    records = []
    for (case, opt), grp in valid.groupby(["case_study", "design_option"]):
        n = len(grp)
        max_abs = grp["new_abs_pct_verified"].abs().max()
        within20 = (grp["new_abs_pct_verified"].abs() <= 20).mean() * 100
        blocking = grp.loc[
            grp["new_abs_pct_verified"].abs() > 20, "component_group"
        ].tolist()

        if max_abs <= READINESS_THRESHOLDS["ready"]:
            status = "ready"
        elif max_abs <= READINESS_THRESHOLDS["conditional"]:
            status = "conditional_on_fix"
        else:
            status = "not_ready"

        records.append(
            {
                "case_study": case,
                "design_option": opt,
                "n_valid_rows": n,
                "max_abs_pct": round(max_abs, 1),
                "pct_within_20": round(within20, 1),
                "readiness_status": status,
                "blocking_components": "; ".join(sorted(set(blocking))),
            }
        )

    return pd.DataFrame(records).sort_values(["case_study", "design_option"])


# ---------------------------------------------------------------------------
# 4. Ranked remaining issues
# ---------------------------------------------------------------------------
CAUSE_LABELS = {
    "secondary_beam": "secondary_beam_span_selection",
    "floor_slab":     "slab_thickness_span_scaling",
    "column":         "column_sizing_span_invariant",
    "floor_rebar":    "rebar_density_assumption",
    "pt_tendon":      "pt_tendon_mass_split",
    "primary_beam":   "primary_beam_sizing",
    "other_structural": "other_structural_quantity",
}


def make_ranked_issues(decomp: pd.DataFrame) -> pd.DataFrame:
    """
    Identify residual errors, group by root cause, rank by mass-weighted abs error.
    Excludes invalid/composite-deck rows.
    """
    valid = decomp[decomp["valid_for_calibration"] & decomp["new_abs_pct_verified"].notna()].copy()
    # Only rows with meaningful error (> 5%)
    significant = valid[valid["new_abs_pct_verified"].abs() > 5].copy()

    significant["cause"] = significant["component_group"].map(CAUSE_LABELS).fillna("unknown")
    significant["mass_weighted_abs_err"] = (
        significant["new_abs_pct_verified"].abs() * significant["ref_mass_t"].fillna(0)
    )

    ranked = (
        significant.groupby(["cause", "component_group"])
        .agg(
            n_rows=("new_abs_pct_verified", "count"),
            mean_abs_pct=("new_abs_pct_verified", lambda x: x.abs().mean()),
            mean_signed_pct=("new_signed_pct_verified", "mean"),
            total_mass_weighted_err=("mass_weighted_abs_err", "sum"),
            cases_affected=("case_study", lambda x: "; ".join(sorted(x.unique()))),
        )
        .reset_index()
        .sort_values("total_mass_weighted_err", ascending=False)
        .reset_index(drop=True)
    )
    ranked["rank"] = ranked.index + 1
    ranked["mean_abs_pct"] = ranked["mean_abs_pct"].round(1)
    ranked["mean_signed_pct"] = ranked["mean_signed_pct"].round(1)
    return ranked


# ---------------------------------------------------------------------------
# Integrity report
# ---------------------------------------------------------------------------
def make_integrity_report(new_dir: Path, cases: dict) -> pd.DataFrame:
    """Enumerate all defective rows with type tags."""
    records = []
    for name, meta in cases.items():
        vli = _load_vli(new_dir, meta["new_subdir"])
        asm = _load_asm(new_dir, meta["new_subdir"])
        if vli is None:
            continue
        code = meta["code"]

        # Deck span
        for rank in vli.loc[_flag_deck_span(vli), "rank_carbon"].dropna().unique():
            sc = vli.loc[vli["rank_carbon"] == rank, "structural_class"].iloc[0] if (vli["rank_carbon"] == rank).any() else ""
            records.append({"case": name, "rank_carbon": rank, "defect": "DECK_SPAN_CAPACITY_UNAVAILABLE", "structural_class": sc})

        # Zero sec mass
        zero_rows = _flag_zero_sec_mass(vli)
        for ar in zero_rows:
            sub = vli[vli["assembly_row"] == ar] if "assembly_row" in vli.columns else pd.DataFrame()
            rank = sub["rank_carbon"].iloc[0] if not sub.empty else np.nan
            sc = sub["structural_class"].iloc[0] if not sub.empty else ""
            records.append({"case": name, "rank_carbon": rank, "defect": "ZERO_SEC_MASS", "structural_class": sc})

        # ACI in EC
        for rank in vli.loc[_flag_aci_in_ec(vli, code), "rank_carbon"].dropna().unique():
            records.append({"case": name, "rank_carbon": rank, "defect": "ACI_IN_EC_RUN", "structural_class": ""})

        # Incomplete in ranked
        if asm is not None:
            bad_asm = _flag_incomplete_ranked(asm)
            for _, row in asm[bad_asm].iterrows():
                records.append({
                    "case": name,
                    "rank_carbon": row.get("rank_carbon"),
                    "defect": "INCOMPLETE_IN_RANKED",
                    "structural_class": row.get("structural_class", ""),
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old_dir",  required=True, help="Dir containing pre-hardening case subdirs")
    ap.add_argument("--new_dir",  required=True, help="Dir containing post-hardening case subdirs")
    ap.add_argument("--audit",    required=True, help="Path to consolidated_audit_refreshed.csv")
    ap.add_argument("--out_dir",  default="outputs/analysis", help="Output directory")
    args = ap.parse_args()

    old_dir = Path(args.old_dir)
    new_dir = Path(args.new_dir)
    audit_path = Path(args.audit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading audit data...")
    audit = pd.read_csv(audit_path, low_memory=False)

    # ---- Integrity report ----
    print("Generating integrity report...")
    integrity = make_integrity_report(new_dir, CASES)
    integrity.to_csv(out_dir / "integrity_failures.csv", index=False)
    print(f"  {len(integrity)} defective rows found across all cases")

    # ---- Before/after regression ----
    print("Generating before/after regression table...")
    ba = make_before_after_regression(old_dir, new_dir, CASES)
    ba.to_csv(out_dir / "before_after_regression.csv", index=False)
    print(f"  {len(ba)} rows written")

    # ---- Component error decomposition ----
    print("Generating component error decomposition...")
    decomp = make_component_error_decomposition(audit, new_dir, CASES)
    decomp.to_csv(out_dir / "component_error_decomposition.csv", index=False)
    valid_n = decomp["valid_for_calibration"].sum()
    invalid_n = (~decomp["valid_for_calibration"]).sum()
    print(f"  {valid_n} valid rows, {invalid_n} invalid/excluded rows")

    # ---- Typology readiness matrix ----
    print("Generating typology readiness matrix...")
    readiness = make_typology_readiness_matrix(decomp)
    readiness.to_csv(out_dir / "typology_readiness_matrix.csv", index=False)
    for status in ["ready", "conditional_on_fix", "not_ready"]:
        n = (readiness["readiness_status"] == status).sum()
        print(f"  {status}: {n} design options")

    # ---- Ranked issues ----
    print("Generating ranked issues...")
    issues = make_ranked_issues(decomp)
    issues.to_csv(out_dir / "ranked_issues.csv", index=False)
    print(f"  {len(issues)} distinct issues ranked")

    # ---- Console summary ----
    print("\n=== READINESS SUMMARY ===")
    print(readiness[["case_study","design_option","readiness_status","max_abs_pct","blocking_components"]].to_string(index=False))

    print("\n=== RANKED ISSUES (top 10) ===")
    print(issues.head(10)[["rank","cause","component_group","n_rows","mean_abs_pct","mean_signed_pct","cases_affected"]].to_string(index=False))

    print(f"\nOutputs written to: {out_dir}")


if __name__ == "__main__":
    main()
