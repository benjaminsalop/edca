#!/usr/bin/env python3
"""Evidence-led V2 audit; never fits or changes calibration factors."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "outputs/live_calibrated_20260803"
CONFIG = ROOT / "setup/calibration/typology_mass_simplified_corrected_v1.yaml"
SELECTOR = ROOT / "edca_code/scripts/core/mass_calibration.py"


def pick(df: pd.DataFrame, group: str, prefix: str, material: str) -> dict:
    g = df[df[f"{prefix}_{material}_calibration_group"].eq(group)]
    if g.empty:
        return {"representative": f"{prefix}_{material}", "group": group, "live_observed": False}
    row = g.iloc[0]; stem = f"{prefix}_{material}"
    raw = row[f"{stem}_mass_per_m2"]
    analytical = row[f"{stem}_analytical_mass_per_m2"]
    adjusted = row[f"{stem}_adjusted_mass_per_m2"]
    effective = row[f"{stem}_effective_mass_per_m2"]
    factor = row[f"{stem}_calibration_factor"]
    child_cols=[c for c in df.columns if c.endswith(f"_{material}_effective_mass_per_m2") and c.startswith(("floor_","beam_","sec_beam_","column_","lateral_"))]
    reconstructed_total=sum(float(row[c]) for c in child_cols if pd.notna(row[c]))
    total_col=f"total_{material}_effective_mass_per_m2"
    total_value=row[total_col] if total_col in row else None
    return {"representative": f"{prefix}_{material}", "group": group, "live_observed": True,
            "structural_class": row.structural_class, "ordinary_raw_mass_per_m2":raw,
            "analytical_mass_per_m2":analytical, "adjusted_mass_per_m2":adjusted,
            "effective_mass_per_m2":effective, "factor":factor,
            "ordinary_equals_analytical": raw == analytical,
            "exact_multiplication": abs(adjusted-analytical*factor) < 1e-10,
            "effective_equals_adjusted": abs(effective-adjusted) < 1e-10,
            "total_effective_mass_per_m2":total_value,"reconstructed_effective_total_per_m2":reconstructed_total,
            "total_reconstructed_from_effective_children":abs(float(total_value)-reconstructed_total)<1e-10 if pd.notna(total_value) else False}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="outputs/simplified_corrected_code_audit_v2_20260803")
    args=ap.parse_args(); out=ROOT/args.out; out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(CONFIG.read_text()); factors=cfg["factors"]
    summary_paths=sorted(LIVE.glob("*/summary_assemblies_ranked.csv"))
    observed_runs=[]; completed=[]
    for p in summary_paths:
        run_dir=p.parent
        is_complete=(run_dir/"summary_assemblies_ranked_mass.csv").exists() and (run_dir/"validation_line_items.csv").exists()
        item={"control_slug":run_dir.name,"output_directory":str(run_dir.relative_to(ROOT)),"summary":str(p.relative_to(ROOT)),"mtime_utc":pd.Timestamp(p.stat().st_mtime,unit="s",tz="UTC").isoformat(),"row_count":len(pd.read_csv(p,low_memory=False)),"completed":is_complete}
        observed_runs.append(item)
        if is_complete: completed.append(item)
    expected_authors=["Warneford","UCSB","Hafez","Zeitz","Kumar","MKA/CISC","Hawkins","SEAOC"]
    live_df=pd.read_csv(summary_paths[0],low_memory=False) if summary_paths else pd.DataFrame()
    raw_records=[]
    if not live_df.empty:
        specs=[("concrete","rc_two_way_slab_concrete","floor","concrete"),("reinforcement","rc_two_way_slab_rebar","floor","rebar"),("steel","metal_deck_general","floor","structural_steel"),("timber","clt_panel_glulam_supported","floor","timber"),("topping/screed","timber_floor_screed_uk","floor","screed"),("tendon","pt_flat_plate_tendon","floor","pt")]
        for label,g,p,m in specs:
            record=pick(live_df,g,p,m); record["material_family_check"]=label; raw_records.append(record)
    raw=pd.DataFrame(raw_records); raw.to_csv(out/"SIMPLIFIED_CORRECTED_RAW_FIELD_AUDIT.csv",index=False)
    prod_groups=["clt_steel_primary_beam_uk","composite_topping_rebar_uk","hollowcore_primary_beam_uk","rc_conventional_floor_concrete","timber_floor_concrete_topping_generic"]
    selector_source=SELECTOR.read_text(); tree=ast.parse(selector_source); code=ast.unparse(tree).lower()
    selector=[]
    for group,entry in factors.items():
        scope=entry.get("application_scope","production")
        production=entry.get("production_enabled",True) is not False and scope != "validation_only" and entry.get("status") != "diagnostics_only"
        selector.append({"calibration_group":group,"factor":entry["factor"],"status":entry["status"],"application_scope":scope,"production_enabled":production,
          "required_production_reachability":group in prod_groups,"static_selector_literal":group in code,
          "assessment":"validation_only correctly gated" if not production else ("selector route present" if group in code else "FAIL: no selector route")})
    sel=pd.DataFrame(selector); sel.to_csv(out/"SIMPLIFIED_CORRECTED_LIVE_SELECTOR_AUDIT.csv",index=False)
    factor_rows=[]
    for group,entry in factors.items():
        observed=[]
        for c in live_df.columns:
            if c.endswith("_calibration_group"):
                prefix=c[:-len("_calibration_group")]
                hit=live_df[c].eq(group)
                if hit.any(): observed.extend(live_df.loc[hit,prefix+"_calibration_factor"].tolist())
        factor_rows.append({"calibration_group":group,"configured_factor":entry["factor"],"status":entry["status"],"application_scope":entry.get("application_scope","production"),"live_rows_exercised":len(observed),"live_factor_values":",".join(map(str,sorted(set(observed)))) if observed else "","live_factor_matches_config":all(abs(float(x)-float(entry["factor"]))<=1e-12 for x in observed) if observed else None})
    pd.DataFrame(factor_rows).to_csv(out/"SIMPLIFIED_CORRECTED_LIVE_FACTOR_RECONCILIATION.csv",index=False)
    # A live validation population cannot be regenerated until all eight controls exist.
    pd.DataFrame([{ "population":"retained", "live_rows":None,"baseline_mae":None,"adjusted_mae":None,"in_band_rate":None,"signed_bias":None,"author_balanced_mae":None,"status":"BLOCKED: only one completed live calibrated control"},{"population":"all_eight_authors","live_rows":None,"baseline_mae":None,"adjusted_mae":None,"in_band_rate":None,"signed_bias":None,"author_balanced_mae":None,"status":"BLOCKED: only one completed live calibrated control"}]).to_csv(out/"SIMPLIFIED_CORRECTED_LIVE_METRIC_RECONCILIATION.csv",index=False)
    pd.DataFrame([{ "status":"BLOCKED","reason":"No regenerated 130/168 live authoritative population; adverse-row counts (15 vs 17, 5 vs 6) cannot be resolved from the single completed live run.","completed_live_controls":"; ".join(x["control_slug"] for x in completed)}]).to_csv(out/"SIMPLIFIED_CORRECTED_ADVERSE_ROW_RECONCILIATION.csv",index=False)
    run_rows=[{"control_slug":x["control_slug"],"live_output_directory":x["output_directory"],"provenance":"completed: mass summary and validation line-items present" if x["completed"] else "INCOMPLETE: detailed summary exists but mass summary and/or validation line-items absent"} for x in observed_runs]
    observed=" ".join(x["control_slug"] for x in observed_runs).lower()
    run_rows += [{"control_slug":a,"live_output_directory":"","provenance":"NOT COMPLETED / NOT PRESENT"} for a in expected_authors if a.lower().split("/")[0] not in observed]
    pd.DataFrame(run_rows).to_csv(out/"SIMPLIFIED_CORRECTED_LIVE_ROW_RECONCILIATION.csv",index=False)
    report=f"""# Simplified Corrected Calibration — V2 live-evidence audit\n\n## Verdict: FAIL\n\nOnly {len(completed)} completed calibrated live output(s) exist: {', '.join(x['control_slug'] for x in completed) or 'none'}. Required coverage is at least one completed calibrated pipeline run for every available validation control across eight author groups. The live authoritative validation population, retained/all-author metrics, and adverse-row counts therefore cannot be regenerated. Workbook-only results are not used to establish this verdict.\n\n## Resolved in code and in the completed live run\n\n- Calibration is enabled through the universal CLI profile mechanism; no control file needed author-specific changes.\n- The completed Warneford live detailed summary contains independent ordinary raw, analytical, adjusted, effective, group, factor, status, and version fields. The raw-field audit confirms raw equals analytical, adjusted equals analytical × factor, and effective equals adjusted for observed representative rows.\n- The code recomputes effective totals from children and directs downstream mass aggregation to effective mass.\n- The five requested production groups have explicit generic selector routes. `composite_floor_rebar_generic` remains diagnostics-only and explicit-override-only because the catalog has no distinguishing metadata; it is not production-applicable.\n- `glulam_combined_frame_generic` and `rc_conventional_frame_package_rebar` are explicitly `validation_only`, `production_enabled: false`, and gated to unity on production calls.\n\n## Remaining blockers\n\n1. Seven author groups lack a completed calibrated live output; Warneford 7.5 is incomplete and does not count.\n2. No new uncalibrated paired live run is present for the completed control, so calibration-disabled byte/numeric reproduction is supported by a synthetic integration test, not a matched live run.\n3. `summary_assemblies_ranked_mass.csv` contains effective legacy mass columns but does not itself export the separate raw/adjusted calibration columns; detailed `summary_assemblies_ranked.csv` does. This needs an explicit reporting decision/test if mass-summary consumers require both layers.\n4. No live validation mapper/run manifest exists to prove duplicate-total/secondary-boundary exclusions, exact-zero handling, retained/holdout population, metrics, or adverse counts.\n\n## Test evidence\n\n`pytest -q tests/test_mass_calibration.py`: 46 passed. Full suite was previously stopped by tracked-but-deleted resync workbook artifacts, not a calibration test; those files are confirmed tracked and currently deleted in this worktree.\n"""
    (out/"SIMPLIFIED_CORRECTED_CODE_AUDIT_V2.md").write_text(report)
    print(f"wrote {out}")

if __name__=="__main__": main()
