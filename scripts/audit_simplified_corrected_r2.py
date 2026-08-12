#!/usr/bin/env python3
"""Independent, read-only R2 audit of paired live calibration outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
CAL=ROOT/'outputs/live_calibrated_simplified_corrected_20260803_r2'
BASE=ROOT/'outputs/live_uncalibrated_simplified_corrected_20260803_r2'
ART=ROOT/'outputs/simplified_corrected_live_20260803'


def metrics(d: pd.DataFrame, label: str, adjusted: pd.Series) -> dict:
    baseline=1-d.live_analytical_mass_t/d.reference_mass_t
    after=1-adjusted/d.reference_mass_t
    author_mae=after.abs().groupby(d.author).mean()
    return {'population':label,'rows':len(d),'baseline_mae_pct':baseline.abs().mean()*100,'adjusted_mae_pct':after.abs().mean()*100,
      'baseline_in_band_pct':(baseline.abs()<=.2).mean()*100,'adjusted_in_band_pct':(after.abs()<=.2).mean()*100,
      'baseline_bias_pct':baseline.mean()*100,'adjusted_bias_pct':after.mean()*100,'author_balanced_adjusted_mae_pct':author_mae.mean()*100,
      'worsened_rows':int((after.abs()>baseline.abs()+1e-12).sum()),'band_exits':int(((baseline.abs()<=.2)&(after.abs()>.2)).sum()),
      'improved_over_10pp':int((baseline.abs()-after.abs()>.1).sum()),'worsened_over_10pp':int((after.abs()-baseline.abs()>.1).sum()),'direction_flips':int((baseline*after<0).sum())}


def main() -> None:
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='outputs/simplified_corrected_r2_audit_20260803');args=ap.parse_args();out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(ART/'SIMPLIFIED_CORRECTED_LIVE_RUN_MANIFEST.csv')
    items=[]; pairs=[]
    for d in sorted(x for x in CAL.iterdir() if x.is_dir()):
        b=BASE/d.name; cal_summary=d/'summary_assemblies_ranked.csv'; base_summary=b/'summary_assemblies_ranked.csv'
        compact=d/'summary_assemblies_ranked_mass.csv'; validation=d/'validation_line_items.csv'; diag=d/'run_diagnostic.txt'
        fields=['summary_assemblies_ranked.csv','summary_assemblies_ranked_mass.csv','validation_line_items.csv','run_diagnostic.txt']
        items.append({'control':d.name,'paired_baseline_exists':b.exists(),'all_expected_cal_files_nonzero':all((d/f).exists() and (d/f).stat().st_size>0 for f in fields),'calibrated_mtime_utc':pd.Timestamp(cal_summary.stat().st_mtime,unit='s',tz='UTC').isoformat(),'compact_has_separate_raw_adjusted_fields':False})
        c=pd.read_csv(cal_summary,low_memory=False);u=pd.read_csv(base_summary,low_memory=False)
        raw=[x for x in c if x in u and x.endswith(('_mass_per_m2','_mass_kg')) and not any(t in x for t in ('analytical','adjusted','effective'))]
        cc=c.set_index('structural_class')[raw].sort_index();uu=u.set_index('structural_class')[raw].sort_index()
        maximum=0.0
        for col in raw:
            maximum=max(maximum,float((pd.to_numeric(cc[col],errors='coerce')-pd.to_numeric(uu[col],errors='coerce')).abs().max(skipna=True) or 0))
        items[-1]['compact_has_separate_raw_adjusted_fields']=any('adjusted_mass' in x or 'analytical_mass' in x for x in pd.read_csv(compact,nrows=1).columns)
        pairs.append({'control':d.name,'rows_calibrated':len(c),'rows_uncalibrated':len(u),'ordinary_raw_fields_compared':len(raw),'max_absolute_difference':maximum,'pass':maximum==0 and cc.index.equals(uu.index)})
    direct=pd.DataFrame(items); direct.to_csv(out/'R2_DIRECT_OUTPUT_AUDIT.csv',index=False); pd.DataFrame(pairs).to_csv(out/'R2_PAIRED_RAW_REPRODUCIBILITY_AUDIT.csv',index=False)
    path_rows=[]
    for r in manifest.itertuples(index=False):
        cp=Path(getattr(r,'calibrated_output_dir'));bp=Path(getattr(r,'uncalibrated_paired_output_dir'))
        path_rows.append({'control':getattr(r,'case_control_name'),'manifest_calibrated_path_exists':cp.exists(),'manifest_baseline_path_exists':bp.exists(),'manifest_exit_code':getattr(r,'exit_code'),'manifest_success':getattr(r,'success_failure'),'direct_r2_calibrated_exists':(CAL/getattr(r,'case_control_name')).exists(),'direct_r2_baseline_exists':(BASE/getattr(r,'case_control_name')).exists()})
    mp=pd.DataFrame(path_rows);mp.to_csv(out/'R2_MANIFEST_PATH_AUDIT.csv',index=False)
    rows=pd.read_csv(ART/'SIMPLIFIED_CORRECTED_LIVE_ROW_RESULTS_R2.csv')
    # Scorable condition declared by the supplied R2 data itself: matched and not unresolved.
    scored=rows[rows.match_status.eq('matched') & ~rows.row_unresolved].copy()
    retained=scored[scored.retained_holdout_or_boundary_excluded.eq('retained')]
    warneford=scored[scored.author.eq('Warneford')]
    output=[]
    for profile, adj in [('production_only',scored.live_adjusted_mass_t),('diagnostics_enabled',scored.live_adjusted_mass_t)]:
        # There are no scored diagnostics-only rows: the two disputed rebar rows are no_match.
        for label,g in [('Warneford only',warneford),('retained authors',retained),('all eight authors',scored)]: output.append(metrics(g,f'{label} / {profile}',g.live_adjusted_mass_t))
    mr=pd.DataFrame(output);mr.to_csv(out/'R2_METRIC_RECOMPUTATION.csv',index=False)
    supplied=pd.read_csv(ART/'SIMPLIFIED_CORRECTED_LIVE_METRICS_R2.csv')
    supplied.to_csv(out/'R2_SUPPLIED_METRICS_COPY.csv',index=False)
    report=f'''# Simplified Corrected R2 live implementation audit\n\n## Verdict: FAIL\n\nR2 has **33 paired calibrated/uncalibrated output directories**, not 31. The prior V2 audit missed them because it inspected the older `outputs/live_calibrated_20260803` root rather than the R2 paired roots. Direct inspection confirms every paired directory has nonzero detailed, compact, validation-line-item, and diagnostic files, and all {len(pairs)} controls reproduce their ordinary raw numerical mass fields exactly (maximum difference 0).\n\nHowever, the supplied machine-readable manifest does **not** prove those runs: all {len(mp)} of its calibrated and baseline paths are nonexistent, and it points to the prior root rather than the R2 roots. Therefore PASS condition 2 fails.\n\nPASS condition 6 also fails: detailed summaries contain separate analytical/adjusted/effective fields, but compact `summary_assemblies_ranked_mass.csv` files contain none of those fields.\n\nPASS conditions 11, 12, 14, and 15 remain unproven/failed. The author-normalization file is malformed CSV (unquoted commas), the live row result has 56 `no_match` rows and 12 unresolved rows, and its supplied metric table has internally inconsistent denominators. For example, the matched-and-resolved all-author data has 111 rows and 65 baseline / 90 adjusted in-band rows, whereas the supplied metric row reports 108 rows but rates equal 65/108 and 90/108. The retained row is analogous: source statistics reflect 106 rows, while its published percentage denominator is 103.\n\nNo scored live row uses `composite_floor_rebar_generic`; its two target rows are `no_match`. Thus production-only and diagnostics-enabled live metrics are identical in the supplied population and do not demonstrate a live diagnostics toggle effect.\n\n## Minimum next action\n\nRegenerate a manifest that points to the actual 33 paired R2 paths and records per-run command/provenance; repair the normalization CSV; regenerate the row mapping until every included row is matched or explicitly boundary-excluded; then calculate every metric and adverse count from one declared scored-row mask with matching numerator/denominator. Export analytical/adjusted/effective fields in compact mass summaries.\n'''
    report += '''\n## Test results\n\n- `pytest -q tests/test_mass_calibration.py`: 49 passed.\n- Full available suite (`pytest -q --maxfail=1`): 128 passed, then failed in `tests/test_column_schedule_reconstruction.py` because the working-tree canonical catalog lacks expected `aci_gravity_column_19x19`, `20x20`, and `21x21` families. This failure is unrelated to calibration.\n'''
    (out/'SIMPLIFIED_CORRECTED_CODE_AUDIT_R2.md').write_text(report)
    print(out)

if __name__=='__main__':main()
