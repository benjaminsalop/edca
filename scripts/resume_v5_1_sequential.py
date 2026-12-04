"""Resource-limited restart. Original frozen runner/specification are immutable.

One lightweight stdlib supervisor waits for one analytical Python child. No
parallel executor, multiprocessing, workers, workbook calculations or tests.
"""
from __future__ import annotations
import csv
import gc
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/validation_v5_1'
RUNS=OUT/'raw_runs'
ENV={k:'2' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')}
ENV['MAKEFLAGS']='-j1'
CHILD=None


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def save(p,value):
    temporary=p.with_suffix(p.suffix+'.pending')
    with temporary.open('w') as f:
        json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,p)
def verify_csv(p,require_header=False):
    with p.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.reader(f);header=next(reader,None)
        if require_header and not header: raise ValueError('Required CSV has no header: '+str(p))
        count=0
        for row in reader:
            if row and header and len(row)!=len(header): raise ValueError('Malformed CSV row: '+str(p))
            count+=1
    return count


def analytical_verification(target,log):
    text=log.read_text(errors='replace')
    empty_coverage=('[run_edca] Done.' in text and re.search(r'^\s*eligible assemblies: 0\s*$',text,re.M) is not None
                    and (target/'run_diagnostic.txt').exists())
    result={'explicit_coverage_only':empty_coverage}
    for name in ('summary_assemblies_ranked.csv','summary_assemblies_ranked_mass.csv'):
        p=target/name
        if not p.exists():
            if empty_coverage: result[name]='absent: completed zero-eligible coverage';continue
            raise ValueError('Expected analytical output missing: '+name)
        result[name]=verify_csv(p,not empty_coverage)
    if empty_coverage:
        result['reason']='Completed run explicitly reports zero eligible assemblies; empty export is missing analytical coverage, never a zero prediction'
    return result


def freeze_check():
    p=OUT/'PRE_RUN_FREEZE.json';freeze=json.loads(p.read_text())
    if len(freeze['cases'])!=134 or len(freeze['sha256'])!=169:
        raise ValueError('Unexpected original freeze scope')
    mismatches=[name for name,h in freeze['sha256'].items() if sha(ROOT/name)!=h]
    mismatches += [c['control_file'] for c in freeze['cases'] if sha(ROOT/c['control_file'])!=c['control_sha256']]
    if mismatches: raise ValueError('Original freeze mismatch: '+repr(mismatches))
    return freeze,sha(p)


def verify_checkpoint(c,freeze_hash):
    p=RUNS/f"{c['case']}.manifest.json"
    if not p.exists(): return None,'no completion checkpoint'
    r=json.loads(p.read_text())
    if r.get('freeze_sha256')!=freeze_hash: raise ValueError('Checkpoint freeze mismatch: '+c['case'])
    if r.get('exit_status')!=0: return None,'prior nonzero exit '+str(r.get('exit_status'))
    if r.get('control_file')!=c['control_file']: raise ValueError('Checkpoint control mismatch: '+c['case'])
    for name,h in r['outputs_sha256'].items():
        if not (ROOT/name).exists() or sha(ROOT/name)!=h: raise ValueError('Checkpoint output corruption: '+name)
        verify_csv(ROOT/name)
    if sha(ROOT/r['log'])!=r['log_sha256']: raise ValueError('Log changed: '+c['case'])
    summary=RUNS/c['case']/'summary_assemblies_ranked_mass.csv'
    if r['summary_exists']:
        if sha(summary)!=r['summary_sha256']: raise ValueError('Summary changed: '+c['case'])
    r={**r,'output_verification':analytical_verification(RUNS/c['case'],ROOT/r['log'])}
    return r,None


def audit():
    freeze,h=freeze_check();reused=[];pending=[]
    for c in freeze['cases']:
        r,reason=verify_checkpoint(c,h)
        if r: reused.append(c['case'])
        else: pending.append(dict(case=c['case'],reason=reason,partial_directory=(RUNS/c['case']).exists()))
    report=dict(checked_utc=now(),freeze_sha256=h,freeze_files_verified=169,controls_verified=134,
                reused_cases=reused,incomplete_or_failed=pending,resource_environment=ENV,
                strategy='strict sequential subprocess.run/wait; at most one heavy analytical Python child',
                restart_runner_sha256=sha(Path(__file__)))
    save(OUT/'RESTART_CHECKPOINT_AUDIT.json',report)
    print(json.dumps({'valid_completed_reused':len(reused),'incomplete_or_failed':len(pending),'freeze_sha256':h}),flush=True)
    return freeze,h,report


def stop(signum,frame):
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try: CHILD.wait(timeout=15)
        except subprocess.TimeoutExpired: CHILD.kill();CHILD.wait()
    raise SystemExit(128+signum)


def main():
    global CHILD
    for k,v in ENV.items():
        if os.environ.get(k)!=v: raise RuntimeError(f'Resource environment must be set before launch: {k}={v}')
    freeze,h,report=audit()
    if '--audit-only' in sys.argv: return 0
    # Lock prevents accidental second restart supervisors. A leftover lock is
    # deliberately not removed automatically: first inspect its exact PID.
    lock=OUT/'SEQUENTIAL_RUN_LOCK'
    lock.mkdir()
    save(lock/'owner.json',dict(pid=os.getpid(),started_utc=now(),runner=str(Path(__file__).resolve())))
    for s in (signal.SIGTERM,signal.SIGINT): signal.signal(s,stop)
    manifest_path=OUT/'RAW_RUN_MANIFEST.json'
    records=[]; rerun=[]
    original_reused=report['reused_cases']
    try:
        for c in freeze['cases']:
            prior,reason=verify_checkpoint(c,h)
            if prior:
                records.append(prior)
                continue
            case=c['case'];target=RUNS/case
            # Preserve every interrupted/failed attempt; no deletion, overwrite
            # or promotion based only on the existence of an output CSV.
            old_paths=[target,RUNS/f'{case}.log',RUNS/f'{case}.manifest.json']
            present=[p for p in old_paths if p.exists()]
            if present:
                archive=OUT/'interrupted_attempts'/f"{case}_{time.time_ns()}"
                archive.mkdir(parents=True)
                for p in present: p.rename(archive/p.name)
            command=[sys.executable,'edca_code/scripts/run_edca.py','--control',c['control_file'],'--systems',
                     *[f'inputs/canonical/{part}_variants.parquet' for part in ('floor','beam','column','lateral')],
                     '--materials','inputs/canonical/materials.csv','--occupancies','inputs/canonical/occupancies.csv',
                     '--no-sweep','--summary-only','--out',str(target.relative_to(ROOT))]
            if case.startswith('hart_'): command+=['--floor-material-family','timber' if case.endswith('_timber') else 'concrete']
            elif case.startswith(('belizario_','bahrami_rc','iqbal_concrete','liang_concrete','mutlu_rc','robertson_concrete')):
                command+=['--floor-material-family','concrete']
            started=now();start=time.monotonic();log=RUNS/f'{case}.log'
            save(OUT/'SEQUENTIAL_PROGRESS.json',dict(case=case,state='running',started_utc=started,
                 completed_this_pass=len(rerun),reused=len(original_reused),maximum_heavy_python_concurrency=1))
            print(json.dumps({'starting_case':case,'completed_this_pass':len(rerun),'reused':len(original_reused)}),flush=True)
            with log.open('w') as handle:
                CHILD=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                    env={**os.environ,**ENV,'PYTHONPATH':str(ROOT),'MPLCONFIGDIR':'/tmp/edca-mpl-cache'})
                pid=CHILD.pid;exit_status=CHILD.wait()
            CHILD=None
            summary=target/'summary_assemblies_ranked_mass.csv';verification={};failures=[]
            if exit_status==0:
                try:
                    verification=analytical_verification(target,log)
                except (OSError,ValueError,csv.Error) as error: failures.append(str(error))
            else: failures.append('Analytical process exit '+str(exit_status))
            hashes={str(p.relative_to(ROOT)):sha(p) for p in target.rglob('*.csv')}
            r=dict(case=case,control_file=c['control_file'],command=command,started_utc=started,ended_utc=now(),
                   elapsed_seconds=round(time.monotonic()-start,2),exit_status=exit_status,
                   summary_exists=summary.exists(),summary_sha256=sha(summary) if summary.exists() else None,
                   log=str(log.relative_to(ROOT)),log_sha256=sha(log),outputs_sha256=hashes,freeze_sha256=h,
                   calibration_requested=False,output_verification=verification,verification_failures=failures,
                   restart_sequential=True,resource_environment=ENV,analytical_pid=pid,
                   restart_runner_sha256=sha(Path(__file__)))
            save(RUNS/f'{case}.manifest.json',r)
            records.append(r);rerun.append(case)
            save(manifest_path,dict(revision='V5.1 raw analytical',freeze_sha256=h,cases=records,
                 calibration_requested=False,complete=False,checkpoint_utc=now(),reused_after_restart=original_reused,
                 run_after_restart=rerun,maximum_heavy_python_concurrency=1,case_runs_sequential=True,
                 tests_or_workbook_overlapped=False))
            print(json.dumps({'completed_case':case,'exit_status':exit_status,'verification_failures':failures,
                              'elapsed_seconds':r['elapsed_seconds']}),flush=True)
            del hashes,r,verification
            gc.collect()
        save(manifest_path,dict(revision='V5.1 raw analytical',freeze_sha256=h,cases=records,calibration_requested=False,
             complete=True,completed_utc=now(),reused_after_restart=original_reused,run_after_restart=rerun,
             maximum_heavy_python_concurrency=1,case_runs_sequential=True,tests_or_workbook_overlapped=False))
        save(OUT/'SEQUENTIAL_PROGRESS.json',dict(state='finished',completed_utc=now(),cases=len(records),
             reused=len(original_reused),actually_run=len(rerun),maximum_heavy_python_concurrency=1))
        return 0 if all(r['exit_status']==0 and not r.get('verification_failures') for r in records) else 2
    finally:
        if CHILD is None or CHILD.poll() is not None:
            (lock/'owner.json').unlink();lock.rmdir()


if __name__=='__main__': raise SystemExit(main())
