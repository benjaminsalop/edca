"""Final bounded provenance scan; no metrics or residual-driven decisions."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/validation_v5_1"


def run(command):
    try:
        p=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=30)
        return dict(command=command,exit_status=p.returncode,stdout=p.stdout,stderr=p.stderr)
    except subprocess.TimeoutExpired as e:
        return dict(command=command,exit_status="timeout_30s",stdout=str(e.stdout or ""),stderr=str(e.stderr or ""))


def main():
    commands=[
        ["git","log","-100","--format=%H %ad %s","--date=iso"],
        ["rg","-n","-i",r"\b(validation|residual|MAE|APE|reference|Warneford|Hafez|Hawkins|Kumar|UCSB)\b",
         "edca_code/scripts/run_edca.py","edca_code/scripts/code_checks",
         "edca_code/scripts/core/assembly_summary.py","edca_code/scripts/core/variant_selector.py",
         "edca_code/scripts/early_design_assumptions","--glob","*.py"],
    ]
    commits=["3c4f411","bd3bf56","3ec0115","ef043e4","692f2de","c3b6002","7ce1814","944588c",
             "833df5d","31b2ea8","36f291c","67a3f03","fb0a15d","a186bb7"]
    for commit in commits:
        commands.append(["git","show","--format=fuller",commit,"--","edca_code/scripts/run_edca.py",
                         "edca_code/scripts/code_checks","edca_code/scripts/core/assembly_summary.py"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        evidence=list(pool.map(run,commands))
    record=dict(scope="100 HEAD history entries; targeted production keyword scan; 14 selected causality diffs; prior all-ref generator and 18-catalogue audit retained",
                evidence=evidence,
                archived_catalogue_audit_sha256=hashlib.sha256((OUT/"rc_beam_independence/catalogue_provenance_search.json").read_bytes()).hexdigest(),
                prior_generator_history_sha256=hashlib.sha256((OUT/"rc_beam_independence/git_provenance_evidence.json").read_bytes()).hexdigest())
    (OUT/"FINAL_LEAKAGE_SCAN_EVIDENCE.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"commands":len(evidence),"timeouts":sum(e["exit_status"]=="timeout_30s" for e in evidence)}))


if __name__=="__main__":main()
