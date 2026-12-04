"""Reconstruct V5.1 run status from the actual manual outputs and logs.

RAW_RUN_MANIFEST.json covers only the 44 cases completed before the run was
interrupted; the remainder were run manually.  No case is rerun here: status,
hashes and completion are read back from the produced files.
"""
from __future__ import annotations
import hashlib, json, re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1"
RUNS = V51 / "raw_runs"
DEST = ROOT / "outputs/validation_v5_1_workbook/RECONSTRUCTED_RUN_MANIFEST.json"
DONE = "[run_edca] Done."
SUMMARY = "summary_assemblies_ranked_mass.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    freeze = json.loads((V51 / "PRE_RUN_FREEZE.json").read_text())
    frozen_cases = [c["case"] for c in freeze["cases"]]
    recorded = {c["case"]: c for c in json.loads((V51 / "RAW_RUN_MANIFEST.json").read_text())["cases"]}

    cases, disagreements = [], []
    for case in frozen_cases:
        directory, log = RUNS / case, RUNS / f"{case}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        summary = directory / SUMMARY
        ranked = directory / "summary_assemblies_ranked.csv"
        eligible = re.search(r"\[assembly\] eligible assemblies: (\d+)", text)
        generated = re.search(r"\[assembly\] candidate assemblies generated: (\d+)", text)
        entry = {
            "case": case,
            "control_file": next(c["control_file"] for c in freeze["cases"] if c["case"] == case),
            "status_source": "recorded_manifest" if case in recorded else "reconstructed_from_outputs",
            "log": str(log.relative_to(ROOT)) if log.exists() else None,
            "log_sha256": sha(log) if log.exists() else None,
            "run_edca_done": DONE in text,
            "candidate_assemblies_generated": int(generated[1]) if generated else None,
            "eligible_assemblies": int(eligible[1]) if eligible else None,
            "summary_exists": summary.exists(),
            "summary_sha256": sha(summary) if summary.exists() else None,
            "summary_ranked_exists": ranked.exists(),
            "summary_ranked_sha256": sha(ranked) if ranked.exists() else None,
            "output_file_count": sum(1 for _ in directory.rglob("*") if _.is_file()) if directory.is_dir() else 0,
        }
        # Completed execution; a case with zero eligible assemblies is explicit
        # analytical coverage, never a zero mass.
        entry["exit_status"] = 0 if entry["run_edca_done"] else 1
        entry["run_class"] = (
            "execution_failure" if not entry["run_edca_done"]
            else "completed_with_ranked_assemblies" if entry["summary_exists"]
            else "completed_coverage_only_no_eligible_assembly"
        )
        prior = recorded.get(case)
        if prior:
            for key in ("exit_status", "summary_exists", "summary_sha256"):
                if prior.get(key) != entry.get(key):
                    disagreements.append({"case": case, "field": key, "recorded": prior.get(key), "reconstructed": entry.get(key)})
        cases.append(entry)

    manifest = {
        "revision": "V5.1 raw analytical",
        "reconstructed_utc": datetime.now(timezone.utc).isoformat(),
        "basis": "Actual raw_runs outputs and logs; the partial RAW_RUN_MANIFEST.json is corroborating evidence only.",
        "reran_any_case": False,
        "calibration_requested": False,
        "freeze_sha256": json.loads((V51 / "RAW_RUN_MANIFEST.json").read_text())["freeze_sha256"],
        "frozen_case_count": len(frozen_cases),
        "recorded_manifest_case_count": len(recorded),
        "completed": sum(c["run_edca_done"] for c in cases),
        "with_ranked_assemblies": sum(c["summary_exists"] for c in cases),
        "coverage_only": sum(c["run_class"] == "completed_coverage_only_no_eligible_assembly" for c in cases),
        "execution_failures": sum(c["run_class"] == "execution_failure" for c in cases),
        "recorded_vs_reconstructed_disagreements": disagreements,
        "cases": cases,
        "complete": all(c["run_edca_done"] for c in cases),
    }
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
