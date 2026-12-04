#!/usr/bin/env python3
"""Freeze evidence from the completed, uncalibrated Corrected Baseline V2 run.

This deliberately does not manufacture a validation row from a ranked assembly.
It records the completed predictions and proves whether a reference/mapping is
available before an ``industry_calibration.csv`` can be written.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "summaries"
OUT = ROOT / "diagnostics" / "corrected_analytical_baseline_v2" / "baseline_v2_pre_provision_validation"
V2_MANIFEST = ROOT / "diagnostics" / "corrected_analytical_baseline_v2" / "baseline_v2_manifest.json"
HISTORICAL_SCOPE = ROOT / "diagnostics" / "corrected_analytical_baseline_v2" / "historical_population_boundary_only" / "immutable_observation_register.csv"
RUN_DIRS = (
    "hemmati_adohi_mt", "pierobon_rc", "pierobon_hybrid_fireproofing", "pierobon_hybrid_charring",
    "dodoo_clt_synergy_provisional", "alnajjar_modular_clt_provisional", "iqbal_concrete",
    "iqbal_hybrid_4p5", "iqbal_hybrid_3p0", "gu_iuc_timber_provisional", "liang_mass_timber_provisional",
    "liang_concrete_provisional", "robertson_concrete_provisional", "robertson_timber_provisional",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v2 = json.loads(V2_MANIFEST.read_text())
    files: list[dict[str, object]] = []
    selected: list[dict[str, object]] = []
    calibration_issues: list[str] = []
    for name in RUN_DIRS:
        directory = SOURCE / name
        for filename in ("validation_line_items.csv", "summary_assemblies_ranked_mass.csv",
                         "summary_assemblies_ranked_mass_calibration_detail.csv", "run.log"):
            path = directory / filename
            if not path.exists():
                raise FileNotFoundError(path)
            files.append({"run_directory": name, "path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                          "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()})
        detail = pd.read_csv(directory / "summary_assemblies_ranked_mass_calibration_detail.csv")
        bad = detail[(pd.to_numeric(detail["calibration_factor"], errors="coerce") != 1.0)
                     | detail["calibration_version"].fillna("").astype(str).ne("none")]
        if not bad.empty:
            calibration_issues.append(f"{name}: {len(bad)} non-unity or versioned calibration rows")
        mass = pd.read_csv(directory / "summary_assemblies_ranked_mass.csv", low_memory=False)
        winner = mass[mass["rank"].eq(1)]
        if len(winner) != 1:
            raise ValueError(f"{name}: expected exactly one rank-1 assembly, found {len(winner)}")
        row = winner.iloc[0]
        selected.append({
            "run_directory": name, "case_id": row.get("case_id"), "rank": row.get("rank"),
            "structural_class": row.get("structural_class"), "floor_family": row.get("floor_family"),
            "floor_variant": row.get("floor_variant"), "total_material_mass_kg": row.get("total_material_mass_kg"),
            "normalization_area_m2": row.get("normalization_area_m2"),
            "source_prediction_file": str((directory / "summary_assemblies_ranked_mass.csv").relative_to(ROOT)),
        })
    if calibration_issues:
        raise ValueError("; ".join(calibration_issues))
    pd.DataFrame(files).to_csv(OUT / "completed_run_file_inventory.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT / "unmapped_current_predictions.csv", index=False)

    historical = pd.read_csv(HISTORICAL_SCOPE, low_memory=False)
    quarantined = historical[historical["reference_quantity"].isna()]
    pd.DataFrame({
        "run_directory": list(RUN_DIRS),
        "mapping_status": "not safely mappable",
        "reason": "Completed output has no immutable observation_id or reference quantity; historical case-level records are quarantined and are not a row-level crosswalk.",
    }).to_csv(OUT / "unmapped_completed_run_cases.csv", index=False)
    (OUT / "VALIDATION_READINESS.md").write_text(
        "# Baseline V2 — corrected analytical model, pre-provision\n\n"
        "## Result\n\n"
        "The completed run is frozen here as an uncalibrated prediction evidence set. "
        "`industry_calibration.csv` was **not** created: no output record contains a stable observation ID and the "
        "only matching historical records are case-level quarantined records with no numeric reference/prediction crosswalk. "
        "Joining by output rank, spreadsheet row, or case name would violate the frozen comparison boundary.\n\n"
        f"- Frozen V2 commit: `{v2['git']['commit']}`\n"
        f"- Frozen timestamp: `{v2['frozen_at_utc']}`\n"
        f"- Completed run directories: {len(RUN_DIRS)}\n"
        "- Calibration check: every detail row has factor `1.0` and version `none`.\n"
        f"- Historical quarantined records inspected: {len(quarantined)}.\n\n"
        "The exact current predictions are retained in `unmapped_current_predictions.csv`; they are not validation observations. "
        "Metrics A–D, old-vs-V2 deltas, and residual rankings are therefore not statistically defined for this run.\n"
    )
    (OUT / "completed_run_manifest.json").write_text(json.dumps({
        "milestone_name": "Baseline V2 — corrected analytical model, pre-provision",
        "frozen_v2_manifest": str(V2_MANIFEST.relative_to(ROOT)),
        "frozen_v2_commit": v2["git"]["commit"],
        "frozen_v2_timestamp": v2["frozen_at_utc"],
        "completed_run_directories": list(RUN_DIRS),
        "calibration": {"fitted_calibration_applied": False, "evidence": "all detail rows factor=1.0, version=none"},
        "industry_calibration_created": False,
        "blocker": "No immutable observation-level reference-to-current-prediction crosswalk in completed run artifacts.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
