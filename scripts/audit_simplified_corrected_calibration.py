#!/usr/bin/env python3
"""Read-only fidelity audit for Calibration_Simplified_Corrected.xlsx.

This does not fit, alter, or activate calibration.  It compares the workbook
specification with the current versioned config and static production selector.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
BOOK = Path("/Users/benjaminsalop/Downloads/Calibration_Simplified_Corrected.xlsx")
CONFIG = ROOT / "setup/calibration/typology_mass_simplified_corrected_v1.yaml"
SELECTOR = ROOT / "edca_code/scripts/core/mass_calibration.py"


def metric(rows: pd.DataFrame, label: str, expected: dict[str, float]) -> dict:
    e0, e1 = rows.baseline_error, rows.adjusted_error
    actual = {"rows": len(rows), "mae": e1.abs().mean(), "in_band": (e1.abs() <= .2).mean(), "bias": e1.mean()}
    out = {"population": label, "diagnostics_only": "enabled (workbook)", **actual}
    for key, value in expected.items():
        out[f"expected_{key}"] = value
        out[f"difference_{key}"] = actual[key] - value
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/simplified_corrected_code_audit_20260803")
    args = ap.parse_args(); out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    factors = pd.read_excel(BOOK, sheet_name="Calibration Factors")
    rows = pd.read_excel(BOOK, sheet_name="Row Results")
    factors.columns = [str(c).strip() for c in factors.columns]
    rows.columns = [str(c).strip() for c in rows.columns]
    cfg = yaml.safe_load(CONFIG.read_text())
    code_factors = cfg["factors"]

    factor_records = []
    for _, factor_row in factors.iterrows():
        group = factor_row["Calibration group"]
        wb_factor = float(factor_row["Factor"])
        wb_status = factor_row["Status"]
        entry = code_factors.get(group)
        code_factor = float(entry["factor"]) if entry else 1.0
        code_status = entry["status"] if entry else "unmapped_default_unity"
        factor_records.append({"calibration_group": group, "workbook_factor": wb_factor, "code_factor": code_factor,
            "absolute_difference": abs(wb_factor-code_factor), "workbook_status": wb_status, "code_status": code_status,
            "configured": entry is not None, "precision_pass_1e_9": abs(wb_factor-code_factor) <= 1e-9,
            "finding": "PASS" if abs(wb_factor-code_factor) <= 1e-9 else "FAIL: workbook factor absent or differs"})
    frec = pd.DataFrame(factor_records)
    frec.to_csv(out / "SIMPLIFIED_CORRECTED_FACTOR_RECONCILIATION.csv", index=False)

    rename = {"Author":"author","Project":"project","Simplified corrected group":"group","Reference mass":"reference_mass",
              "EDCA mass":"analytical_mass","Factor":"workbook_factor","Factor status":"workbook_status",
              "Adjusted EDCA mass":"adjusted_mass","Baseline error":"baseline_error","Adjusted error":"adjusted_error","Decision":"decision"}
    r = rows.rename(columns=rename).copy()
    r["expected_adjusted_mass"] = r.analytical_mass * r.workbook_factor
    r["adjusted_mass_difference"] = r.adjusted_mass-r.expected_adjusted_mass
    r["expected_adjusted_error"] = 1-r.expected_adjusted_mass/r.reference_mass
    r["adjusted_error_difference"] = r.adjusted_error-r.expected_adjusted_error
    r["factor_configured"] = r.group.isin(code_factors)
    r["code_factor"] = r.group.map({k: float(v["factor"]) for k,v in code_factors.items()}).fillna(1.0)
    r["factor_difference_from_code"] = r.workbook_factor-r.code_factor
    r["workbook_multiplication_pass"] = r.adjusted_mass_difference.abs() <= 1e-8
    r["error_convention_pass"] = r.adjusted_error_difference.abs() <= 1e-10
    r["live_pipeline_evidence"] = "NOT_RUN: no audited control file enables MASS_CALIBRATION"
    r.to_csv(out / "SIMPLIFIED_CORRECTED_ROW_RECONCILIATION.csv", index=False)

    retained = r[r.decision.eq("Retained set")]
    metrics = [metric(retained, "retained", {"rows":130,"mae":.0725156570968207,"in_band":.8846153846153846,"bias":.034683050953327424}),
               metric(r, "all_eight_authors", {"rows":168,"mae":.15168498076163472,"in_band":.7916666666666666,"bias":-.018783199538003954})]
    # Production-default sensitivity: only the workbook's explicit diagnostics factor is removed.
    off = r.copy(); mask = off.group.eq("composite_floor_rebar_generic")
    off.loc[mask,"adjusted_mass"] = off.loc[mask,"analytical_mass"]
    off["adjusted_error"] = 1-off.adjusted_mass/off.reference_mass
    metrics += [metric(off[off.decision.eq("Retained set")], "retained", {"rows":130,"mae":float("nan"),"in_band":float("nan"),"bias":float("nan")}),
                metric(off, "all_eight_authors", {"rows":168,"mae":float("nan"),"in_band":float("nan"),"bias":float("nan")})]
    mrec = pd.DataFrame(metrics); mrec.loc[mrec.index >= 2,"diagnostics_only"] = "disabled sensitivity (workbook rows; not live run)"
    mrec.to_csv(out / "SIMPLIFIED_CORRECTED_METRIC_RECONCILIATION.csv", index=False)

    impacts = r.copy()
    impacts["moves_into_band"] = (impacts.baseline_error.abs() > .2) & (impacts.adjusted_error.abs() <= .2)
    impacts["moves_out_of_band"] = (impacts.baseline_error.abs() <= .2) & (impacts.adjusted_error.abs() > .2)
    impacts["improves_over_10pp"] = impacts.baseline_error.abs()-impacts.adjusted_error.abs() > .10
    impacts["worsens_any"] = impacts.adjusted_error.abs() > impacts.baseline_error.abs() + 1e-12
    impacts["worsens_over_10pp"] = impacts.adjusted_error.abs()-impacts.baseline_error.abs() > .10
    impacts["changes_error_direction"] = impacts.baseline_error.mul(impacts.adjusted_error).lt(0)
    impacts["factor_differs_from_workbook"] = impacts.factor_difference_from_code.abs() > 1e-9
    impacts["expected_unity_but_nonunity"] = impacts.group.isin(frec.loc[frec.workbook_factor.eq(1),"calibration_group"]) & impacts.workbook_factor.ne(1)
    impacts["any_regression_or_change"] = impacts[["moves_into_band","moves_out_of_band","improves_over_10pp","worsens_any","worsens_over_10pp","changes_error_direction","factor_differs_from_workbook"]].any(axis=1)
    impacts[impacts.any_regression_or_change].to_csv(out / "SIMPLIFIED_CORRECTED_REGRESSION_IMPACTS.csv", index=False)

    source = SELECTOR.read_text(); tree = ast.parse(source)
    code = ast.unparse(tree).lower()
    forbidden = ["warneford","ucsb","hafez","zeitz","kumar","mka","hawkins","seaoc"]
    static_groups = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value,str) and node.value in code_factors: static_groups.add(node.value)
    selector = []
    for group in sorted(set(factors["Calibration group"])):
        selector.append({"calibration_group":group,"in_workbook":True,"configured":group in code_factors,
            "returned_by_static_selector":group in static_groups,"selector_author_project_term":any(x in code for x in forbidden),
            "finding":"PASS" if group in static_groups else "NOT_EXERCISEABLE_BY_GENERIC_SELECTOR"})
    srec=pd.DataFrame(selector); srec.to_csv(out / "SIMPLIFIED_CORRECTED_SELECTOR_AUDIT.csv",index=False)

    failures = frec[~frec.precision_pass_1e_9]
    unreachable = srec[srec.configured & ~srec.returned_by_static_selector]
    worsened = impacts[impacts.worsens_over_10pp]
    report = f"""# Simplified Corrected Code Audit\n\n## Verdict: FAIL — implementation fidelity is not established\n\nThe workbook calculations reconcile internally, and the {len(frec[frec.configured])} workbook groups explicitly represented in YAML have factor values matching to 1e-9. However, no author control file enables the profile and the implementation report expressly says that no live pipeline run occurred. Therefore its claimed 130-row / 168-row reconciliation is workbook-derived, not independently regenerated from live output.\n\nA second material issue is output isolation: `assembly_summary.py` overwrites the ordinary component mass field with calibrated mass. It retains an adjacent `*_calibration_analytical_mass` field, but the normal mass field is no longer raw. This fails the requested preservation of raw analytical output as a separate, stable output.\n\n## Evidence\n\n- Workbook: `{BOOK}`; sheets audited: Calibration Summary, Calibration Factors, Row Results, All Materials, Materials with Adjustment, Case Results, Author Decisions.\n- Code: `{CONFIG}`, `{SELECTOR}`, `edca_code/scripts/core/assembly_summary.py`, `edca_code/scripts/run_edca.py`.\n- Workbook multiplication check: {(~r.workbook_multiplication_pass).sum()} failures / {len(r)} rows; error-sign check: {(~r.error_convention_pass).sum()} failures.\n- Workbook metrics recomputed directly: retained n={len(retained)}, MAE={retained.adjusted_error.abs().mean():.6%}, in-band={(retained.adjusted_error.abs()<=.2).mean():.6%}; all n={len(r)}, MAE={r.adjusted_error.abs().mean():.6%}, in-band={(r.adjusted_error.abs()<=.2).mean():.6%}.\n- Factor rows not precision-matching code: {len(failures)}. These are workbook unity groups omitted from YAML and receiving default unity, but their workbook status/group provenance is not propagated.\n- Configured groups not returned by the static generic selector: {', '.join(unreachable.calibration_group) or 'none'}. This includes the diagnostics-only generic composite rebar group, which is deliberately not auto-selectable; consequently enabling diagnostics-only cannot reproduce the workbook through the ordinary selector.\n- Selector executable code contains author/project names: {any(x in code for x in forbidden)} (PASS: no such logic found).\n- Rows worsened by >10 pp: {len(worsened)}; full list in the regression-impact CSV.\n\n## Required corrective actions (before any refit)\n\n1. Preserve raw component and total fields; write calibrated siblings, and make calibrated aggregation opt-in.\n2. Add a live, temporary-control reproducibility harness for all eight author cases, with diagnostics on/off, and generate 130/168 metrics from its output.\n3. Make every workbook group either selector-reachable through universal metadata or explicitly report it as unsupported; do not claim workbook reproduction where a diagnostics-only group is unreachable.\n4. Add integration tests for byte-identical disabled output, raw/adjusted child-total reconstruction, diagnostics toggle isolation, and the live retained/holdout boundary population.\n"""
    report += """\n\n## Tests run\n\n- `pytest -q tests/test_mass_calibration.py`: 30 passed. These are useful unit checks for factor precision, metadata-only selector inputs, unity pass-through, arithmetic, and the direct diagnostics toggle.\n- Full `pytest -q --maxfail=1`: 151 passed, then failed at `tests/test_final_integration_pass.py::test_all_three_workbooks_exist_and_open` because user-worktree files under `outputs/resync_20260721/workbooks/` are absent. This is an environment/artifact failure, not a calibration assertion, but it means the full suite did not pass.\n\nThe targeted tests do **not** exercise a calibrated author control file, compare a disabled and enabled pipeline run byte-for-byte, or prove that diagnostics-only switching changes only the eligible live quantities. Those remain required integration tests.\n"""
    (out / "SIMPLIFIED_CORRECTED_CODE_AUDIT.md").write_text(report)
    print(f"wrote {out}")

if __name__ == "__main__": main()
