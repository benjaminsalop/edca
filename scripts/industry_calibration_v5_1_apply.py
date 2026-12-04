"""Apply the frozen V5.1 industry-calibration scheme exactly once."""
from __future__ import annotations

import csv, hashlib, json, statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs/validation_v5_1_workbook"
OUT = ROOT / "outputs/industry_calibration_v5_1"
PREREG = json.loads((OUT / "_prereg_frozen.json").read_text())

HEAD = PatternFill("solid", fgColor="1F3864")
HEADFONT = Font(color="FFFFFF", bold=True, size=11)
TITLE = Font(bold=True, size=14, color="1F3864")
NOTE = PatternFill("solid", fgColor="FFF2CC")
STRONG = PatternFill("solid", fgColor="E2EFDA")
HISTF = PatternFill("solid", fgColor="FCE4D6")
PCT, NUM = "0.0%", "#,##0.000"

A_PRIORI = {x["paper"]: x["reason"] for x in PREREG["paper_selection"]["a_priori_exclusions"]}
STEEL_FRAME = {"primary_beam_steel_mass_kg", "secondary_beam_steel_mass_kg",
               "column_steel_mass_kg", "total_structural_steel_mass_kg"}


def fields(row: dict[str, str]) -> list[str]:
    return [f for f in row["output_fields"].split("+") if f]


_ASM: dict[str, dict[str, dict[str, str]]] = {}


def assembly(row: dict[str, str]) -> dict[str, str]:
    """The selected assembly, so 'boundary includes RC beam quantity' can be
    evaluated literally rather than by field-name proxy."""
    path = row["output_file"]
    if path not in _ASM:
        with (ROOT / path).open(newline="", encoding="utf-8-sig") as handle:
            _ASM[path] = {str(r["assembly_id"]): r for r in csv.DictReader(handle)}
    return _ASM[path].get(str(row["assembly_id"]), {})


def _positive(row: dict[str, str], name: str) -> bool:
    try:
        return float(row.get(name) or 0) > 0
    except ValueError:
        return False


def out_of_scope(row: dict[str, str]) -> str:
    f = fields(row)
    material = row["material"]
    named_beam = any(x.startswith(("primary_beam", "secondary_beam")) for x in f)
    # A whole-frame total literally contains the RC beam quantity whenever the
    # selected assembly has concrete beams; SCOPE-01(a) covers it either way.
    total_beam = False
    if any(x.startswith("total_") for x in f) and material in ("Concrete", "Rebar"):
        a = assembly(row)
        stem = "concrete" if material == "Concrete" else "rebar"
        total_beam = any(_positive(a, f"{p}_{stem}_mass_kg") for p in ("primary_beam", "secondary_beam"))
    if (named_beam or total_beam) and material in ("Concrete", "Rebar"):
        return ("SCOPE-01(a) RC beam concrete/reinforcement — unresolved analytical limitation (IC-06)"
                + ("" if named_beam else "; boundary is a whole-frame total containing RC beam quantity"))
    if material == "Rebar" and any(x.startswith("column_") for x in f):
        return "SCOPE-01(b) RC column reinforcement — no transferable provision (IC-05)"
    return ""


def adjust(row: dict[str, str]) -> tuple[float, list[str], str]:
    q = float(row["prediction_t"])
    f, applied, steps = fields(row), [], []
    area = float(row["normalization_area_m2"] or 0)
    if any(x.endswith("rebar_mass_kg") for x in f):
        steps.append(f"IC-01 x1.05 ({q:.4f} -> {q * 1.05:.4f} t)")
        q *= 1.05
        applied.append("IC-01")
    if any(x in STEEL_FRAME for x in f):
        steps.append(f"IC-02 x1.10 ({q:.4f} -> {q * 1.10:.4f} t)")
        q *= 1.10
        applied.append("IC-02")
    if "floor_rebar_mass_kg" in f and row["physical_tuple"].startswith("composite") and area:
        add = 2.22 * area / 1000.0
        steps.append(f"IC-03 +2.22 kg/m2 x {area:.0f} m2 = +{add:.4f} t")
        q += add
        applied.append("IC-03")
    if any(x.endswith("pt_mass_kg") for x in f):
        steps.append(f"IC-04 x1.05 ({q:.4f} -> {q * 1.05:.4f} t)")
        q *= 1.05
        applied.append("IC-04")
    return q, applied, "; ".join(steps) or "unity — no provision applies"


def stats(values: list[dict[str, Any]], key: str = "ape") -> dict[str, Any]:
    if not values:
        return dict(n=0, cases=0, mdape=None, mean_ape=None, bias=None, p90=None, max=None,
                    within_10=None, within_20=None, within_30=None)
    ape = sorted(v[key] for v in values)
    signed = [v["signed" if key == "ape" else "raw_signed"] for v in values]
    return dict(
        n=len(values), cases=len({v["case_id"] for v in values}),
        mdape=statistics.median(ape), mean_ape=statistics.fmean(ape),
        bias=statistics.fmean(signed), p90=ape[min(len(ape) - 1, round(0.9 * (len(ape) - 1)))],
        max=ape[-1],
        within_10=statistics.fmean(a <= 0.10 for a in ape),
        within_20=statistics.fmean(a <= 0.20 for a in ape),
        within_30=statistics.fmean(a <= 0.30 for a in ape),
    )


def main() -> None:
    raw_rows = [r for r in csv.DictReader((RAW / "V5_1_validation_comparisons_corrected.csv").open(encoding="utf-8-sig"))
                if r["status"] == "comparable"]
    results = []
    for row in raw_rows:
        reference = float(row["reference_t"])
        raw_q = float(row["prediction_t"])
        scope = out_of_scope(row)
        adjusted, applied, derivation = adjust(row)
        results.append(dict(
            observation_id=row["observation_id"], source=row["source"], project=row["project"],
            case_id=row["case_id"], component=row["component"], component_class=row["component_class"],
            material=row["material"], structural_system=row["structural_system"],
            physical_tuple=row["physical_tuple"], output_fields=row["output_fields"],
            normalization_area_m2=row["normalization_area_m2"], assembly_id=row["assembly_id"],
            rank=row["rank"], output_file=row["output_file"], reference_t=reference,
            raw_prediction_t=raw_q, adjusted_prediction_t=adjusted,
            adjustments_applied="+".join(applied) or "none", adjustment_derivation=derivation,
            raw_signed=(raw_q - reference) / reference, raw_ape=abs((raw_q - reference) / reference),
            signed=(adjusted - reference) / reference, ape=abs((adjusted - reference) / reference),
            in_calibrated_scope=not scope, out_of_scope_reason=scope,
            quantity_provenance="V5.1 raw analytical",
        ))

    # historical Zeitz/Hafez carryforwards — development material only, marked
    historical = []
    for item in csv.DictReader((RAW / "V5_1_ZEITZ_HAFEZ_HISTORICAL_AUDIT.csv").open(encoding="utf-8-sig")):
        if not item["prediction_status"]:
            continue
        reference = float(item["reference_quantity_t"])
        q = float(item["historical_analytical_edca_t"])
        historical.append(dict(
            source=item["source"], case_id=item["v5_1_case"], project=item["historical_project"],
            component=item["historical_component"], material=item["material"],
            provenance=item["provenance"], reference_t=reference, historical_edca_t=q,
            historical_factor=item["historical_factor"], historical_adjusted_t=item["historical_adjusted_t"],
            signed=(q - reference) / reference, ape=abs((q - reference) / reference),
            status="HISTORICAL_INDUSTRY_CALIBRATION_CARRYFORWARD",
            role="development material only — excluded from raw and from calibrated metrics",
        ))

    papers = sorted({r["source"] for r in results})
    selection, paper_metrics = [], {}
    for paper in papers:
        every = [r for r in results if r["source"] == paper]
        scoped = [r for r in every if r["in_calibrated_scope"]]
        raw_all = stats([{**r, "ape": r["raw_ape"], "signed": r["raw_signed"]} for r in every])
        raw_scoped = stats([{**r, "ape": r["raw_ape"], "signed": r["raw_signed"]} for r in scoped])
        adj_scoped = stats(scoped)
        subgroups = defaultdict(list)
        for r in scoped:
            subgroups[(r["material"], r["component_class"])].append(r["ape"])
        worst = max(((k, statistics.median(v), len(v)) for k, v in subgroups.items() if len(v) >= 3),
                    key=lambda x: x[1], default=None)
        a_priori = A_PRIORI.get(paper, "")
        sparse = adj_scoped["n"] < 3 or adj_scoped["cases"] < 2
        meets = (not a_priori and not sparse and adj_scoped["mdape"] is not None
                 and adj_scoped["mdape"] <= 0.20 and abs(adj_scoped["bias"]) <= 0.20
                 and adj_scoped["within_20"] >= 0.55 and (worst is None or worst[1] <= 0.50))
        if a_priori:
            disposition = "EXCLUDED A PRIORI (methodology/scope)"
        elif sparse:
            disposition = "EXCLUDED A PRIORI (population below 3 observations / 2 cases in scope)"
        elif meets:
            disposition = "STRONG CASE STUDY (meets STRONG-01)"
        else:
            disposition = "EVALUATED, DOES NOT MEET STRONG-01"
        paper_metrics[paper] = dict(raw_all=raw_all, raw_in_scope=raw_scoped, adjusted_in_scope=adj_scoped,
                                    worst_subgroup=(f"{worst[0][0]}/{worst[0][1]} MdAPE {worst[1]:.1%} (n={worst[2]})"
                                                    if worst else ""), disposition=disposition)
        selection.append(dict(
            paper=paper, disposition=disposition, a_priori_exclusion_reason=a_priori,
            observations_all=raw_all["n"], observations_in_scope=adj_scoped["n"],
            cases_in_scope=adj_scoped["cases"],
            observations_out_of_scope=raw_all["n"] - adj_scoped["n"],
            raw_mdape_all=raw_all["mdape"], raw_mdape_in_scope=raw_scoped["mdape"],
            adjusted_mdape_in_scope=adj_scoped["mdape"], adjusted_mean_ape=adj_scoped["mean_ape"],
            adjusted_bias=adj_scoped["bias"], adjusted_p90_ape=adj_scoped["p90"], adjusted_max_ape=adj_scoped["max"],
            adjusted_within_10=adj_scoped["within_10"], adjusted_within_20=adj_scoped["within_20"],
            adjusted_within_30=adj_scoped["within_30"],
            worst_subgroup=paper_metrics[paper]["worst_subgroup"],
            meets_strong_01="YES" if meets else "NO",
        ))

    strong = [s["paper"] for s in selection if s["disposition"].startswith("STRONG")]
    evaluated = [s["paper"] for s in selection if not A_PRIORI.get(s["paper"]) and s["observations_in_scope"] >= 3
                 and s["cases_in_scope"] >= 2]
    excluded = [s["paper"] for s in selection if s["disposition"].startswith("EXCLUDED")]

    def group(paper_list: list[str]) -> dict[str, Any]:
        members = [r for r in results if r["source"] in paper_list and r["in_calibrated_scope"]]
        summary = stats(members)
        if members:
            summary["paper_balanced_mdape"] = statistics.fmean(
                statistics.median(r["ape"] for r in members if r["source"] == p) for p in sorted(paper_list)
                if any(r["source"] == p for r in members))
            summary["raw_paper_balanced_mdape"] = statistics.fmean(
                statistics.median(r["raw_ape"] for r in members if r["source"] == p) for p in sorted(paper_list)
                if any(r["source"] == p for r in members))
        summary["papers"] = sorted(p for p in paper_list if any(r["source"] == p for r in members))
        return summary

    metrics = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        preregistration_sha256=PREREG["sha256"],
        raw_freeze=dict(observations=415, cases=106, sources=15, mdape=0.3303589923913044,
                        case_balanced=0.4647009406109019, source_balanced=0.5000589345462235,
                        signed_bias=0.4870030253134837, immutable=True),
        scope_rule=PREREG["scope"]["rule"],
        criterion=PREREG["criterion"]["definition"],
        rows_total=len(results),
        rows_in_calibrated_scope=sum(1 for r in results if r["in_calibrated_scope"]),
        rows_out_of_scope=dict(Counter(r["out_of_scope_reason"] for r in results if r["out_of_scope_reason"])),
        adjustment_usage=dict(Counter(r["adjustments_applied"] for r in results)),
        strong_case_studies=strong, evaluated_papers=evaluated, excluded_papers=excluded,
        holdouts=[], holdout_statement=(
            "No genuine holdout remains. Every paper's residuals were inspected during mechanism "
            "diagnosis before the adjustments were frozen, so no paper can be presented as an "
            "independent holdout. The a priori excluded papers are reported as a transferability "
            "check, explicitly not as independent validation."),
        aggregate=dict(
            strong_case_study_set=group(strong),
            all_evaluated_papers=group(evaluated),
            full_eligible_population=group(papers),
            transferability_check_excluded_papers=group([p for p in excluded if p in A_PRIORI]),
        ),
        per_paper=paper_metrics,
        historical_carryforwards=dict(
            rows=len(historical), zeitz=sum(1 for h in historical if h["source"] == "Zeitz"),
            hafez=sum(1 for h in historical if h["source"] == "Hafez"),
            role="development material only; never in raw or calibrated metrics",
            paper_level={p: stats([{**h, "signed": h["signed"], "case_id": h["case_id"]} for h in historical if h["source"] == p])
                         for p in sorted({h["source"] for h in historical})}),
    )

    def write(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("")
            return
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write(OUT / "INDUSTRY_CALIBRATION_V5_1_ROW_RESULTS.csv", results)
    write(OUT / "INDUSTRY_CALIBRATION_V5_1_PAPER_SELECTION.csv", selection)
    write(OUT / "INDUSTRY_CALIBRATION_V5_1_HOLDOUTS.csv", [dict(
        paper=p, designation="transferability check (NOT an independent holdout)",
        reason_not_holdout="residuals inspected during mechanism diagnosis before the scheme was frozen",
        a_priori_exclusion_reason=A_PRIORI.get(p, ""),
        observations_in_scope=paper_metrics[p]["adjusted_in_scope"]["n"],
        adjusted_mdape=paper_metrics[p]["adjusted_in_scope"]["mdape"],
        adjusted_bias=paper_metrics[p]["adjusted_in_scope"]["bias"],
        adjusted_within_20=paper_metrics[p]["adjusted_in_scope"]["within_20"]) for p in sorted(A_PRIORI)])
    (OUT / "INDUSTRY_CALIBRATION_V5_1_METRICS.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    (OUT / "_historical_rows.json").write_text(json.dumps(historical, indent=2, default=str) + "\n")
    print(json.dumps({"strong": strong, "evaluated": evaluated,
                      "strong_aggregate": metrics["aggregate"]["strong_case_study_set"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
