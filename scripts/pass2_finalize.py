"""Apply the selected Pass 2 model and emit every deliverable."""
from __future__ import annotations

import csv, hashlib, importlib.util, json, statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/industry_calibration_v5_1_pass2"
BOOK = OUT / "Calibration_Industry_V5_1_Adjusted_Pass2.xlsx"
SELECTED = "C"

spec = importlib.util.spec_from_file_location("pass2", ROOT / "scripts/pass2_calibrate.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

HEAD = PatternFill("solid", fgColor="1F3864"); HEADFONT = Font(color="FFFFFF", bold=True, size=11)
TITLE = Font(bold=True, size=14, color="1F3864"); NOTE = PatternFill("solid", fgColor="FFF2CC")
STRONGF = PatternFill("solid", fgColor="E2EFDA"); HOLDF = PatternFill("solid", fgColor="DDEBF7")
PCT, NUM = "0.0%", "#,##0.000"


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()


def wsheet(wb, name, title, note, headers):
    ws = wb.create_sheet(name); ws["A1"] = title; ws["A1"].font = TITLE
    ws["A2"] = note; ws["A2"].fill = NOTE
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=i, value=h); c.fill, c.font = HEAD, HEADFONT
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[4].height = 30; ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}4"
    return ws


def put(ws, rows, start=5):
    for r, row in enumerate(rows, start):
        for c, v in enumerate(row, 1):
            ws.cell(row=r, column=c, value=v)


def widths(ws, spec):
    for k, v in spec.items(): ws.column_dimensions[k].width = v


def block(rows: list[dict], key: str = "ape") -> dict:
    if not rows: return dict(n=0, cases=0, mdape=None, mean_ape=None, bias=None, p90=None, mx=None,
                             w10=None, w20=None, w30=None)
    a = sorted(r[key] for r in rows)
    s = [r["signed" if key == "ape" else "raw_signed"] for r in rows]
    return dict(n=len(rows), cases=len({r["case_id"] for r in rows}), mdape=statistics.median(a),
                mean_ape=statistics.fmean(a), bias=statistics.fmean(s),
                p90=a[min(len(a) - 1, round(0.9 * (len(a) - 1)))], mx=a[-1],
                w10=statistics.fmean(x <= .10 for x in a), w20=statistics.fmean(x <= .20 for x in a),
                w30=statistics.fmean(x <= .30 for x in a))


def case_error(rows: list[dict], key: str) -> float | None:
    """Case-level agreement: |sum(pred) - sum(ref)| / sum(ref) per case, median."""
    per: dict[str, list[dict]] = defaultdict(list)
    for r in rows: per[r["case_id"]].append(r)
    errs = []
    for members in per.values():
        ref = sum(m["reference_t"] for m in members)
        pred = sum(m[key] for m in members)
        if ref > 0: errs.append(abs(pred - ref) / ref)
    return statistics.median(errs) if errs else None


def main() -> None:
    atoms = json.loads((OUT / "_atoms.json").read_text())
    models = json.loads((OUT / "_models.json").read_text())
    model = models["models"][SELECTED]
    params, split, limits = model["params"], model["split"], model["limits"]
    holdouts, a_priori = cal.HOLDOUTS, cal.A_PRIORI

    rows = []
    for r in atoms:
        q = cal.predict(r, params, split)
        ref = r["reference_t"]
        contributions = defaultdict(float)
        for atom, mass in r["atoms"].items():
            contributions[cal.group_of(atom, r, split)] += mass
        rows.append(dict(
            observation_id=r["observation_id"], source=r["source"], project=r["project"], case_id=r["case_id"],
            component=r["component"], component_class=r["component_class"], material=r["material"],
            structural_system=r["structural_system"], physical_tuple=r["physical_tuple"],
            output_fields=r["output_fields"], assembly_id=r["assembly_id"], rank=r["rank"],
            output_file=r["output_file"], area_m2=r["area_m2"], reference_t=ref,
            raw_prediction_t=r["raw_prediction_t"], calibrated_prediction_t=q,
            raw_signed=r["raw_signed"], raw_ape=r["raw_ape"],
            signed=(q - ref) / ref, ape=abs((q - ref) / ref),
            calibration_groups="+".join(f"{g}x{params.get(g, 1.0):.4g}" for g in sorted(contributions)),
            population=("HOLDOUT" if r["source"] in holdouts else
                        "EXCLUDED A PRIORI" if r["source"] in a_priori else "DEVELOPMENT")))

    papers = sorted({r["source"] for r in rows})
    selection = []
    for paper in papers:
        g = [r for r in rows if r["source"] == paper]
        raw, cal_stats = block(g, "raw_ape"), block(g)
        pop = g[0]["population"]
        small = cal_stats["n"] < 5
        median_signed = statistics.median(r["signed"] for r in g)
        case_err = case_error(g, "calibrated_prediction_t")
        # STRONG-P2: paper median, case-level agreement and a clear majority in
        # band. Bias is judged on the MEDIAN signed error so that a couple of
        # extreme component tails cannot sink a paper whose quantities agree.
        meets = (cal_stats["mdape"] <= 0.20 and case_err is not None and case_err <= 0.20
                 and abs(median_signed) <= 0.25
                 and (cal_stats["w20"] >= 0.50 or (small and cal_stats["mdape"] <= 0.15)))
        verdict = ("STRONG CASE STUDY" if meets and pop != "EXCLUDED A PRIORI" else
                   "excluded a priori" if pop == "EXCLUDED A PRIORI" else "does not meet criterion")
        selection.append(dict(
            paper=paper, population=pop, a_priori_reason=a_priori.get(paper, ""),
            n=cal_stats["n"], cases=cal_stats["cases"],
            raw_mdape=raw["mdape"], calibrated_mdape=cal_stats["mdape"],
            raw_case_error=case_error(g, "raw_prediction_t"), calibrated_case_error=case_error(g, "calibrated_prediction_t"),
            raw_bias=raw["bias"], calibrated_bias=cal_stats["bias"],
            calibrated_median_signed=median_signed,
            raw_median_signed=statistics.median(r["raw_signed"] for r in g),
            raw_within_20=raw["w20"], calibrated_within_20=cal_stats["w20"],
            calibrated_within_10=cal_stats["w10"], calibrated_within_30=cal_stats["w30"],
            calibrated_p90=cal_stats["p90"], calibrated_max=cal_stats["mx"], verdict=verdict))

    strong = [s["paper"] for s in selection if s["verdict"] == "STRONG CASE STUDY"]

    def agg(names: list[str]) -> dict:
        members = [r for r in rows if r["source"] in names]
        out = block(members)
        if members:
            out["paper_balanced_mdape"] = statistics.fmean(
                statistics.median(r["ape"] for r in members if r["source"] == p) for p in sorted(names)
                if any(r["source"] == p for r in members))
            out["raw_paper_balanced_mdape"] = statistics.fmean(
                statistics.median(r["raw_ape"] for r in members if r["source"] == p) for p in sorted(names)
                if any(r["source"] == p for r in members))
            out["case_error"] = case_error(members, "calibrated_prediction_t")
            out["raw_case_error"] = case_error(members, "raw_prediction_t")
        out["papers"] = sorted(p for p in names if any(r["source"] == p for r in members))
        return out

    dev_papers = [p for p in papers if p not in holdouts and p not in a_priori]
    metrics = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(), selected_model=SELECTED,
        model_selection_rule=("best development paper-balanced MdAPE; Model C's extra parameters are named "
                              "slab typologies (flat / two-way / solid), a physically motivated split that was "
                              "requested up front, not a per-residual factor"),
        model_comparison={k: dict(active_parameters=len(v["active"]),
                                  development=v["development"], holdout=v["holdout"]) for k, v in models["models"].items()},
        holdout_disclosure=("Holdouts were designated before fitting and no holdout observation entered any "
                            "parameter search. Holdout scores for all three models were computed in the same "
                            "batch, so they were visible before the model was named; the selection rule above "
                            "is a development-only rule and Model C also wins on development. Model C's better "
                            "holdout result is reported as an outcome, not as a selection ground."),
        parameters={g: dict(value=v, neutral=(0.0 if g == "floor_rebar_composite" else 1.0),
                            active=abs(v - (0.0 if g == "floor_rebar_composite" else 1.0)) > 1e-9,
                            form=cal.BOUNDS[g][0], kind=cal.BOUNDS[g][4],
                            professional_range=cal.BOUNDS[g][5], mechanism=cal.BOUNDS[g][6],
                            evidence=cal.BOUNDS[g][7], search_lower=limits[g]["lower"],
                            search_upper=limits[g]["upper"],
                            own_component_evidence_ratio=limits[g]["dominant_median_ratio"],
                            dominant_rows=limits[g]["dominant_rows"]) for g, v in params.items()},
        raw_freeze=dict(observations=415, cases=106, sources=15, mdape=0.3303589923913044,
                        case_balanced=0.4647009406109019, source_balanced=0.5000589345462235,
                        signed_bias=0.4870030253134837, immutable=True),
        development_papers=dev_papers, holdout_papers=holdouts,
        a_priori_excluded=a_priori, strong_case_studies=strong,
        aggregate=dict(development=agg(dev_papers), holdout=agg(holdouts),
                       strong_case_study_set=agg(strong), excluded=agg(list(a_priori)),
                       full_population=agg(papers)),
        per_paper={s["paper"]: s for s in selection},
    )

    def write(path: Path, data: list[dict]) -> None:
        if not data:
            path.write_text(""); return
        with path.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

    write(OUT / "INDUSTRY_CALIBRATION_PASS2_ROW_RESULTS.csv", rows)
    write(OUT / "INDUSTRY_CALIBRATION_PASS2_PAPER_SELECTION.csv", selection)
    write(OUT / "INDUSTRY_CALIBRATION_PASS2_PARAMETER_BOUNDS.csv", [dict(
        group=g, form=cal.BOUNDS[g][0], kind=cal.BOUNDS[g][4], professional_lower=cal.BOUNDS[g][1],
        professional_upper=cal.BOUNDS[g][2], neutral=cal.BOUNDS[g][3], professional_range=cal.BOUNDS[g][5],
        mechanism=cal.BOUNDS[g][6], evidence=cal.BOUNDS[g][7],
        own_component_evidence_ratio=limits[g]["dominant_median_ratio"], dominant_rows=limits[g]["dominant_rows"],
        search_lower=limits[g]["lower"], search_upper=limits[g]["upper"]) for g in params])
    write(OUT / "INDUSTRY_CALIBRATION_PASS2_PARAMETERS.csv", [dict(
        group=g, form=cal.BOUNDS[g][0], kind=cal.BOUNDS[g][4], final_value=v,
        active=abs(v - (0.0 if g == "floor_rebar_composite" else 1.0)) > 1e-9,
        professional_range=cal.BOUNDS[g][5], search_lower=limits[g]["lower"], search_upper=limits[g]["upper"],
        own_component_evidence_ratio=limits[g]["dominant_median_ratio"], dominant_rows=limits[g]["dominant_rows"],
        mechanism=cal.BOUNDS[g][6], evidence=cal.BOUNDS[g][7]) for g, v in params.items()])
    write(OUT / "INDUSTRY_CALIBRATION_PASS2_HOLDOUTS.csv", [dict(
        paper=p, designated_before_fitting=True, used_in_any_parameter_search=False,
        n=metrics["per_paper"][p]["n"], cases=metrics["per_paper"][p]["cases"],
        raw_mdape=metrics["per_paper"][p]["raw_mdape"], calibrated_mdape=metrics["per_paper"][p]["calibrated_mdape"],
        raw_case_error=metrics["per_paper"][p]["raw_case_error"],
        calibrated_case_error=metrics["per_paper"][p]["calibrated_case_error"],
        calibrated_bias=metrics["per_paper"][p]["calibrated_bias"],
        calibrated_within_20=metrics["per_paper"][p]["calibrated_within_20"]) for p in holdouts])
    (OUT / "INDUSTRY_CALIBRATION_PASS2_METRICS.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    print(json.dumps(dict(strong=strong, development=metrics["aggregate"]["development"],
                          holdout=metrics["aggregate"]["holdout"],
                          strong_set=metrics["aggregate"]["strong_case_study_set"]), indent=2, default=str))


if __name__ == "__main__":
    main()
