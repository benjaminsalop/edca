"""Phase 9 — the research-model comparison table.

Populations are NOT interchangeable and are always labelled.  Nothing is
averaged across populations.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_v5_2"
CAL = ROOT / "outputs/industry_calibration_v5_2"

sys.path.insert(0, str(ROOT))


def med(v):
    return statistics.median(v) if v else None


def pct(v):
    return "" if v is None else f"{v*100:.1f}%"


def historical_raw():
    """2026-07-28 frozen pre-adjustment baseline (factor-free by construction)."""
    p = ROOT / "diagnostics/pre_adjustment_baseline_20260728/FROZEN_BASELINE_OBSERVATIONS.csv"
    rows = [r for r in csv.DictReader(p.open(encoding="utf-8-sig"))
            if r["metric_eligibility"] == "True" and r["signed_error_pct"]]
    ape = [abs(float(r["signed_error_pct"])) / 100 for r in rows]
    signed = [float(r["signed_error_pct"]) / 100 for r in rows]
    by_case, by_src = {}, {}
    for r, a in zip(rows, ape):
        by_case.setdefault(r["design"], []).append(a)
        by_src.setdefault(r["case"], []).append(a)
    return dict(
        model="1. Historical raw (2026-07-28 frozen pre-adjustment baseline)",
        basis="Raw", population="6 papers: UCSB, MKA, Hawkins, Kumar, Warneford, Zeitz",
        observations=len(rows), obs_mdape=med(ape),
        case_balanced=statistics.fmean(med(v) for v in by_case.values()),
        paper_balanced=statistics.fmean(med(v) for v in by_src.values()),
        bias=statistics.fmean(signed),
        within_20=statistics.fmean(a <= 0.20 for a in ape))


def historical_calibrated():
    """2026-08-07 Calibration_Industry.xlsx 'Case Results' (raw vs adjusted MAE)."""
    try:
        import openpyxl
    except ImportError:
        return None
    wb = openpyxl.load_workbook(ROOT / "inputs/reference_workbooks/Calibration_Industry.xlsx",
                                read_only=True, data_only=True)
    ws = wb["Case Results"]
    base, adj, n = [], [], 0
    papers_b, papers_a = {}, {}
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or row[0] is None:
            continue
        author, rows_n, b, a = row[0], row[3], row[4], row[5]
        if not isinstance(b, (int, float)):
            continue
        base.append(b)
        adj.append(a)
        n += int(rows_n or 0)
        papers_b.setdefault(author, []).append(b)
        papers_a.setdefault(author, []).append(a)
    wb.close()
    common = dict(population="19 papers/controls in the 2026-08-07 workbook (case-level MAE)",
                  observations=n, within_20=None, bias=None)
    return [
        dict(model="2a. Historical raw, as reported by the OG workbook",
             basis="Raw", obs_mdape=med(base), case_balanced=statistics.fmean(base),
             paper_balanced=statistics.fmean(statistics.fmean(v) for v in papers_b.values()),
             **common),
        dict(model="2b. Historical fitted OG calibration (2026-08-07)",
             basis="Calibrated", obs_mdape=med(adj), case_balanced=statistics.fmean(adj),
             paper_balanced=statistics.fmean(statistics.fmean(v) for v in papers_a.values()),
             **common),
    ]


def codex_v3():
    p = ROOT / "outputs/validation_v3/Calibration_Industry_V3.xlsx"
    if not p.exists():
        return None
    return dict(model="3. Codex V3 historical calibration",
                basis="Calibrated", population="V3 corpus (not comparable to V5.x populations)",
                observations=None, obs_mdape=None, case_balanced=None, paper_balanced=None,
                bias=None, within_20=None,
                note="Present in the repository as outputs/validation_v3/. Not used to choose "
                     "any V5.2 analytical repair or calibration value (Amendment 01 A01.4).")


def v51():
    p = ROOT / "outputs/validation_v5_1_workbook/V5_1_validation_comparisons_corrected.csv"
    rows = [r for r in csv.DictReader(p.open(encoding="utf-8-sig"))
            if r["included_in_metrics"] == "YES" and r["ape"]]
    ape = [float(r["ape"]) for r in rows]
    signed = [float(r["signed_error"]) for r in rows]
    by_case, by_src = {}, {}
    for r, a in zip(rows, ape):
        by_case.setdefault(r["case_id"], []).append(a)
        by_src.setdefault(r["source"], []).append(a)
    out = [dict(model="4. V5.1 raw", basis="Raw",
                population="17 papers, full V5.1 corpus", observations=len(rows),
                obs_mdape=med(ape),
                case_balanced=statistics.fmean(med(v) for v in by_case.values()),
                paper_balanced=statistics.fmean(med(v) for v in by_src.values()),
                bias=statistics.fmean(signed),
                within_20=statistics.fmean(a <= 0.20 for a in ape))]
    m = ROOT / "outputs/industry_calibration_v5_1_pass2/_models.json"
    if m.exists():
        d = json.loads(m.read_text())["models"]["C"]
        out.append(dict(model="5. V5.1 Pass-2 calibrated", basis="Calibrated",
                        population="V5.1 development population (Pass-2 scope)",
                        observations=None,
                        obs_mdape=d["development"]["observation_mdape"],
                        case_balanced=d["development"]["case_balanced"],
                        paper_balanced=d["development"]["paper_balanced"],
                        bias=d["development"]["bias"],
                        within_20=d["development"]["within_20"],
                        note=f"holdout paper-balanced {d['holdout']['paper_balanced']:.3f}"))
    return out


def v52():
    out = []
    rec = OUT / "V5_2_validation_metrics_reconciled.json"
    metrics = rec if rec.exists() else OUT / "V5_2_validation_metrics.json"
    if metrics.exists():
        d = json.loads(metrics.read_text())
        m = d["metrics"]
        if m.get("observations"):
            out.append(dict(model="6. V5.2 raw", basis="Raw",
                            population=("FROZEN final V5.2 population, 134 cases, "
                                        f"{m['cases']} scored cases, tier A+B"
                                        if "tier_a" in d else
                                        f"{len(d.get('cases_rerun', []))} cases rerun"),
                            observations=m["observations"], obs_mdape=m["observation_mdape"],
                            case_balanced=m["case_balanced_mdape"],
                            paper_balanced=m["source_balanced_mdape"],
                            bias=m["signed_bias"], within_20=m["within_20"]))
    cal = CAL / "V5_2_CALIBRATION_MODELS.json"
    if cal.exists():
        d = json.loads(cal.read_text())
        t = d["transfer_v5_1_pass2_unchanged"]["all"]
        if t:
            out.append(dict(model="7. V5.2 with the V5.1 Pass-2 calibration applied UNCHANGED",
                            basis="Calibrated (transferred, not refitted)",
                            population="same as row 6", observations=None,
                            obs_mdape=t["observation_mdape"], case_balanced=t["case_balanced"],
                            paper_balanced=t["paper_balanced"], bias=t["bias"],
                            within_20=t["within_20"]))
        for name, mod in (d.get("models") or {}).items():
            if name != "C":
                continue
            dev = mod["development"]
            out.append(dict(model="8. V5.2 newly calibrated (model C)", basis="Calibrated",
                            population="V5.2 development population",
                            observations=None, obs_mdape=dev["observation_mdape"],
                            case_balanced=dev["case_balanced"],
                            paper_balanced=dev["paper_balanced"], bias=dev["bias"],
                            within_20=dev["within_20"],
                            note=(f"holdout paper-balanced "
                                  f"{mod['holdout'].get('paper_balanced', float('nan')):.3f}"
                                  if mod.get("holdout") else "")))
    return out


def overlap_rows():
    """The only sound V5.1-vs-V5.2 comparison: identical observations, both scored.

    The V5.2 population is whatever has been rerun so far, which is not a random
    sample of the corpus -- it is currently Hafez/Belizario-heavy, and those are
    harder than average.  Comparing a V5.2 subset MdAPE against the full V5.1
    corpus MdAPE would be an artefact of the population mix, not a result.
    """
    a = {r["observation_id"]: r for r in csv.DictReader(
        (ROOT / "outputs/validation_v5_1_workbook/"
                "V5_1_validation_comparisons_corrected.csv").open(encoding="utf-8-sig"))
        if r["included_in_metrics"] == "YES" and r["ape"]}
    v52f = OUT / "V5_2_validation_comparisons_reconciled.csv"
    if not v52f.exists():
        v52f = OUT / "V5_2_validation_comparisons.csv"
    b = {r["observation_id"]: r for r in csv.DictReader(v52f.open(encoding="utf-8-sig"))
         if r["included_in_metrics"] == "YES" and r["ape"]}
    both = sorted(set(a) & set(b))
    if not both:
        return []
    out = []
    for label, src in (("4b. V5.1 raw, IDENTICAL overlapping population", a),
                       ("6b. V5.2 raw, IDENTICAL overlapping population", b)):
        ape = [float(src[k]["ape"]) for k in both]
        signed = [float(src[k]["signed_error"]) for k in both]
        by_case, by_src = {}, {}
        for k in both:
            by_case.setdefault(src[k]["case_id"], []).append(float(src[k]["ape"]))
            by_src.setdefault(src[k]["source"], []).append(float(src[k]["ape"]))
        out.append(dict(model=label, basis="Raw",
                        population=f"{len(both)} observations scored under BOTH V5.1 and V5.2",
                        observations=len(both), obs_mdape=med(ape),
                        case_balanced=statistics.fmean(med(v) for v in by_case.values()),
                        paper_balanced=statistics.fmean(med(v) for v in by_src.values()),
                        bias=statistics.fmean(signed),
                        within_20=statistics.fmean(x <= 0.20 for x in ape),
                        note=("this pair is the ONLY like-for-like raw comparison; rows 4 and 6 "
                              "have different populations and must not be compared directly")))
    return out


def main() -> int:
    rows = [historical_raw()]
    h = historical_calibrated()
    if h:
        rows += h
    c = codex_v3()
    if c:
        rows.append(c)
    rows += v51()
    rows += v52()
    rows += overlap_rows()

    cols = ["model", "basis", "population", "observations", "obs_mdape", "case_balanced",
            "paper_balanced", "bias", "within_20", "note"]
    with (OUT / "V5_2_MODEL_COMPARISON.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{k: pct(r.get(k)) for k in
                                ("obs_mdape", "case_balanced", "paper_balanced",
                                 "bias", "within_20")}})
    md = ["# Phase 9 — Research model comparison", "",
          "**Populations differ and are never averaged across.** Read the population "
          "column before comparing any two rows.", "",
          "| Model | Raw/Calibrated | Population | Obs | Obs MdAPE | Case-balanced | "
          "Paper-balanced | Bias | ±20% |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| " + " | ".join([
            r["model"], r["basis"], r["population"],
            str(r.get("observations") or "—"),
            pct(r.get("obs_mdape")) or "—", pct(r.get("case_balanced")) or "—",
            pct(r.get("paper_balanced")) or "—", pct(r.get("bias")) or "—",
            pct(r.get("within_20")) or "—"]) + " |")
    notes = [r for r in rows if r.get("note")]
    if notes:
        md += ["", "Notes:"] + [f"- **{r['model']}** — {r['note']}" for r in notes]
    (OUT / "V5_2_MODEL_COMPARISON.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
