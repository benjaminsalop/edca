"""Transfer-report results package for the FROZEN V5.2 model.

Reporting/export only.  No refit, no rerun, no factor or metric changes.
"""
from __future__ import annotations

import collections
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation_v5_2"
CAL = ROOT / "outputs/industry_calibration_v5_2"

sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402

ATOMS = json.loads((CAL / "_v5_2_atoms.json").read_text())
FULL = json.loads((CAL / "V5_2_CALIBRATION_MODELS.json").read_text())["models"]["C"]["params"]
SPLIT = True
CLT_DENSITY = 470.0


def clt_t(a):
    m = re.search(r"\((\d+)\s*mm\s*CLT\)", a["component"], re.I)
    return int(m.group(1)) / 1000.0 if (m and a["source"] == "Warneford") else None


def final_pred(a):
    t = clt_t(a)
    if t is not None and a["area_m2"]:
        return t * float(a["area_m2"]) * CLT_DENSITY / 1000.0
    return v52.predict(a, FULL, SPLIT)


# ── Scope filter (author decision, 2026-09-01) ───────────────────────────────
# These five sources are removed from the reported validation entirely on
# SCOPE-INCOMPATIBILITY grounds established by the author, not because their
# errors were large.  They are still listed in the case inventory, marked
# FILTERED OUT, so the exclusion is visible rather than silent.  They were
# already outside the calibration-fitting population, so no factor changes and
# nothing is refitted.
OUT_OF_SCOPE = {"Belizario", "Gu", "Chen", "Robertson", "AlNajjar"}
SCOPE_REASON = ("filtered out - reference scope incompatible with EDCA's gravity "
                "superstructure boundary (author determination)")


def split_of(s):
    if s in OUT_OF_SCOPE:
        return "filtered out (scope)"
    if s in v52.HOLDOUTS:
        return "holdout"
    return "development"


def stats(rows, fn):
    if not rows:
        return None
    ape, sgn, per_p, per_c = [], [], collections.defaultdict(list), collections.defaultdict(list)
    for a in rows:
        ref = float(a["reference_t"]); s = (fn(a) - ref) / ref
        ape.append(abs(s)); sgn.append(s)
        per_p[a["source"]].append(abs(s)); per_c[a["case_id"]].append(abs(s))
    q = statistics.quantiles(ape, n=100) if len(ape) > 3 else None
    return dict(
        n=len(rows), cases=len(per_c), sources=len(per_p),
        mape=statistics.fmean(ape), mdape=statistics.median(ape),
        case_balanced_mdape=statistics.fmean(statistics.median(v) for v in per_c.values()),
        source_balanced_mdape=statistics.fmean(statistics.median(v) for v in per_p.values()),
        signed_bias=statistics.fmean(sgn),
        within_10=statistics.fmean(x <= .10 for x in ape),
        within_20=statistics.fmean(x <= .20 for x in ape),
        within_30=statistics.fmean(x <= .30 for x in ape),
        p25=q[24] if q else None, p75=q[74] if q else None, p90=q[89] if q else None)


def raw_pred(a):
    return float(a["raw_prediction_t"])


SYSTEM_FAMILY = [
    ("PT flat plate", lambda a: "pt" in (a["floor_variant"] or "").lower()),
    ("RC flat plate / drop panel", lambda a: any(t in (a["floor_variant"] or "").lower()
                                                 for t in ("flatplate", "dropflat"))),
    ("RC two-way slab", lambda a: "twoway" in (a["floor_variant"] or "").lower()),
    ("RC solid / one-way slab", lambda a: "cip_solid" in (a["floor_variant"] or "").lower()),
    ("Composite steel deck", lambda a: "comflor" in (a["floor_variant"] or "").lower()),
    ("Precast hollowcore / plank", lambda a: any(t in (a["floor_variant"] or "").lower()
                                                 for t in ("fpmccann", "hc_", "milbank", "flood",
                                                           "coreslab", "durastress", "dt10"))),
    ("CLT / mass timber", lambda a: any(t in (a["floor_variant"] or "").lower()
                                        for t in ("clt", "klh", "element5", "sa_pine"))),
    ("Timber framing (LVL/glulam floor)", lambda a: any(t in (a["floor_variant"] or "").lower()
                                                        for t in ("lvl", "vlt", "boise", "roseburg"))),
]


def main() -> int:
    # IN-SCOPE population: everything the report speaks about.
    POP = [a for a in ATOMS if a["source"] not in OUT_OF_SCOPE]
    dev = [a for a in POP if split_of(a["source"]) == "development"]
    hold = [a for a in POP if split_of(a["source"]) == "holdout"]
    excl = [a for a in ATOMS if a["source"] in OUT_OF_SCOPE]

    # ── KPIs ────────────────────────────────────────────────────────────────
    kpi = []
    for model, fn in (("Raw (uncalibrated)", raw_pred), ("Final adjusted", final_pred)):
        for scope, rows in (("all", POP), ("development", dev), ("holdout", hold),
                            ("a-priori excluded", excl)):
            s = stats(rows, fn)
            if s:
                kpi.append(dict(model=model, scope=scope, **{k: (round(v * 100, 2)
                            if k not in ("n", "cases", "sources") and v is not None else v)
                            for k, v in s.items()}))
    with (VAL / "V5_2_TRANSFER_REPORT_KPIS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kpi[0])); w.writeheader(); w.writerows(kpi)

    # ── per source ──────────────────────────────────────────────────────────
    SYSNOTE = {
        "Hart": "RC flat/solid slabs and CLT floors (parametric archetypes)",
        "Warneford": "RC flat/two-way/waffle, PT, composite steel, hollowcore, CLT+glulam",
        "SEAOC": "RC special moment frame, PT, steel composite, heavy timber",
        "Hawkins": "RC flat slab, composite steel, CLT+glulam",
        "Kumar": "RC frame, composite steel, mass timber",
        "UCSB": "PT slab on RC beams, RC columns and walls",
        "MKA": "NLT/glulam, composite steel, PT flat plate, RC flat plate",
        "Hafez": "RC flat slab, slab-on-beams, waffle",
        "Pierobon": "RC and hybrid mass timber",
        "Belizario": "RC two-way/flat parametric options",
        "Gu": "steel composite and mass timber",
        "Liang": "RC and mass timber", "Chen": "hybrid mass timber",
        "Robertson": "RC and timber", "AlNajjar": "modular CLT",
    }
    src = []
    for s in sorted({a["source"] for a in ATOMS}):
        rows = [a for a in ATOMS if a["source"] == s]
        r, fnl = stats(rows, raw_pred), stats(rows, final_pred)
        src.append(dict(source=s, n=len(rows), split=split_of(s),
                        raw_mdape=round(r["mdape"] * 100, 1),
                        final_mdape=round(fnl["mdape"] * 100, 1),
                        raw_signed_bias=round(r["signed_bias"] * 100, 1),
                        final_signed_bias=round(fnl["signed_bias"] * 100, 1),
                        raw_within_20=round(r["within_20"] * 100, 1),
                        final_within_20=round(fnl["within_20"] * 100, 1),
                        main_structural_systems=SYSNOTE.get(s, "")))
    with (VAL / "V5_2_TRANSFER_REPORT_CASE_RESULTS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(src[0])); w.writeheader(); w.writerows(src)

    # ── components / materials / systems ────────────────────────────────────
    comp = []

    def add(dim, label, rows):
        if not rows:
            return
        r, fnl = stats(rows, raw_pred), stats(rows, final_pred)
        comp.append(dict(dimension=dim, group=label, n=len(rows),
                         raw_mdape=round(r["mdape"] * 100, 1),
                         final_mdape=round(fnl["mdape"] * 100, 1),
                         raw_signed_bias=round(r["signed_bias"] * 100, 1),
                         final_signed_bias=round(fnl["signed_bias"] * 100, 1),
                         raw_within_20=round(r["within_20"] * 100, 1),
                         final_within_20=round(fnl["within_20"] * 100, 1)))

    for m in sorted({a["material"] for a in POP}):
        add("material", m, [a for a in POP if a["material"] == m])
    for c in sorted({a["component_class"] for a in POP}):
        add("component", c, [a for a in POP if a["component_class"] == c])
    for label, pred in SYSTEM_FAMILY:
        add("system family", label, [a for a in POP if pred(a)])
    # calibration-group view (captures beam reinforcement explicitly)
    byg = collections.defaultdict(list)
    for a in POP:
        for g in {v52.group_of(k, a, SPLIT) for k in a["atoms"]}:
            byg[g].append(a)
    for g in sorted(byg):
        add("calibration group", g, byg[g])
    with (VAL / "V5_2_TRANSFER_REPORT_COMPONENT_RESULTS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0])); w.writeheader(); w.writerows(comp)

    # ── worst rows ──────────────────────────────────────────────────────────
    worst = sorted(POP, key=lambda a: -abs((final_pred(a) - float(a["reference_t"]))
                                             / float(a["reference_t"])))[:20]
    worst_hold = sorted(hold, key=lambda a: -abs((final_pred(a) - float(a["reference_t"]))
                                                 / float(a["reference_t"])))[:10]
    payload = dict(
        kpi=kpi, by_source=src, by_group=comp,
        worst_overall=[dict(source=a["source"], case=a["case_id"], component=a["component"],
                            reference_t=round(float(a["reference_t"]), 1),
                            final_t=round(final_pred(a), 1),
                            final_signed_pct=round((final_pred(a) - float(a["reference_t"]))
                                                   / float(a["reference_t"]) * 100, 1),
                            split=split_of(a["source"])) for a in worst],
        worst_holdout=[dict(source=a["source"], case=a["case_id"], component=a["component"],
                            reference_t=round(float(a["reference_t"]), 1),
                            final_t=round(final_pred(a), 1),
                            final_signed_pct=round((final_pred(a) - float(a["reference_t"]))
                                                   / float(a["reference_t"]) * 100, 1))
                       for a in worst_hold])
    (VAL / "V5_2_TRANSFER_REPORT_DATA.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"kpi_rows": len(kpi), "sources": len(src), "groups": len(comp)}, indent=2))
    for k in kpi:
        if k["scope"] in ("all", "development", "holdout"):
            print(f"  {k['model']:20s} {k['scope']:20s} n={k['n']:3d} MdAPE={k['mdape']:5.1f}% "
                  f"MAPE={k['mape']:6.1f}% case={k['case_balanced_mdape']:5.1f}% "
                  f"src={k['source_balanced_mdape']:5.1f}% bias={k['signed_bias']:+6.1f}% "
                  f"±10={k['within_10']:4.1f}% ±20={k['within_20']:4.1f}% ±30={k['within_30']:4.1f}% "
                  f"p75={k['p75']:6.1f}% p90={k['p90']:7.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
