#!/usr/bin/env python3
"""Full validation + calibration results workbook (Oct 2026).

Three model variants are scored on the same 327 observations (Oct-2026 reruns; Belizario excluded):
  RAW      analytical, uncalibrated (summary_assemblies_ranked_mass.csv)
  V5.2     frozen V5.2 final calibration (model C + direct CLT rule), unchanged
  IND-ONLY CLT direct rule + clips to externally published bands (no fitted multipliers)

Explanations are rule-based: each observation gets cause tags only where the cause is documented in a
file or was verified this session; anything else is reported as UNEXPLAINED. No reference value picks a tag
except the sign/size of the observed error, which triggers a tag only when a documented mechanism predicts that direction.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402

CAL = ROOT / "outputs/superseded/industry_calibration_v5_2"
OUTD = ROOT / "outputs/mass_error_oct2026"
DEST = OUTD / "EDCA_Validation_Calibration_Results_Oct2026.xlsx"

models = json.loads((CAL / "V5_2_CALIBRATION_MODELS.json").read_text())["models"]["C"]
PARAMS, SPLIT = models["params"], models["split"]
atoms = {a["observation_id"]: a for a in json.loads((CAL / "_v5_2_atoms.json").read_text())}
d = pd.read_csv(OUTD / "industry_backed_only_observations.csv")           # has raw, V5.2 (cal_*), D1/D2 (ind-only)
unsc = pd.read_csv(OUTD / "uncalibrated_observation_errors.csv")
factors = pd.read_csv(CAL / "V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv")
align = pd.read_csv(CAL / "V5_2_FINAL_CALIBRATION_INDUSTRY_ALIGNMENT_TABLE.csv")

# ----------------------------------------------------------------------------- derived columns
d["ind_t"] = d.D2
d["ind_ape"] = d.D2_ape
d["ind_signed"] = (d.D2 - d.reference_t) / d.reference_t
d["typology"] = d.structural_system.str.split(", ").str[0]
d["families"] = ["; ".join(sorted({v52.group_of(k, atoms[o], SPLIT) for k in atoms[o]["atoms"]})) for o in d.observation_id]
d["v52_factors_applied"] = ["; ".join(f"{g}x{PARAMS[g]:.4g}" for g in f.split("; ") if g in PARAMS and abs(PARAMS[g] - 1) > 1e-9) or "none (unity)"
                            for f in d.families]
d["clt_rule"] = d.clt_t.notna()
d["rate_kg_m2"] = d.rate

OOS = {"Gu", "Chen", "Robertson", "AlNajjar"}


def tags(r):
    t = []
    f = str(r.output_fields)
    if r.source in OOS:
        t.append("OUT_OF_SCOPE_V52")
    if "beam_concrete" in f and r.raw_signed > 0.40:
        t.append("BEAM_CONC_CATALOGUE")
    if "beam_rebar" in f and r.raw_signed > 0.40:
        t.append("BEAM_REBAR_RATIO")
    if f == "floor_rebar_mass_kg" and re.search(r"CIP (Flat|Drop)", r.structural_system) and "PT" not in r.structural_system and abs(r.raw_signed) > 0.20:
        t.append("FLAT_PLATE_REBAR")
    if "PT" in r.structural_system and ("floor_pt" in f or "floor_rebar" in f) and abs(r.raw_signed) > 0.20:
        t.append("PT_QUANTITIES")
    if r.material == "Timber" and r.raw_ape <= 0.15 and r.cal_ape > r.raw_ape + 1e-9 and ("floor_timber" in r.families or "column_timber" in r.families):
        t.append("TIMBER_MULT_OVERSHOOT")
    if r.clt_rule:
        t.append("CLT_RULE_APPLIED")
    if f == "floor_concrete_mass_kg" and "Composite Deck" in r.structural_system and r.rate_kg_m2 > 260:
        t.append("COMPOSITE_CONC_ABOVE_SCI_BAND")
    return t


d["cause_tags"] = d.apply(tags, axis=1)
d["explained"] = d.apply(lambda r: bool(set(r.cause_tags) - {"CLT_RULE_APPLIED"}) or r.raw_ape <= 0.20, axis=1)

TAG_TEXT = {
    "OUT_OF_SCOPE_V52": "Source flagged out of scope in the frozen V5.2 workbook (scope/boundary differs from EDCA).",
    "BEAM_CONC_CATALOGUE": "Beam concrete over-predicted: EC catalogue has only two primary RC sections (300x650, 350x750) and two secondary (250x500, 300x600), so short spans cannot be sized down, and takeoff only upsizes (max(catalog, override)). Verified Oct 2026. V5.2 beam_concrete x0.5143 is a fitted compensator with no external benchmark.",
    "BEAM_REBAR_RATIO": "Beam rebar over-predicted: every RC beam section carries a fixed rebar volume ~3.2% of gross section (0.00621/0.195), which V5.2 lists as outside the industry range. Verified Oct 2026.",
    "FLAT_PLATE_REBAR": "Flat-plate/drop-panel floor rebar: V5.2 discloses floor_rebar_flat (x0.8622) as OUTSIDE the published 100-130 kg/m3 range; the UK estimating guide (24-34 kg/m2) disagrees with V5.2's basis.",
    "PT_QUANTITIES": "PT quantity: tendon/mild-steel rates come from the catalogue; Concrete Centre (3.5-11.7 / 14-27 kg/m2) and the workbook (2.5-4.0 / 2.5-3.5 kg/m2) disagree ~5x, and the span/load index needed to pick a table value is unavailable.",
    "TIMBER_MULT_OVERSHOOT": "Raw timber was already within 15%; V5.2 floor_timber x1.05 / column_timber x1.36 (fitted on larger-error rows) pushed it further away.",
    "CLT_RULE_APPLIED": "Direct CLT rule (declared thickness x area x 470 kg/m3) replaced the multiplier on this row.",
    "COMPOSITE_CONC_ABOVE_SCI_BAND": "Composite-slab concrete rate (~278 kg/m2) sits above the SCI band (190-260 kg/m2).",
}


def agg(g):
    return pd.Series({
        "n": len(g),
        "raw_MdAPE_%": g.raw_ape.median() * 100, "V52_MdAPE_%": g.cal_ape.median() * 100, "indonly_MdAPE_%": g.ind_ape.median() * 100,
        "raw_median_signed_%": g.raw_signed.median() * 100, "V52_median_signed_%": g.cal_signed.median() * 100,
        "indonly_median_signed_%": g.ind_signed.median() * 100,
        "raw_within20_%": (g.raw_ape <= .2).mean() * 100, "V52_within20_%": (g.cal_ape <= .2).mean() * 100,
        "indonly_within20_%": (g.ind_ape <= .2).mean() * 100,
        "V52_improved": int((g.cal_ape < g.raw_ape - 1e-9).sum()), "V52_worsened": int((g.cal_ape > g.raw_ape + 1e-9).sum()),
        "unexplained_rows(>20% err, no documented cause)": int((~g.explained).sum()),
    })


def explain(g, label):
    n = len(g)
    rs, cs = g.raw_signed.median() * 100, g.cal_signed.median() * 100
    dirn = "over-predicts" if rs > 5 else ("under-predicts" if rs < -5 else "is roughly unbiased")
    parts = [f"{label}: raw {dirn} (median signed {rs:+.0f}%, MdAPE {g.raw_ape.median()*100:.0f}%); V5.2 {cs:+.0f}% / {g.cal_ape.median()*100:.0f}%."]
    cnt = {}
    for ts in g.cause_tags:
        for t in ts:
            cnt[t] = cnt.get(t, 0) + 1
    for t, c in sorted(cnt.items(), key=lambda kv: -kv[1]):
        parts.append(f"[{c}/{n}] {TAG_TEXT[t]}")
    un = int((~g.explained).sum())
    if un:
        parts.append(f"[{un}/{n}] rows exceed 20% error with NO documented cause (unexplained).")
    if not cnt and not un:
        parts.append("All rows within 20% of reference; no cause needed.")
    return " ".join(parts)


# ----------------------------------------------------------------------------- tables
summary_rows = []
for name, mask in [("All scored", d.source.notna()),
                   ("Excluding V5.2 out-of-scope sources (Gu, Chen, Robertson, AlNajjar)", ~d.source.isin(OOS)),
                   ("Development (fitted on)", d.split == "DEVELOPMENT"),
                   ("Holdout (Hawkins, Kumar, UCSB) - the only out-of-sample set", d.split == "HOLDOUT")]:
    r = agg(d[mask]).to_dict()
    r = {"population": name, **r}
    summary_rows.append(r)
summary = pd.DataFrame(summary_rows)
sb = {"population": "Source-balanced (median of source medians)",
      "raw_MdAPE_%": d.groupby("source").raw_ape.median().median() * 100,
      "V52_MdAPE_%": d.groupby("source").cal_ape.median().median() * 100,
      "indonly_MdAPE_%": d.groupby("source").ind_ape.median().median() * 100}
summary = pd.concat([summary, pd.DataFrame([sb])], ignore_index=True)

by_source = d.groupby("source").apply(agg).reset_index()
by_source["explanation"] = [explain(d[d.source == s], s) for s in by_source.source]

proj = d.groupby(["source", "project", "case_id"]).apply(agg).reset_index()
worst = d.loc[d.groupby(["source", "project", "case_id"]).raw_ape.idxmax()][["source", "project", "case_id", "component", "material", "reference_t", "raw_new_t", "raw_signed"]]
worst.columns = ["source", "project", "case_id", "worst_component", "worst_material", "worst_reference_t", "worst_raw_t", "worst_raw_signed"]
proj = proj.merge(worst, on=["source", "project", "case_id"])
proj["explanation"] = [explain(d[(d.source == s) & (d.project == p) & (d.case_id == c)], "Project")
                       for s, p, c in zip(proj.source, proj.project, proj.case_id)]
proj = proj.sort_values("raw_MdAPE_%", ascending=False)

by_mat = d.groupby("material").apply(agg).reset_index()
by_mat["explanation"] = [explain(d[d.material == m], m) for m in by_mat.material]
by_typ = d.groupby("typology").apply(agg).reset_index()
by_typ["explanation"] = [explain(d[d.typology == t], t) for t in by_typ.typology]
tm = d.groupby(["typology", "material"]).apply(agg).reset_index()
tm["explanation"] = [explain(d[(d.typology == t) & (d.material == m)], f"{t} / {m}") for t, m in zip(tm.typology, tm.material)]
tm = tm.sort_values("raw_MdAPE_%", ascending=False)
by_fam = d.explode("families") if False else None

obs_cols = ["observation_id", "source", "project", "case_id", "split", "typology", "structural_system", "component", "material", "output_fields",
            "reference_t", "raw_new_t", "calibrated_t", "ind_t", "raw_signed", "cal_signed", "ind_signed", "raw_ape", "cal_ape", "ind_ape",
            "families", "v52_factors_applied", "rate_kg_m2", "cause_tags", "explained"]
obs = d[obs_cols].copy()
obs = obs.rename(columns={"raw_new_t": "raw_t", "calibrated_t": "V52_t", "ind_t": "indonly_t", "cal_signed": "V52_signed", "cal_ape": "V52_ape"})
obs["cause_tags"] = obs.cause_tags.apply(lambda t: "; ".join(t))
obs["explanation"] = [" ".join(TAG_TEXT[t] for t in ts) if ts else ("Within 20% of reference." if ok else "UNEXPLAINED.")
                      for ts, ok in zip(d.cause_tags, d.raw_ape <= .2)]

fam_used = pd.Series([f for fs in d.families for f in fs.split("; ")]).value_counts().rename_axis("calibration_family").reset_index(name="n_observations")
ft = factors[["calibration_family", "material", "final_v5_2_value", "adjustment_type", "professional_evidence_source", "compensated_simplification",
              "engineering_rationale", "own_component_evidence_rows"]]
fam_used = fam_used.merge(ft, on="calibration_family", how="left")

excluded = unsc[unsc.status != "scored"][["observation_id", "source", "project", "case_id", "component", "material", "reference_t", "status"]].copy()
excluded["reason"] = excluded.source.map(lambda s: "Belizario: no rerun (control files are templates requiring ESM); scope differs from EDCA - excluded by user decision"
                                         if s == "Belizario" else "no rerun")

readme = [
    ("Title", "EDCA mass validation and calibration results - Oct 2026"),
    ("Metric", "Mass only (tonnes). Carbon is out of scope. Error = (prediction - reference) / reference; APE = |error|. MdAPE = median APE."),
    ("Population", f"{len(d)} observations scored of 421 in the frozen V5.2 observation set. 94 Belizario observations excluded (no rerun; scope differs). Observation set and selected assemblies come from the frozen V5.2 atoms file; selection is by structural class + floor variant, never by reference value."),
    ("Predictions", "RAW = Oct-2026 reruns of the current code (0 of 327 rows differ from the frozen V5.2 raw predictions; atoms == new-run values on 327/327). Calibration is disabled in the pipeline (run_edca.py: MASS_CALIBRATION is ignored), so adjusted == analytical in every run."),
    ("V5.2", "Frozen V5.2 final calibration (model C + direct CLT rule), applied unchanged. 298 development observations (Hafez, Hart, Liang, MKA, Pierobon, SEAOC, Warneford) were used to fit it, so its development numbers are in-sample. Only the 19 holdout observations (Hawkins, Kumar, UCSB) are out-of-sample."),
    ("IND-ONLY", "Exploratory variant with no fitted multipliers: CLT direct rule (470 kg/m3 x declared thickness x area) plus clipping the predicted kg/m2 rate to externally published bands where the benchmark boundary matches the model output (EC2 tbl 3.1 conventional floor 440-720 and slab-on-beam 300-440, hollowcore 230-380, metal deck 9-18, CLT 45-90). Band choice was by source tier and boundary match, but after seeing earlier band tests - not blind."),
    ("Explanations", "Rule-based. A cause tag is attached only where a mechanism is documented in a repo file or was verified this session AND the error has the matching direction/size. Rows with >20% error and no documented cause are counted as UNEXPLAINED rather than given a guess. Explanations describe documented mechanisms, not proven attribution of every percentage point."),
    ("Known limitations", "Several explanation tags cite mechanisms (beam catalogue granularity, beam rebar ratio) verified by inspecting catalogue files and run outputs; the Hafez beam-layout assumption (one vs two directions) is NOT yet verified against the paper. Per-project figures are medians over observations, not summed masses, to avoid double counting option totals and components."),
    ("Sheets", "Summary | By_Source | By_Project | By_Material | By_Typology | Typology_x_Material | Observations | V52_Families | Excluded"),
]

# ----------------------------------------------------------------------------- write workbook
HEAD = PatternFill("solid", fgColor="1F3864")
wb = Workbook()
ws = wb.active
ws.title = "README"
ws.column_dimensions["A"].width = 22
ws.column_dimensions["B"].width = 140
for i, (a, b) in enumerate(readme, 1):
    ws.cell(i, 1, a).font = Font(bold=True)
    c = ws.cell(i, 2, b)
    c.alignment = Alignment(wrap_text=True, vertical="top")


def sheet(name, df, widths=None, wrap=("explanation",)):
    w = wb.create_sheet(name)
    cols = list(df.columns)
    for j, c in enumerate(cols, 1):
        h = w.cell(1, j, c)
        h.font = Font(bold=True, color="FFFFFF")
        h.fill = HEAD
        h.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            if isinstance(v, (np.floating, float)):
                v = None if (v is None or np.isnan(v)) else round(float(v), 4)
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.bool_,)):
                v = bool(v)
            c = w.cell(i, j, v)
            if cols[j - 1] in wrap:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    for j, c in enumerate(cols, 1):
        w.column_dimensions[get_column_letter(j)].width = 90 if c in wrap else min(max(12, len(str(c)) + 2), 34)
    w.freeze_panes = "A2"
    w.auto_filter.ref = w.dimensions


sheet("Summary", summary)
sheet("By_Source", by_source)
sheet("By_Project", proj)
sheet("By_Material", by_mat)
sheet("By_Typology", by_typ)
sheet("Typology_x_Material", tm)
sheet("Observations", obs, wrap=("explanation",))
sheet("V52_Families", fam_used, wrap=("compensated_simplification", "engineering_rationale"))
sheet("Excluded", excluded, wrap=("reason",))
wb.save(DEST)
print("saved", DEST)
print(summary.round(1).to_string(index=False))
print("projects", len(proj), "typologies", by_typ.typology.tolist())
print("explained rows:", int(d.explained.sum()), "of", len(d), "| unexplained:", int((~d.explained).sum()))
print(d[~d.explained].groupby(["source", "material"]).size().sort_values(ascending=False).head(15).to_string())
