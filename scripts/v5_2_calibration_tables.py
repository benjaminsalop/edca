"""Emit the definitive V5.2 calibration/professional-adjustment tables.

Three deliverables (pre-registration Amendment 01 A01.5):

  V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv   complete research/audit record --
      EVERY calibration family considered, including families retained at unity
  V5_2_FINAL_CALIBRATION_FACTOR_TABLE.md    the same, rendered
  V5_2_REPORT_CALIBRATION_TABLE.md          concise, report-ready subset

Every row carries its professional evidence source and range, its development /
holdout exposure, its error before and after, its relationship to the original
2026-08-07 calibration and to Codex V3/V4, and an explicit type:

  DIRECT PROFESSIONAL QUANTITY              a published quantity used as-is
  PROFESSIONALLY BOUNDED DEVELOPMENT CALIBRATION
                                            value chosen inside a range set by
                                            external professional evidence
  EMPIRICAL DEVELOPMENT CALIBRATION         no external range; fitted
  UNITY / NO ADJUSTMENT                     no adjustment applied
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/industry_calibration_v5_2"
MODELS = OUT / "V5_2_CALIBRATION_MODELS.json"

sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402

# ── Applicability metadata: material / component / system, per family ───────
APPLIES = {
    "floor_concrete_cip":       ("Concrete", "Floor slab", "Cast-in-place RC and precast floors (flat, two-way, solid, hollowcore, plank)"),
    "floor_concrete_flat":      ("Concrete", "Floor slab", "CIP flat plate / flat slab with drops"),
    "floor_concrete_twoway":    ("Concrete", "Floor slab", "CIP two-way slab on beams"),
    "floor_concrete_solid":     ("Concrete", "Floor slab", "CIP one-way solid slab"),
    "floor_concrete_composite": ("Concrete", "Floor slab", "Composite slab on profiled steel deck"),
    "floor_concrete_pt":        ("Concrete", "Floor slab", "Post-tensioned flat slab and PT slab on beams"),
    "floor_rebar_cip":          ("Reinforcement", "Floor slab", "Cast-in-place RC and precast floors"),
    "floor_rebar_flat":         ("Reinforcement", "Floor slab", "CIP flat plate / flat slab with drops"),
    "floor_rebar_twoway":       ("Reinforcement", "Floor slab", "CIP two-way slab on beams"),
    "floor_rebar_solid":        ("Reinforcement", "Floor slab", "CIP one-way solid slab"),
    "floor_rebar_composite":    ("Reinforcement", "Floor slab", "Composite slab on profiled steel deck"),
    "floor_rebar_pt":           ("Reinforcement", "Floor slab", "PT slabs (bonded mild reinforcement)"),
    "floor_pt":                 ("PT tendon", "Floor slab", "Unbonded post-tensioned slabs"),
    "floor_steel":              ("Structural steel", "Floor deck", "Profiled metal deck sheet"),
    "floor_timber":             ("Timber", "Floor panel", "CLT / NLT / LVL floor panels"),
    "floor_screed":             ("Screed", "Floor topping", "Screed and structural topping"),
    "beam_concrete":            ("Concrete", "Primary + secondary beams", "RC beams, all systems"),
    "beam_rebar":               ("Reinforcement", "Primary + secondary beams", "RC beams, all systems"),
    "beam_steel":               ("Structural steel", "Primary + secondary beams", "Steel beams, all systems"),
    "beam_timber":              ("Timber", "Primary + secondary beams", "Glulam / LVL beams"),
    "column_concrete":          ("Concrete", "Columns", "RC columns, all systems"),
    "column_rebar":             ("Reinforcement", "Columns", "RC columns, all systems"),
    "column_steel":             ("Structural steel", "Columns", "Steel columns, all systems"),
    "column_timber":            ("Timber", "Columns", "Glulam / LVL columns"),
    "lateral_concrete":         ("Concrete", "Lateral system / walls", "RC shear walls and cores"),
}

# ── Original (2026-08-07 Calibration_Industry.xlsx) fitted factors ──────────
# Read-only historical context.  Never used to choose a V5.2 value.
OG = {
    "floor_concrete_composite": ("composite_slab_concrete_general", 1.6463),
    "floor_concrete_cip":       ("rc_conventional_floor_concrete", 0.9351),
    "floor_concrete_flat":      ("rc_flat_plate_concrete_general", 1.0),
    "floor_concrete_twoway":    ("rc_two_way_slab_concrete", 0.8889),
    "floor_concrete_pt":        ("pt_flat_plate_concrete", 1.0),
    "floor_rebar_flat":         ("rc_flat_plate_lowrise_rebar", 0.9361),
    "floor_rebar_twoway":       ("rc_two_way_slab_rebar", 1.2812),
    "floor_rebar_pt":           ("pt_flat_plate_mild_rebar", 1.0),
    "floor_rebar_composite":    ("composite_floor_rebar_generic", 0.6013),
    "floor_pt":                 ("pt_flat_plate_tendon", 1.4003),
    "floor_steel":              ("metal_deck_general", 1.1039),
    "floor_timber":             ("clt_panel_generic_hybrid", 1.3584),
    "floor_screed":             ("timber_floor_screed_uk", 1.1458),
    "beam_concrete":            ("rc_two_way_beam_concrete", 0.9449),
    "beam_rebar":               ("(no OG beam-rebar family; rc_conventional_frame_package_rebar)", 1.8434),
    "beam_steel":               ("composite_primary_beam_uk", 0.7732),
    "beam_timber":              ("glulam_secondary_beam_lowrise", 1.3643),
    "column_concrete":          ("rc_column_lowrise_regular_concrete", 1.0),
    "column_rebar":             ("rc_column_lowrise_regular_rebar", 0.9333),
    "column_steel":             ("steel_floor_columns_general", 0.9345),
    "column_timber":            ("glulam_column_lowrise", 4.9614),
    "lateral_concrete":         ("rc_wall_seismic_frame_concrete", 1.0),
}

REPAIR_NOTE = {
    "beam_concrete": "V5.2 R-F established that the integral-band double-count Pass 2 cited is "
                     "unreachable (band candidates fail closed) and R-E removed the forced "
                     "secondary-beam line, so any part of the Pass-2 magnitude attributable to "
                     "those two mechanisms must not survive.",
    "beam_rebar":    "V5.2 R-C removed an exact 2.00x link over-count and R-D replaced a "
                     "hard-coded 400 mm stirrup leg with real section geometry. R-G "
                     "(longitudinal curtailment) was WITHDRAWN by Amendment 01, so a residual "
                     "factor here compensates a KNOWN, DISCLOSED simplification.",
    "floor_concrete_pt": "V5.2 R-B removed the inward rounding of the PT thickness grid that "
                         "Pass 2 cited as this factor's mechanism.",
    "column_concrete": "V5.2 R-A stopped EC2-detailed sections being issued for ACI-verified "
                       "projects, which was displacing ASCE column concrete by (350/457)^2.",
}


# Families whose factor exists ONLY to compensate a defect or simplification that
# is documented and still present in the analytical model.  These are NOT industry
# adjustments and must never be presented as such.
SIMPLIFICATION_COMPENSATORS = {
    "beam_rebar":    "peak-As applied over the full member length and links at the peak "
                     "spacing throughout; the R-G curtailment schedule was withdrawn by "
                     "Amendment 01 and is not implemented",
    "beam_concrete": "the governing-bay beam section is reused on every beam line rather "
                     "than sizing each line to its own tributary demand",
    "column_timber": "glulam columns are sized on axial strength only; sacrificial fire "
                     "charring depth and the coarser real section family are not modelled",
    "beam_timber":   "glulam beams are sized on strength only; vibration governance and "
                     "sacrificial charring depth are not modelled",
    "floor_screed":  "screed/topping thickness convention is not modelled per source",
}

# A factor is a DIRECT PROFESSIONAL ADJUSTMENT only when its value IS a published
# professional quantity used as-is, not a value selected inside a range by fitting.
DIRECT_PROFESSIONAL: dict[str, str] = {}


def typ(group: str, value: float, kind: str, lo: float, hi: float, neutral: float) -> str:
    """Four-way classification.

    DIRECT PROFESSIONAL QUANTITY            a published quantity used as-is, not fitted
    PROFESSIONALLY BOUNDED CALIBRATION      value selected inside an externally set range
    EMPIRICAL SIMPLIFICATION COMPENSATOR    no external range; compensates a known,
                                            documented model simplification
    UNITY / NO ADJUSTMENT                   no adjustment applied
    """
    if abs(value - neutral) < 1e-9:
        return "UNITY / NO ADJUSTMENT"
    if group in DIRECT_PROFESSIONAL:
        return "DIRECT PROFESSIONAL ADJUSTMENT"
    if group in SIMPLIFICATION_COMPENSATORS:
        return "EMPIRICAL SIMPLIFICATION COMPENSATOR"
    if kind == v52.X:
        # A value pinned exactly at a published quantity, not fitted within a range.
        return "PROFESSIONALLY BOUNDED CALIBRATION"
    return "EMPIRICAL SIMPLIFICATION COMPENSATOR"


def main() -> int:
    data = json.loads(MODELS.read_text())
    atoms = json.loads((OUT / "_v5_2_atoms.json").read_text())
    models = data.get("models") or {}
    if not models:
        print("No fitted model yet (development population empty). "
              "Re-run once development papers have been rerun.")
        return 1
    chosen_name = "C" if "C" in models else sorted(models)[0]
    model = models[chosen_name]
    params, split = model["params"], model["split"]
    limits = model["limits"]

    dev = [r for r in atoms if r["source"] not in v52.HOLDOUTS
           and r["source"] not in v52.A_PRIORI]
    hold = [r for r in atoms if r["source"] in v52.HOLDOUTS]
    neutral_all = {g: v52.BOUNDS[g][3] for g in v52.BOUNDS}

    def exposure(rows, group):
        """Rows whose prediction contains this calibration family at all."""
        out = []
        for r in rows:
            if any(v52.group_of(a, r, split) == group for a in r["atoms"]):
                out.append(r)
        return out

    def err(rows, p):
        if not rows:
            return None
        return statistics.median(abs((v52.predict(r, p, split) - r["reference_t"]) / r["reference_t"])
                                 for r in rows)

    header = [
        "calibration_family", "material", "component", "system_applicability",
        "adjustment_form", "raw_default_value", "final_v5_2_value",
        "effective_factor", "adjustment_type",
        "professional_evidence_source", "professional_evidence_range",
        "search_lower", "search_upper", "own_component_evidence_ratio",
        "own_component_evidence_rows",
        "development_papers_exposed", "development_observations_exposed",
        "holdout_papers_exposed", "holdout_observations_exposed",
        "development_mdape_before", "development_mdape_after",
        "holdout_mdape_before", "holdout_mdape_after",
        "compensated_simplification", "og_2026_08_07_family", "og_2026_08_07_factor",
        "v5_1_pass2_value", "relationship_to_v5_1_pass2",
        "codex_v3_v4_relationship", "confidence_transferability",
        "engineering_rationale", "v5_2_repair_interaction",
    ]

    v51 = json.loads((ROOT / "outputs/industry_calibration_v5_1_pass2/_models.json").read_text())
    v51_params = v51["models"]["C"]["params"]

    rows = []
    for group in sorted(v52.BOUNDS):
        form, lo, hi, neutral, kind, prange, mechanism, evidence = v52.BOUNDS[group]
        value = params.get(group, neutral)
        material, component, system = APPLIES.get(group, ("", "", ""))
        d_rows, h_rows = exposure(dev, group), exposure(hold, group)
        lim = limits.get(group, {})
        og_family, og_value = OG.get(group, ("(no OG counterpart)", ""))
        v51v = v51_params.get(group)
        if v51v is None:
            rel = "family not present in V5.1 Pass 2"
        elif abs(float(v51v) - value) < 1e-9:
            rel = "unchanged from V5.1 Pass 2"
        elif abs(value - neutral) < 1e-9:
            rel = f"V5.1 Pass 2 = {float(v51v):.4f}; RETIRED TO UNITY in V5.2"
        else:
            rel = f"V5.1 Pass 2 = {float(v51v):.4f}; re-evaluated to {value:.4f} in V5.2"
        rows.append({
            "calibration_family": group, "material": material, "component": component,
            "system_applicability": system,
            "adjustment_form": ("multiplier" if form == "multiplicative"
                                else "additive kg/m2 of floor area"),
            "raw_default_value": neutral, "final_v5_2_value": round(value, 4),
            "effective_factor": (round(value, 4) if form == "multiplicative"
                                 else f"+{value:.3f} kg/m2 (not a factor)"),
            "adjustment_type": typ(group, value, kind, lo, hi, neutral),
            "professional_evidence_source": evidence,
            "professional_evidence_range": prange,
            "search_lower": round(lim.get("lower", lo), 4),
            "search_upper": round(lim.get("upper", hi), 4),
            "own_component_evidence_ratio": (
                round(lim["dominant_median_ratio"], 4)
                if isinstance(lim.get("dominant_median_ratio"), (int, float))
                and lim["dominant_median_ratio"] == lim["dominant_median_ratio"] else ""),
            "own_component_evidence_rows": lim.get("dominant_rows", 0),
            "development_papers_exposed": "; ".join(sorted({r["source"] for r in d_rows})),
            "development_observations_exposed": len(d_rows),
            "holdout_papers_exposed": "; ".join(sorted({r["source"] for r in h_rows})),
            "holdout_observations_exposed": len(h_rows),
            "development_mdape_before": _pct(err(d_rows, neutral_all)),
            "development_mdape_after": _pct(err(d_rows, params)),
            "holdout_mdape_before": _pct(err(h_rows, neutral_all)),
            "holdout_mdape_after": _pct(err(h_rows, params)),
            "og_2026_08_07_family": og_family, "og_2026_08_07_factor": og_value,
            "v5_1_pass2_value": (round(float(v51v), 4) if v51v is not None else ""),
            "relationship_to_v5_1_pass2": rel,
            "codex_v3_v4_relationship":
                "Codex V3/V4 fitted factors were NOT used to choose any V5.2 analytical "
                "repair or any value in this table (Amendment 01 A01.4); V3/V4 appear only "
                "as historical context in the Phase-9 model comparison.",
            "confidence_transferability": _confidence(kind, value, neutral, d_rows, h_rows),
            "engineering_rationale": mechanism,
            "compensated_simplification": SIMPLIFICATION_COMPENSATORS.get(group, ""),
            "v5_2_repair_interaction": REPAIR_NOTE.get(group, ""),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    _write_md(rows, model, chosen_name, data)
    print(json.dumps({"families": len(rows),
                      "active": sum(1 for r in rows
                                    if r["adjustment_type"] != "UNITY / NO ADJUSTMENT"),
                      "model": chosen_name}, indent=2))
    return 0


def _pct(v):
    return "" if v is None else f"{v*100:.1f}%"


def _confidence(kind, value, neutral, d_rows, h_rows):
    if abs(value - neutral) < 1e-9:
        return "n/a (unity)"
    papers = len({r["source"] for r in d_rows})
    if kind == v52.X and papers >= 3:
        return "High - externally bounded and supported by 3+ development papers"
    if kind == v52.X:
        return f"Moderate - externally bounded but only {papers} development paper(s)"
    if papers >= 3:
        return "Moderate - no external range; fitted across 3+ development papers"
    return f"Low - no external range and only {papers} development paper(s)"


INDUSTRY_TYPES = ("DIRECT PROFESSIONAL ADJUSTMENT", "PROFESSIONALLY BOUNDED CALIBRATION")


def _write_report_tables(rows, active):
    """Two report-ready tables:
    (a) industry-supported only  -- direct professional + professionally bounded;
    (b) complete calibrated model -- the above PLUS the simplification compensators.
    """
    ind = [r for r in active if r["adjustment_type"] in INDUSTRY_TYPES]
    comp = [r for r in active if r["adjustment_type"] == "EMPIRICAL SIMPLIFICATION COMPENSATOR"]
    unity = [r for r in rows if r["adjustment_type"] == "UNITY / NO ADJUSTMENT"]

    a = ["# V5.2 industry-supported professional adjustments (report table)", "",
         "Adjustments whose value is supported by external professional/industry evidence: a "
         "published quantity used as-is (**direct professional adjustment**), or a value "
         "selected inside a range set by that evidence (**professionally bounded "
         "calibration**). Model-simplification compensators are deliberately excluded from "
         "this table and are reported separately in "
         "`V5_2_REPORT_COMPLETE_MODEL_TABLE.md`.", "",
         "| Family | Material / component | System applicability | Factor | Type | Professional evidence | Evidence range | Dev MdAPE before → after | Holdout MdAPE before → after | Confidence |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(ind, key=lambda x: x["calibration_family"]):
        a.append("| `{f}` | {m} / {c} | {s} | **{v}** | {t} | {e} | {rg} | {db} → {da} | {hb} → {ha} | {cf} |".format(
            f=r["calibration_family"], m=r["material"], c=r["component"],
            s=r["system_applicability"][:60], v=r["final_v5_2_value"],
            t=r["adjustment_type"].replace(" CALIBRATION", "").replace(" ADJUSTMENT", ""),
            e=r["professional_evidence_source"][:110], rg=r["professional_evidence_range"][:70],
            db=r["development_mdape_before"] or "—", da=r["development_mdape_after"] or "—",
            hb=r["holdout_mdape_before"] or "—", ha=r["holdout_mdape_after"] or "—",
            cf=r["confidence_transferability"].split(" - ")[0]))
    a += ["", f"**{len(ind)} industry-supported adjustments.** "
              f"{sum(1 for r in ind if r['adjustment_type'] == INDUSTRY_TYPES[0])} are direct "
              f"professional quantities; {sum(1 for r in ind if r['adjustment_type'] == INDUSTRY_TYPES[1])} "
              "are professionally bounded.", ""]
    (OUT / "V5_2_REPORT_INDUSTRY_SUPPORTED_TABLE.md").write_text("\n".join(a))

    b = ["# V5.2 complete calibrated model (report table)", "",
         "Every adjustment applied by the recommended V5.2 calibrated model, including the "
         "**model-simplification compensators**. A compensator is not an industry allowance: "
         "it corrects a documented simplification that remains present in the analytical "
         "model, and must be presented as such.", "",
         "| Family | Material / component | Factor | Type | Basis / compensated simplification | Dev MdAPE before → after |",
         "|---|---|---|---|---|---|"]
    for r in sorted(active, key=lambda x: (x["adjustment_type"], x["calibration_family"])):
        basis = (r["compensated_simplification"] or r["professional_evidence_range"])[:130]
        b.append("| `{f}` | {m} / {c} | **{v}** | {t} | {ba} | {db} → {da} |".format(
            f=r["calibration_family"], m=r["material"], c=r["component"],
            v=r["final_v5_2_value"], t=r["adjustment_type"], ba=basis,
            db=r["development_mdape_before"] or "—", da=r["development_mdape_after"] or "—"))
    b += ["", f"**{len(active)} active adjustments** ({len(ind)} industry-supported, "
              f"{len(comp)} simplification compensators). "
              f"**{len(unity)} of {len(rows)} families are retained at unity** and apply no "
              "adjustment; the complete record including those is "
              "`V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv`.", ""]
    (OUT / "V5_2_REPORT_COMPLETE_MODEL_TABLE.md").write_text("\n".join(b))


def _write_md(rows, model, name, data):
    lines = ["# V5.2 Final Calibration / Professional-Adjustment Table",
             "",
             f"Model **{name}**. Complete research record: every calibration family "
             "considered, including families retained at unity.",
             "",
             "Types: `DIRECT PROFESSIONAL QUANTITY` | "
             "`PROFESSIONALLY BOUNDED DEVELOPMENT CALIBRATION` | "
             "`EMPIRICAL DEVELOPMENT CALIBRATION` | `UNITY / NO ADJUSTMENT`.",
             ""]
    for r in rows:
        lines += [f"## `{r['calibration_family']}`  —  {r['adjustment_type']}", "",
                  f"- **Applies to:** {r['material']} / {r['component']} / {r['system_applicability']}",
                  f"- **Form:** {r['adjustment_form']}   **default** {r['raw_default_value']}   "
                  f"**final V5.2** {r['final_v5_2_value']}   (effective {r['effective_factor']})",
                  f"- **Professional evidence:** {r['professional_evidence_source']}",
                  f"- **Evidence range:** {r['professional_evidence_range']}",
                  f"- **Search window actually used:** {r['search_lower']} – {r['search_upper']} "
                  f"(own-component evidence ratio {r['own_component_evidence_ratio'] or 'n/a'} "
                  f"from {r['own_component_evidence_rows']} dominant rows)",
                  f"- **Development exposure:** {r['development_observations_exposed']} obs "
                  f"({r['development_papers_exposed'] or 'none'}) — "
                  f"MdAPE {r['development_mdape_before'] or 'n/a'} → {r['development_mdape_after'] or 'n/a'}",
                  f"- **Holdout exposure:** {r['holdout_observations_exposed']} obs "
                  f"({r['holdout_papers_exposed'] or 'none'}) — "
                  f"MdAPE {r['holdout_mdape_before'] or 'n/a'} → {r['holdout_mdape_after'] or 'n/a'}",
                  f"- **Original 2026-08-07 calibration:** {r['og_2026_08_07_family']} = "
                  f"{r['og_2026_08_07_factor']}",
                  f"- **V5.1 Pass 2:** {r['relationship_to_v5_1_pass2']}",
                  f"- **Confidence:** {r['confidence_transferability']}",
                  f"- **Rationale:** {r['engineering_rationale']}"]
        if r["v5_2_repair_interaction"]:
            lines.append(f"- **V5.2 repair interaction:** {r['v5_2_repair_interaction']}")
        lines.append("")
    (OUT / "V5_2_FINAL_CALIBRATION_FACTOR_TABLE.md").write_text("\n".join(lines))

    active = [r for r in rows if r["adjustment_type"] != "UNITY / NO ADJUSTMENT"]
    _write_report_tables(rows, active)
    rep = ["# V5.2 Recommended Professional Adjustments (report table)", "",
           "Only the adjustments recommended for the transfer report. The complete "
           "record, including every family retained at unity, is "
           "`V5_2_FINAL_CALIBRATION_FACTOR_TABLE.csv`.", "",
           "| Family | Material / component | Adjustment | Value | Type | Evidence | Confidence |",
           "|---|---|---|---|---|---|---|"]
    for r in active:
        rep.append(f"| `{r['calibration_family']}` | {r['material']} / {r['component']} | "
                   f"{r['adjustment_form']} | {r['final_v5_2_value']} | "
                   f"{r['adjustment_type']} | "
                   f"{r['professional_evidence_range'][:90]} | "
                   f"{r['confidence_transferability'].split(' - ')[0]} |")
    rep += ["", f"Families retained at unity (no adjustment): "
                f"{len(rows) - len(active)} of {len(rows)}.", ""]
    (OUT / "V5_2_REPORT_CALIBRATION_TABLE.md").write_text("\n".join(rep))


if __name__ == "__main__":
    raise SystemExit(main())
