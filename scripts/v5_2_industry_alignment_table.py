"""V5.2 FINAL calibration-to-industry alignment table.

Every multiplier is converted into the physical units the external evidence uses,
then compared with that evidence.  A professional source is credited with
prescribing a value ONLY where it genuinely does; a fitted multiplier whose
resulting physical quantity lands inside an independently published range is
labelled "PROFESSIONALLY BOUNDED - calibrated value aligns with external range",
never "the source prescribes this factor".

No fitting, no optimisation, no methodology change.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "outputs/industry_calibration_v5_2"

V = "WITHIN INDUSTRY RANGE"
PB = "PROFESSIONALLY BOUNDED - calibrated value aligns with external range"
DM = "DIRECT MATCH / DIRECT PROFESSIONAL RULE"
PA = "PARTIALLY ALIGNED / RANGE OVERLAP"
OUT = "OUTSIDE INDUSTRY RANGE"
NC = "NOT DIRECTLY COMPARABLE"
NB = "NO EXTERNAL NUMERICAL BENCHMARK"

COLS = ["family", "final_edca_adjustment", "adjustment_classification",
        "raw_edca_physical_quantity", "calibrated_edca_physical_quantity",
        "external_benchmark_or_range", "external_source", "applicability_boundary",
        "alignment_verdict", "evidence_strength", "comments"]

ROWS = [
    # ── active adjustments ───────────────────────────────────────────────────
    dict(family="CLT direct quantity rule (supersedes floor_timber on explicit-thickness rows)",
         final_edca_adjustment="quantity replacement: explicit panel thickness x area x 470 kg/m3",
         adjustment_classification="DIRECT PROFESSIONAL QUANTITY RULE",
         raw_edca_physical_quantity="1002.9 t on all five rows (a 120 mm KLH panel selected and "
                                    "scaled) = 58.8 kg/m2 regardless of the declared panel",
         calibrated_edca_physical_quantity="120 mm -> 56.4 kg/m2 (962.7 t); 200 mm -> 94.0 kg/m2 "
                                           "(1604.6 t)",
         external_benchmark_or_range="470 kg/m3 installed CLT density at 12% moisture content",
         external_source="Stora Enso CLT technical brochure; KLH Building Physics",
         applicability_boundary="rows with an explicit declared panel thickness and a recoverable "
                                "floor area (5 Warneford rows)",
         alignment_verdict=DM,
         evidence_strength="High - published material density used verbatim, no fitting",
         comments="The only genuine direct professional quantity in the programme. Error on the "
                  "five rows falls 36.8% -> 1.1%. It also removes a representational failure: "
                  "EDCA has no 200 mm CLT product, so no multiplier could ever have recovered "
                  "those rows."),
    dict(family="floor_concrete_solid",
         final_edca_adjustment="x0.8267 multiplier",
         adjustment_classification="PROFESSIONALLY BOUNDED EMPIRICAL CALIBRATION",
         raw_edca_physical_quantity="slab depth median 180 mm (range 100-250 mm), n=83",
         calibrated_edca_physical_quantity="slab depth median 148.8 mm (range 82.8-206.7 mm)",
         external_benchmark_or_range="one-way / two-way slab depth span/28 to span/36, i.e. about "
                                     "+/-15% about the mid-band depth",
         external_source="Concrete Centre, Economic Concrete Frame Elements; IStructE EC2 Manual "
                         "preliminary slab depths",
         applicability_boundary="CIP one-way solid slabs at ordinary office/residential spans",
         alignment_verdict=PB,
         evidence_strength="Moderate - external range bounds the depth band, the exact "
                           "multiplier was development-fitted inside it",
         comments="149 mm sits at the shallow end of ordinary practice for the spans in this "
                  "corpus but remains inside the span/28-span/36 envelope. The source bounds the "
                  "depth, it does not prescribe 0.8267."),
    dict(family="floor_concrete_twoway",
         final_edca_adjustment="x0.86 multiplier",
         adjustment_classification="PROFESSIONALLY BOUNDED EMPIRICAL CALIBRATION",
         raw_edca_physical_quantity="slab depth median 200 mm (range 200-279 mm), n=17",
         calibrated_edca_physical_quantity="slab depth median 172 mm (range 172-240 mm)",
         external_benchmark_or_range="two-way slab depth span/28 to span/36",
         external_source="Concrete Centre, Economic Concrete Frame Elements; IStructE EC2 Manual",
         applicability_boundary="CIP two-way slabs on beams",
         alignment_verdict=PB,
         evidence_strength="Moderate - external depth band, fitted point inside it",
         comments="172 mm is thin for a two-way slab at the longer spans in this corpus and sits "
                  "near the lower edge of the envelope. Flagged rather than smoothed."),
    dict(family="floor_pt",
         final_edca_adjustment="x1.36 multiplier",
         adjustment_classification="PROFESSIONALLY BOUNDED EMPIRICAL CALIBRATION",
         raw_edca_physical_quantity="PT tendon 8.57 kg/m2 (range 6.56-10.00), n=3",
         calibrated_edca_physical_quantity="PT tendon 11.66 kg/m2 (range 8.93-13.60)",
         external_benchmark_or_range="unbonded PT flat slab tendons 3.5-11.7 kg/m2 across "
                                     "documented spans and imposed loads",
         external_source="The Concrete Centre, 'High tension', Figure 1; PTI unbonded monostrand "
                         "practice; Concrete Society TR43",
         applicability_boundary="unbonded PT flat slabs; the published figure is indexed by span "
                                "and imposed load, which this population does not carry",
         alignment_verdict=PB,
         evidence_strength="Moderate - both raw and calibrated medians fall inside the published "
                           "range, but the span/load index needed to pick the exact table value "
                           "is unavailable",
         comments="Calibrated median 11.66 kg/m2 sits at the very top of the 3.5-11.7 band and "
                  "the upper range value (13.60) exceeds it. Mechanism (stressing tails, "
                  "anchorages, tendon-spacing rounding) is professionally supported; the "
                  "magnitude is fitted."),
    dict(family="floor_rebar_flat",
         final_edca_adjustment="x0.8622 multiplier",
         adjustment_classification="EMPIRICAL CALIBRATION - OUTSIDE INDUSTRY RANGE",
         raw_edca_physical_quantity="79.2 kg/m3 of slab concrete (21.1 kg/m2), n=15",
         calibrated_edca_physical_quantity="68.3 kg/m3 of slab concrete (18.2 kg/m2)",
         external_benchmark_or_range="in-situ flat slab reinforcement approximately 100-130 kg/m3 "
                                     "(two-way 90-130 kg/m3)",
         external_source="Concrete Centre indicative slab reinforcement rates",
         applicability_boundary="CIP flat plate / flat slab with drops",
         alignment_verdict=OUT,
         evidence_strength="Low for the direction of travel - the published range does not "
                           "support reducing this quantity",
         comments="IMPORTANT CORRECTION. EDCA's RAW value (79.2 kg/m3) is ALREADY BELOW the "
                  "published 100-130 kg/m3 band, and the fitted x0.8622 moves it further out to "
                  "68.3 kg/m3. The Concrete Centre range was cited in the calibration as this "
                  "factor's mechanism, but the resulting physical quantity does not lie inside "
                  "it, so the factor must NOT be described as professionally bounded. It "
                  "improves the residual against these particular references while moving the "
                  "physical quantity away from published practice."),
    dict(family="floor_rebar_pt",
         final_edca_adjustment="x1.26 multiplier",
         adjustment_classification="EMPIRICAL CALIBRATION - PARTIAL EXTERNAL ALIGNMENT ONLY",
         raw_edca_physical_quantity="36.0 kg/m3 of slab concrete (7.78 kg/m2), n=5",
         calibrated_edca_physical_quantity="45.3 kg/m3 of slab concrete (9.80 kg/m2)",
         external_benchmark_or_range="PT slab mesh + loose rebar 14-27 kg/m2; ACI 318-19 8.6.2.3 "
                                     "minimum bonded reinforcement",
         external_source="The Concrete Centre, 'High tension', Figure 1; ACI 318-19; TR43",
         applicability_boundary="unbonded PT slabs; the published figure is indexed by span and "
                                "imposed load",
         alignment_verdict=PA,
         evidence_strength="Moderate - direction of travel is professionally supported, "
                           "magnitude is fitted and still short of the published band",
         comments="The adjustment moves the quantity toward the published 14-27 kg/m2 band but "
                  "stops well below it at 9.80 kg/m2. Direction correct, magnitude insufficient "
                  "relative to the external evidence; not tuned further."),
    dict(family="beam_concrete",
         final_edca_adjustment="x0.5143 multiplier",
         adjustment_classification="EMPIRICAL CALIBRATION / MODEL-SIMPLIFICATION COMPENSATOR",
         raw_edca_physical_quantity="0.087 m3 of beam concrete per m2 of floor (range "
                                    "0.062-0.169), n=68",
         calibrated_edca_physical_quantity="0.045 m3/m2 (range 0.032-0.087)",
         external_benchmark_or_range="no authoritative beam-only concrete rate was established; "
                                     "published guidance gives whole-frame concrete volumes, not "
                                     "a separable beam component",
         external_source="-",
         applicability_boundary="RC beams, all systems",
         alignment_verdict=NB,
         evidence_strength="None external - fitted on development papers only",
         comments="This is a MODEL-SIMPLIFICATION COMPENSATOR, not an industry allowance. It "
                  "corrects EDCA reusing the governing-bay beam section on every beam line. Must "
                  "not be presented as a professional adjustment."),
    dict(family="column_timber",
         final_edca_adjustment="x1.36 multiplier",
         adjustment_classification="EMPIRICAL CALIBRATION / MODEL-SIMPLIFICATION COMPENSATOR",
         raw_edca_physical_quantity="5.01 kg/m2 of floor (range 2.52-13.55), n=34",
         calibrated_edca_physical_quantity="6.82 kg/m2 (range 3.42-18.43)",
         external_benchmark_or_range="no published glulam column mass-per-floor-area rate; "
                                     "fire charring depth is code-defined (EN 1995-1-2) but "
                                     "EDCA does not model it",
         external_source="-",
         applicability_boundary="glulam / LVL columns",
         alignment_verdict=NB,
         evidence_strength="None external - fitted on development papers only",
         comments="Compensates two unmodelled effects: sacrificial fire-charring depth and the "
                  "coarser real section family. Not an industry allowance."),
    dict(family="floor_timber (retained where the CLT rule does not apply)",
         final_edca_adjustment="x1.05 multiplier",
         adjustment_classification="PROFESSIONALLY BOUNDED EMPIRICAL CALIBRATION",
         raw_edca_physical_quantity="43.9 kg/m2 (range 32.9-87.3), i.e. about 93 mm equivalent "
                                    "CLT at 470 kg/m3, n=66",
         calibrated_edca_physical_quantity="46.1 kg/m2, about 98 mm equivalent",
         external_benchmark_or_range="vibration, not strength, commonly governs mass-timber floor "
                                     "depth at office spans, giving deeper panels than a strength "
                                     "design",
         external_source="CLT Handbook; TRADA guidance",
         applicability_boundary="CLT / NLT / LVL floor panels WITHOUT an explicit declared "
                                "thickness; superseded by the CLT direct rule where thickness is "
                                "declared",
         alignment_verdict=PB,
         evidence_strength="Moderate - mechanism well supported, magnitude fitted",
         comments="Retained only where the direct CLT quantity rule cannot be applied. Where "
                  "thickness is declared, the direct rule supersedes it."),
    # ── unity families with an external benchmark ────────────────────────────
    dict(family="beam_rebar  (UNITY - KNOWN UNRESOLVED LIMITATION)",
         final_edca_adjustment="x1.0000 - no adjustment applied",
         adjustment_classification="UNCALIBRATED KNOWN LIMITATION",
         raw_edca_physical_quantity="250.0 kg/m3 of beam concrete (range 52.0-250.0), n=42; "
                                    "= about 3.2% of gross beam section",
         calibrated_edca_physical_quantity="250.0 kg/m3 - unchanged",
         external_benchmark_or_range="ACI 318-19 9.6.1 minimum flexural reinforcement and the "
                                     "practical congestion limit of about 4% of gross section; "
                                     "ordinary gravity beams sit far below the upper limit",
         external_source="ACI 318-19; EC2 9.2.1.3 curtailment",
         applicability_boundary="RC beams, all systems",
         alignment_verdict=OUT,
         evidence_strength="High that the quantity is too large; no authoritative typical-rate "
                           "table was established for the exact benchmark",
         comments="EDCA applies peak As over the full member length and links at the peak "
                  "spacing throughout, producing about 3.2% of gross section - near the "
                  "practical congestion maximum - on ordinary gravity beams. Own-component "
                  "evidence across 7 beam-dominated development rows gives 0.2497, i.e. about "
                  "4x over-prediction, and beam-rebar-dominated rows read 395.2% MdAPE both raw "
                  "and calibrated. The paper-balanced objective is nearly blind to these rows, "
                  "so the fit retires the factor to unity. BEAM REINFORCEMENT IS REPORTED AS "
                  "UNCALIBRATED and must not be used as a predictive estimate."),
    dict(family="column_rebar  (UNITY)",
         final_edca_adjustment="x1.0000 - no adjustment applied",
         adjustment_classification="UNITY / NO ADJUSTMENT",
         raw_edca_physical_quantity="240.0 kg/m3 of gross column concrete (range 108-305), "
                                    "= 3.06% of gross section, n=74",
         calibrated_edca_physical_quantity="240.0 kg/m3 - unchanged",
         external_benchmark_or_range="Concrete Centre Concept: 3.5% internal / 4.0% edge columns; "
                                     "ACI 318-19 10.6.1.1: 1% minimum, 8% maximum",
         external_source="Concrete Centre Concept; ACI 318-19",
         applicability_boundary="RC columns, all systems",
         alignment_verdict=V,
         evidence_strength="High - EDCA's uniform intensity sits inside the code range and just "
                           "below the Concept internal-column value",
         comments="REPORTABLE AS INDEPENDENTLY PLAUSIBLE BUT NOT CALIBRATED. Left at unity by "
                  "the complexity penalty despite own-component evidence of "
                  "1.4545 (45% under-prediction against these references). Physically the "
                  "quantity is defensible: 3.06% vs the Concept 3.5% internal figure. Testing "
                  "the Concept 3.5% rule directly was near-neutral (+0.6 pp) and improved the "
                  "UCSB holdout case from 29.4% to 2.5%; not adopted because column position "
                  "(internal vs edge) is not recoverable and no endpoint may be residual-selected."),
    dict(family="floor_steel (profiled metal deck) (UNITY)",
         final_edca_adjustment="x1.0000 - no adjustment applied",
         adjustment_classification="UNITY / NO ADJUSTMENT (industry rule already implemented)",
         raw_edca_physical_quantity="10.8487 kg/m2 on every deck row, n=8",
         calibrated_edca_physical_quantity="10.8487 kg/m2 - unchanged",
         external_benchmark_or_range="ComFlor 80 at 0.9 mm gauge = 10.8487 kg/m2",
         external_source="Tata Steel ComFlor manual (manufacturer profile/gauge table)",
         applicability_boundary="exact profile and gauge known",
         alignment_verdict=DM,
         evidence_strength="High - manufacturer table value used verbatim by the analytical model",
         comments="ALREADY IMPLEMENTED. EDCA reads the manufacturer sheet mass directly, so the "
                  "industry rule is a strict no-op. Residual error on these rows (8.9% median) "
                  "lies on the reference side, not in the deck quantity."),
    dict(family="floor_rebar_composite (UNITY)",
         final_edca_adjustment="+0.0 kg/m2 additive - no adjustment applied",
         adjustment_classification="UNITY / NO ADJUSTMENT",
         raw_edca_physical_quantity="7.38 kg/m2 (63.6 kg/m3 of above-profile concrete), n=5",
         calibrated_edca_physical_quantity="7.38 kg/m2 - unchanged",
         external_benchmark_or_range="BS 4483 anti-crack fabric A142 = 2.22 kg/m2, A193 = 3.02 "
                                     "kg/m2; SCI minimum mesh 0.2% unpropped / 0.4% propped of "
                                     "above-profile concrete area",
         external_source="BS 4483; SCI P359 / composite slab guidance",
         applicability_boundary="composite slabs; propping status required to select 0.2% vs 0.4%",
         alignment_verdict=NC,
         evidence_strength="High for the mesh minimum, but it is not the same quantity",
         comments="The SCI figure is a MINIMUM MESH requirement, not a total reinforcement "
                  "quantity, so it is not directly comparable with EDCA's total. Substituting it "
                  "was tested and rejected - see the inactive-rule register."),
]

INACTIVE = [
    dict(rule="Steel connections and fittings, +5-10% (checkpoints 1.05 / 1.075 / 1.10)",
         source="SteelConstruction.info / SCI cost planning",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="Zero applicable rows. All eight structural-steel observations are profiled "
                "metal deck, which the rule excludes; the 21 member-steel rows are removed from "
                "the scored population by the validation-independence rule "
                "leakage_excluded_steel_column_selection. The value was not altered."),
    dict(rule="Composite slab mesh, 0.2% unpropped / 0.4% propped of above-profile area",
         source="SCI P359 / composite slab guidance",
         status="TESTED BUT REJECTED",
         detail="Applied to the 5 composite reinforcement rows it raised median error from 0.2% "
                "to 66-83%. EDCA is already near-exact on these rows. The SCI figure is a "
                "minimum mesh requirement, not a total reinforcement quantity; using it as a "
                "replacement misreads the source."),
    dict(rule="Manufacturer profiled deck mass (profile + gauge)",
         source="Tata Steel ComFlor manual",
         status="ALREADY IMPLEMENTED",
         detail="EDCA uses ComFlor 80 at 0.9 mm = 10.8487 kg/m2 verbatim. Applying the rule is a "
                "strict no-op (delta 0.0 pp)."),
    dict(rule="PT professional table quantities (slab depth, tendon kg/m2, mild rebar kg/m2)",
         source="The Concrete Centre, 'High tension', Figure 1",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="Figure 1 is indexed by span and imposed load. The frozen observations carry "
                "neither index, and the numeric table is not held here, so no applicable value "
                "can be read. Slab depth was not evaluated at all; tendon (3.5-11.7 kg/m2) and "
                "mild rebar (14-27 kg/m2) were reported only as aggregate-range sensitivities "
                "and excluded from any adopted model. Not approximated."),
    dict(rule="RC column reinforcement, 3.5% internal / 4.0% edge",
         source="Concrete Centre Concept",
         status="TESTED BUT REJECTED (retained as a diagnostic)",
         detail="Gross column geometry is recoverable but internal/edge position is not, so no "
                "endpoint could be selected without using residuals. Applied at 3.5% the effect "
                "was near-neutral overall (+0.6 pp) yet improved the UCSB holdout case from "
                "29.4% to 2.5%; at 4.0% it was clearly worse (+15.6 pp). Not adopted. EDCA's "
                "existing 3.06% already sits inside the ACI 1-8% range."),
    dict(rule="Hollowcore manufacturer self-weight (150 mm = 2.48 / 2.95 kN/m2; +50 mm topping "
              "= 3.68 / 4.17 / 4.66)",
         source="Milbank manufacturer data",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="The only 150 mm hollowcore in the population is an FP McCann unit "
                "(fpmccann_hc_150, 2.360 kN/m2) with a 60 mm topping, not a Milbank unit with a "
                "50 mm topping. Manufacturer and topping thickness both differ, so the stated "
                "boundary is not satisfied. Evaluated as an out-of-boundary diagnostic only "
                "(-4.0 to -19.5 pp on 3 rows); not adopted."),
    dict(rule="Screed / topping installed density, 2000-2200 kg/m3 x specified thickness",
         source="Tarmac Topflow Screed A Eco data sheet",
         status="TESTED BUT REJECTED",
         detail="Applied to the 2 screed rows it raised median error from 30.9% to 45.4-60.0%. "
                "It also rests on a catalogue screed depth (0.120 m) that exactly equals the CLT "
                "panel thickness, which is more likely a catalogue artefact than a specification. "
                "EDCA's implied 1800 kg/m3 density is below the Tarmac range, but the thickness "
                "input is not trustworthy enough to act on."),
    dict(rule="Mass-timber concrete topping, explicit thickness x density (WoodWorks 1.5-3.0 in "
              "is a boundary, not a fitted thickness)",
         source="WoodWorks",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="No scored observation carries an explicit topping thickness. MKA Design A's "
                "Topping Slab reference is excluded on the reference side."),
    dict(rule="Composite slab ponding, +0.7*delta when delta > h/10",
         source="SCI P300 / SMD White Book",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="Deck deflection delta and slab depth h are not both recorded for any scored row."),
    dict(rule="Waffle slab mould void volume",
         source="Manufacturer / IStructE mould data",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="No waffle-slab observation is scored in the frozen population. No generic "
                "multiplier was substituted."),
    dict(rule="Steel-frame quantity envelope by building height",
         source="SCI P449",
         status="EXTERNALLY SUPPORTED BUT NOT EVALUABLE ON THIS VALIDATION POPULATION",
         detail="Declared by the rule itself as a professional range and diagnostic, not a "
                "replacement. No case boundary and building class match exactly."),
]


def main() -> int:
    with (CAL / "V5_2_FINAL_CALIBRATION_INDUSTRY_ALIGNMENT_TABLE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(ROWS)
    with (CAL / "V5_2_INACTIVE_INDUSTRY_RULE_STATUS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(INACTIVE[0]))
        w.writeheader()
        w.writerows(INACTIVE)

    m = json.loads(Path("/tmp/final_metrics.json").read_text())
    L = ["# V5.2 FINAL — calibration-to-industry alignment", "",
         "The frozen final model is the V5.2 calibrated model with the **direct CLT quantity "
         "rule** (explicit thickness x area x 470 kg/m3) superseding `floor_timber` x1.05 on the "
         "rows where a panel thickness is declared. `floor_timber` x1.05 is retained only where "
         "the direct rule cannot be applied. No further fitting.", "",
         "## Frozen final metrics", "",
         "| scope | n | obs MdAPE | case-balanced | source-balanced | signed bias | ±10% | ±20% | ±30% |",
         "|---|---|---|---|---|---|---|---|---|"]
    for scope in ("all", "development", "holdout"):
        b = m[scope]
        L.append(f"| {scope} | {b['n']} | {b['obs']*100:.1f}% | {b['case']*100:.1f}% | "
                 f"{b['paper']*100:.1f}% | {b['bias']*100:+.1f}% | {b['w10']*100:.1f}% | "
                 f"{b['w20']*100:.1f}% | {b['w30']*100:.1f}% |")
    L += ["", "## Alignment table", ""]
    for r in ROWS:
        L += [f"### {r['family']}", "",
              f"- **Final EDCA adjustment:** {r['final_edca_adjustment']}",
              f"- **Classification:** {r['adjustment_classification']}",
              f"- **Raw EDCA physical quantity:** {r['raw_edca_physical_quantity']}",
              f"- **Calibrated EDCA physical quantity:** {r['calibrated_edca_physical_quantity']}",
              f"- **External benchmark / range:** {r['external_benchmark_or_range']}",
              f"- **External source:** {r['external_source']}",
              f"- **Applicability boundary:** {r['applicability_boundary']}",
              f"- **Alignment verdict:** **{r['alignment_verdict']}**",
              f"- **Evidence strength:** {r['evidence_strength']}",
              f"- **Comments:** {r['comments']}", ""]
    L += ["## Externally supported rules not active in the final model", "",
          "| rule | source | status | detail |", "|---|---|---|---|"]
    for r in INACTIVE:
        L.append(f"| {r['rule']} | {r['source']} | **{r['status']}** | {r['detail']} |")
    L += ["", "## Verdict summary", "", "| verdict | families |", "|---|---|"]
    from collections import Counter
    for k, v in Counter(r["alignment_verdict"] for r in ROWS).most_common():
        L.append(f"| {k} | {v} |")
    L += ["", "Two verdicts deserve explicit attention in the report:", "",
          "- **`floor_rebar_flat` is OUTSIDE the industry range.** Its raw physical quantity "
          "(79.2 kg/m3) is already below the published 100-130 kg/m3 band and the fitted x0.8622 "
          "moves it further out to 68.3 kg/m3. The Concrete Centre range was cited as this "
          "factor's mechanism but does not contain the resulting quantity, so it must not be "
          "described as professionally bounded.",
          "- **`beam_rebar` is OUTSIDE the industry range at unity.** About 3.2% of gross beam "
          "section, near the practical congestion maximum, on ordinary gravity beams. Reported "
          "as uncalibrated.", ""]
    (CAL / "V5_2_FINAL_CALIBRATION_INDUSTRY_ALIGNMENT_TABLE.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"alignment_rows": len(ROWS), "inactive_rules": len(INACTIVE),
                      "verdicts": dict(Counter(r["alignment_verdict"] for r in ROWS))}, indent=2))
    return 0


if __name__ == "__main__":
    from collections import Counter
    raise SystemExit(main())
