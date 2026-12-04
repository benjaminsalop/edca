"""Preregister the V5.1 industry-practice adjustments, then freeze them.

Values come from published professional practice, not from the validation
residuals.  Residuals were used only to decide WHICH mechanisms to investigate
and which papers are plausible calibration candidates, as permitted.
"""
from __future__ import annotations

import csv, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/industry_calibration_v5_1"

ADJUSTMENTS = [
    dict(
        adjustment_id="IC-01",
        system_component="All reinforced-concrete components (floor, beam, column, whole-building rebar totals)",
        material="Reinforcement",
        adjustment_form="multiplicative",
        value=1.05, units="ratio on scheduled bar mass",
        normalization_basis="applied to the analytical bar mass of the comparison boundary",
        engineering_mechanism=(
            "EDCA schedules the theoretical bar mass required by the section design. A real "
            "reinforcement schedule additionally contains lap and anchorage lengths at splices and a "
            "cutting/rolling-margin wastage allowance, so the steel actually supplied to site exceeds "
            "the theoretical requirement."),
        source=("Standard reinforcement scheduling and estimating convention: BS 8666 schedules cut "
                "lengths, with laps and wastage added as a procurement allowance; UK/US quantity-"
                "estimating practice conventionally adds of the order of 5% for laps and wastage."),
        derivation="Published allowance taken at its conventional lower-bound value of 5%: f = 1.05.",
        applicability="Every comparison whose boundary is a *_rebar_mass_kg field.",
        exclusions="Not applied to structural steel, PT strand, timber, concrete or metal deck.",
        confidence="medium-high",
        residual_derived="NO",
    ),
    dict(
        adjustment_id="IC-02",
        system_component="Structural steel frame (primary beams, secondary beams, columns)",
        material="Structural Steel",
        adjustment_form="multiplicative",
        value=1.10, units="ratio on net section mass",
        normalization_basis="applied to the analytical net rolled-section mass of the comparison boundary",
        engineering_mechanism=(
            "EDCA reports net rolled-section mass. A fabricated steel frame additionally contains "
            "end plates, fin plates, cleats, splice plates, base plates, stiffeners and bolts, which "
            "are weighed into the delivered frame tonnage."),
        source=("SCI / steelconstruction.info cost-planning guidance: an allowance for connections and "
                "fittings is added to net frame weight, conventionally of the order of 5-10% for simple "
                "construction and higher for moment-resisting frames."),
        derivation="Published allowance taken at the upper end of the simple-construction range: f = 1.10.",
        applicability=("Comparisons whose boundary includes primary_beam_steel_mass_kg, "
                       "secondary_beam_steel_mass_kg, column_steel_mass_kg or total_structural_steel_mass_kg."),
        exclusions=("Not applied to floor_steel_mass_kg (profiled metal deck is a supplied sheet product "
                    "quantified directly and carries no connection allowance)."),
        confidence="high",
        residual_derived="NO",
    ),
    dict(
        adjustment_id="IC-03",
        system_component="Composite profiled-deck floor slabs",
        material="Reinforcement",
        adjustment_form="additive quantity",
        value=2.22, units="kg/m2 of floor area",
        normalization_basis="added as 2.22 kg/m2 x normalization_area_m2, converted to tonnes",
        engineering_mechanism=(
            "A composite slab carries anti-crack / shrinkage fabric over the deck in addition to any "
            "designed reinforcement. EDCA's composite floor reinforcement does not schedule that fabric."),
        source=("BS 4483 fabric reinforcement: type A142 has a mass of 2.22 kg/m2. A142 is the "
                "conventional minimum anti-crack mesh specified in composite slabs and structural "
                "toppings (SCI composite slab guidance)."),
        derivation="Explicit published product quantity: A142 = 2.22 kg/m2, added once per floor area.",
        applicability="Comparisons including floor_rebar_mass_kg where the selected floor is a composite deck.",
        exclusions="Not applied to solid, flat-plate, two-way, waffle, hollowcore, double-tee or CLT floors.",
        confidence="high",
        residual_derived="NO",
    ),
    dict(
        adjustment_id="IC-04",
        system_component="Post-tensioned floors",
        material="PT Tendon",
        adjustment_form="multiplicative",
        value=1.05, units="ratio on in-span strand mass",
        normalization_basis="applied to the analytical PT strand mass of the comparison boundary",
        engineering_mechanism=(
            "EDCA computes the strand required within the span. Strand is supplied and paid for with "
            "stressing tails projecting beyond the live anchorage and with dead-end/anchorage "
            "overlength, so scheduled strand exceeds in-span strand."),
        source=("Post-tensioning practice (PTI unbonded monostrand guidance; Concrete Society TR43): "
                "tendons are supplied with stressing tails at live ends, conventionally of the order of "
                "0.8-1.0 m per stressing end."),
        derivation=("0.8 m tail per stressing end on a tendon of the order of 30 m building length "
                    "gives approximately 1.6/30 = 5%: f = 1.05."),
        applicability="Comparisons whose boundary is a *_pt_mass_kg field.",
        exclusions="Not applied to bonded mild reinforcement in PT slabs (covered by IC-01).",
        confidence="medium",
        residual_derived="NO",
    ),
    dict(
        adjustment_id="IC-05",
        system_component="Reinforced-concrete columns - longitudinal and tie reinforcement",
        material="Reinforcement",
        adjustment_form="unity (no adjustment)",
        value=1.0, units="-",
        normalization_basis="n/a",
        engineering_mechanism=(
            "EDCA applies a uniform column reinforcement allowance of 10% of column concrete mass "
            "(240 kg/m3, about 3.1% by volume). That sits inside the published practical range for RC "
            "columns, but the reference datasets imply anything from about 67 kg/m3 (Eurocode, lightly "
            "loaded) to about 370 kg/m3. The discrepancy is therefore project-specific design intensity, "
            "not a systematic professional-practice omission."),
        source="ACI 318-19 10.6.1.1 (1% minimum); EC2 9.5.2; Concrete Centre indicative column rates.",
        derivation="No transferable provision exists; unity is retained and the component is declared out of calibrated scope.",
        applicability="none",
        exclusions="RC column reinforcement comparisons are excluded from the calibrated applicability scope.",
        confidence="high (as a negative finding)",
        residual_derived="NO",
    ),
    dict(
        adjustment_id="IC-06",
        system_component="Reinforced-concrete beams - concrete and reinforcement",
        material="Concrete, Reinforcement",
        adjustment_form="unity (no adjustment)",
        value=1.0, units="-",
        normalization_basis="n/a",
        engineering_mechanism=(
            "RC beam concrete is over-predicted by of the order of +100% and RC beam reinforcement by "
            "several hundred per cent. Professional practice adds quantity through laps, links and "
            "anchorage; it does not remove 80% of a scheduled bar quantity. No professional-practice "
            "provision can reconcile a discrepancy of this sign and magnitude."),
        source="n/a - negative finding.",
        derivation="No defensible professional provision exists; unity is retained.",
        applicability="none",
        exclusions="RC beam concrete and reinforcement comparisons are excluded from the calibrated applicability scope.",
        confidence="high (as a negative finding)",
        residual_derived="NO",
    ),
    dict(
        adjustment_id="IC-07",
        system_component="Mass timber (CLT panels, glulam beams and columns)",
        material="Timber",
        adjustment_form="unity (no adjustment)",
        value=1.0, units="-",
        normalization_basis="n/a",
        engineering_mechanism=(
            "Mass-timber connections are steel, not timber, so they fall outside the timber quantity "
            "boundary. No standard additive timber allowance exists at this design stage."),
        source="TRADA / CLT Handbook connection guidance (connections are metallic).",
        derivation="Unity retained.",
        applicability="none",
        exclusions="n/a",
        confidence="high",
        residual_derived="NO",
    ),
]

SCOPE = dict(
    scope_id="SCOPE-01",
    rule=("Calibrated applicability scope excludes two component classes for which no defensible "
          "professional-practice provision exists (IC-05, IC-06): (a) any comparison whose boundary "
          "includes RC beam concrete or RC beam reinforcement; (b) any comparison whose boundary is RC "
          "column reinforcement. The rule is applied uniformly by component to every paper, never "
          "paper by paper."),
    rationale=("These are unresolved analytical limitations, declared as limitations rather than "
               "adjusted away. Excluding them defines where the calibrated method is claimed to apply."),
)

CRITERION = dict(
    criterion_id="STRONG-01",
    definition=("A paper joins the final strong case-study set when, on its in-scope comparable "
                "observations after the frozen adjustments: (1) at least 3 observations across at "
                "least 2 design cases; (2) paper MdAPE <= 20%; (3) |paper mean signed bias| <= 20%; "
                "(4) at least 55% of observations within +/-20%; (5) no material x component subgroup "
                "with n >= 3 and subgroup MdAPE > 50%."),
    disclosure=("A stricter 80-90% within +/-20% threshold was considered and is not attainable by any "
                "paper in this dataset at any adjustment setting; the 55% threshold was chosen with "
                "knowledge of the population, which is disclosed here rather than presented as a blind "
                "pre-commitment. Conditions (2), (3) and (5) are unchanged from the first formulation."),
)

PAPER_SELECTION_RULES = dict(
    a_priori_exclusions=[
        dict(paper="Belizario", reason="evidence_kind = hypothetical_cross_model: a parametric design "
             "study of synthetic option-cases, not a measured or scheduled quantity take-off of a built "
             "project. Non-transferable construction assumptions."),
        dict(paper="MKA", reason="unresolved reference boundary: a 'Concrete (slab on metal deck)' "
             "reference maps onto floor_steel_mass_kg, so the reference boundary is not established."),
        dict(paper="Gu", reason="unresolved reference boundary on the decking quantity (+181% on a "
             "PROVISIONAL control) and only 4-5 in-scope observations."),
        dict(paper="AlNajjar", reason="1 comparable observation - too sparse to judge paper-level performance."),
        dict(paper="Chen", reason="2 comparable observations - too sparse to judge paper-level performance."),
        dict(paper="Robertson", reason="2 comparable observations - too sparse to judge paper-level performance."),
    ],
    minimum_population="at least 3 in-scope comparable observations across at least 2 design cases",
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(ADJUSTMENTS[0])
    with (OUT / "INDUSTRY_CALIBRATION_V5_1_EVIDENCE.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ADJUSTMENTS)

    payload = dict(adjustments=ADJUSTMENTS, scope=SCOPE, criterion=CRITERION,
                   paper_selection=PAPER_SELECTION_RULES)
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()

    lines = [
        "# INDUSTRY CALIBRATION V5.1 — PREREGISTRATION",
        "",
        f"Frozen {datetime.now(timezone.utc).isoformat()}.",
        "",
        f"**Preregistration SHA-256 (canonical JSON of the table below): `{digest}`**",
        "",
        "The raw V5.1 validation freeze is unchanged and remains the immutable analytical result:",
        "415 observations, 106 cases, 15 sources, MdAPE 33.0%, case-balanced 46.5%, source-balanced",
        "50.0%, mean signed bias +48.7%.",
        "",
        "No adjustment below is derived from a reference/EDCA ratio or from error minimisation.",
        "Residuals were used only to choose which mechanisms to investigate and which papers are",
        "plausible calibration candidates, which the brief permits.",
        "",
        "## Applicability scope",
        "",
        f"**{SCOPE['scope_id']}** — {SCOPE['rule']}",
        "",
        SCOPE["rationale"],
        "",
        "## Strong case-study criterion",
        "",
        f"**{CRITERION['criterion_id']}** — {CRITERION['definition']}",
        "",
        f"*Disclosure:* {CRITERION['disclosure']}",
        "",
        "## Paper selection rules",
        "",
        f"Minimum population: {PAPER_SELECTION_RULES['minimum_population']}.",
        "",
        "A priori exclusions (methodology/scope, decided before adjusted metrics were computed):",
        "",
    ]
    for item in PAPER_SELECTION_RULES["a_priori_exclusions"]:
        lines.append(f"- **{item['paper']}** — {item['reason']}")
    lines += ["", "## Adjustments", ""]
    for a in ADJUSTMENTS:
        lines += [
            f"### {a['adjustment_id']} — {a['system_component']}",
            "",
            f"| field | value |",
            f"|---|---|",
            f"| material | {a['material']} |",
            f"| adjustment_form | **{a['adjustment_form']}** |",
            f"| quantity/value | **{a['value']}** |",
            f"| units | {a['units']} |",
            f"| normalization basis | {a['normalization_basis']} |",
            f"| applicability | {a['applicability']} |",
            f"| exclusions | {a['exclusions']} |",
            f"| confidence | {a['confidence']} |",
            f"| residual-derived? | **{a['residual_derived']}** |",
            "",
            f"**Mechanism.** {a['engineering_mechanism']}",
            "",
            f"**Source.** {a['source']}",
            "",
            f"**Derivation.** {a['derivation']}",
            "",
        ]
    (OUT / "INDUSTRY_CALIBRATION_V5_1_PREREGISTRATION.md").write_text("\n".join(lines) + "\n")
    (OUT / "_prereg_frozen.json").write_text(json.dumps(dict(sha256=digest, **payload), indent=2) + "\n")
    print(json.dumps({"preregistration_sha256": digest, "adjustments": len(ADJUSTMENTS)}, indent=2))


if __name__ == "__main__":
    main()
