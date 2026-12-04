"""Final industry-derived quantity sweep on the frozen 421-observation population.

Externally specified rules are applied EXACTLY as given.  Nothing is fitted,
tuned or optimised, and no endpoint of a professional range is selected using a
validation residual: where a rule is a range, the low and high endpoints are
carried through as separate models.  A rule is applied only where the frozen
case actually satisfies its stated applicability boundary; otherwise it is
retained in the register as externally supported but not evaluable.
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
CAL = ROOT / "outputs/industry_calibration_v5_2"
VAL = ROOT / "outputs/validation_v5_2"

sys.path.insert(0, str(ROOT))
from scripts import v5_2_calibrate as v52  # noqa: E402

ATOMS = json.loads((CAL / "_v5_2_atoms.json").read_text())
MODEL_C = json.loads((CAL / "V5_2_CALIBRATION_MODELS.json").read_text())["models"]["C"]
FULL, SPLIT = MODEL_C["params"], MODEL_C["split"]
NEUTRAL = {g: v52.BOUNDS[g][3] for g in v52.BOUNDS}
COMPENSATORS = {"beam_concrete", "column_timber"}
BOUNDED = {g for g, v in FULL.items() if abs(v - NEUTRAL[g]) > 1e-9} - COMPENSATORS

STEEL_DENSITY = 7850.0
CONCRETE_DENSITY = 2400.0
G = 9.81

# ── external constants, verbatim ─────────────────────────────────────────────
CLT_DENSITY = 470.0                       # rule 1  Stora Enso / KLH
COL_RHO = {"low": 0.035, "high": 0.040}   # rule 5  Concrete Centre Concept (internal / edge)
HC_150_SWT = {"low": 2.48, "high": 2.95}  # rule 6  Milbank 150 mm, kN/m2
SCREED_DENSITY = {"low": 2000.0, "high": 2200.0}          # rule 11 Tarmac
COMPOSITE_MESH_RATIO = {"low": 0.002, "high": 0.004}      # rule 13 SCI unpropped / propped
PT_TENDON_KGM2 = {"low": 3.5, "high": 11.7}               # rule 3  range only (not indexed)
PT_MILD_KGM2 = {"low": 14.0, "high": 27.0}                # rule 4  range only (not indexed)


def groups(a):
    return {v52.group_of(k, a, SPLIT) for k in a["atoms"]}


def clt_thickness(a):
    m = re.search(r"\((\d+)\s*mm\s*CLT\)", a["component"], re.I)
    return int(m.group(1)) / 1000.0 if m else None


# assembly lookup for quantities the atom record does not carry
_TABLES: dict[str, pd.DataFrame] = {}


def assembly(a, field):
    p = a["output_file"]
    if p not in _TABLES:
        _TABLES[p] = pd.read_csv(ROOT / p, low_memory=False).set_index("assembly_id")
    try:
        v = _TABLES[p].loc[int(a["assembly_id"]), field]
    except Exception:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def deck_kg_m2(a):
    return assembly(a, "floor_steel_mass_kg") and None  # placeholder, unused


# ── rule applicability ───────────────────────────────────────────────────────
def rule_rows():
    """Return {rule_id: [observation ...]} for rules whose boundary is satisfied."""
    r = collections.defaultdict(list)
    for a in ATOMS:
        g = groups(a)
        fv = (a["floor_variant"] or "").lower()
        if clt_thickness(a) is not None and a["source"] == "Warneford" and a["area_m2"]:
            r["1_clt"].append(a)
        if g == {"column_rebar"} and assembly(a, "column_concrete_mass_kg"):
            r["5_rc_column_rho"].append(a)
        if g == {"floor_concrete_solid"} and "fpmccann_hc_150" in fv:
            r["6_hollowcore_milbank"].append(a)          # OUT OF BOUNDARY: not Milbank
        if g == {"floor_screed"} and assembly(a, "floor_screed_mass_kg"):
            r["11_screed"].append(a)
        if g == {"floor_rebar_composite"}:
            r["13_composite_mesh"].append(a)
        if g == {"floor_steel"} and "comflor" in fv:
            r["14_deck_profile"].append(a)
        if g == {"floor_pt"}:
            r["3_pt_tendon"].append(a)
        if g == {"floor_rebar_pt"}:
            r["4_pt_mild"].append(a)
    return r


RR = rule_rows()

# Rules included in Model I: boundary genuinely satisfied by the frozen case.
IN_MODEL_I = {"1_clt", "5_rc_column_rho", "11_screed", "13_composite_mesh", "14_deck_profile"}


def industry_quantity(a, end: str):
    """Externally derived quantity for this row, or None if no rule applies."""
    g = groups(a)
    if clt_thickness(a) is not None and a["source"] == "Warneford" and a["area_m2"]:
        return clt_thickness(a) * a["area_m2"] * CLT_DENSITY / 1000.0
    if g == {"column_rebar"}:
        conc = assembly(a, "column_concrete_mass_kg")
        if conc:
            gross_v = conc / CONCRETE_DENSITY
            return COL_RHO[end] * gross_v * STEEL_DENSITY / 1000.0
    if g == {"floor_screed"}:
        t = assembly(a, "floor_screed_volume_m3")
        if t and a["area_m2"]:
            return t * SCREED_DENSITY[end] / 1000.0
    if g == {"floor_rebar_composite"}:
        d = assembly(a, "floor_slab_depth_m")
        if d is None:
            d = 0.080                       # ComFlor 80 above-profile depth, catalogue
        if a["area_m2"]:
            return COMPOSITE_MESH_RATIO[end] * d * a["area_m2"] * STEEL_DENSITY / 1000.0
    if g == {"floor_steel"} and "comflor" in (a["floor_variant"] or "").lower():
        sheet = 10.8487                     # ComFlor 80, 0.9 mm gauge, manufacturer table
        if a["area_m2"]:
            return sheet * a["area_m2"] / 1000.0
    return None


def predict(a, params, industry=False, end="low", compensators=False):
    if industry:
        q = industry_quantity(a, end)
        if q is not None:
            return q
    p = dict(NEUTRAL)
    if params:
        p.update(params)
    if compensators:
        p.update({g: FULL[g] for g in COMPENSATORS})
    return v52.predict(a, p, SPLIT)


def block(rows, **kw):
    if not rows:
        return None
    ape, sgn = [], []
    per_p, per_c = collections.defaultdict(list), collections.defaultdict(list)
    for a in rows:
        ref = float(a["reference_t"])
        s = (predict(a, **kw) - ref) / ref
        ape.append(abs(s)); sgn.append(s)
        per_p[a["source"]].append(abs(s)); per_c[a["case_id"]].append(abs(s))
    return dict(n=len(rows), obs=statistics.median(ape),
                case=statistics.fmean(statistics.median(v) for v in per_c.values()),
                paper=statistics.fmean(statistics.median(v) for v in per_p.values()),
                bias=statistics.fmean(sgn),
                w10=statistics.fmean(x <= .10 for x in ape),
                w20=statistics.fmean(x <= .20 for x in ape),
                w30=statistics.fmean(x <= .30 for x in ape))


def main() -> int:
    dev = [a for a in ATOMS if a["source"] not in v52.HOLDOUTS
           and a["source"] not in v52.A_PRIORI]
    hold = [a for a in ATOMS if a["source"] in v52.HOLDOUTS]

    bounded_only = {g: FULL[g] for g in BOUNDED}
    MODELS = [
        ("Raw V5.2", dict(params=None)),
        ("Current professionally bounded", dict(params=bounded_only)),
        ("Current complete calibrated", dict(params=FULL)),
        ("Codex EV-01 only", dict(params=None, industry=False)),   # replaced below
        ("Model I  (industry-derived, LOW)", dict(params=None, industry=True, end="low")),
        ("Model I  (industry-derived, HIGH)", dict(params=None, industry=True, end="high")),
        ("Model IC (Model I LOW + compensators)",
         dict(params=None, industry=True, end="low", compensators=True)),
        ("Model IC (Model I HIGH + compensators)",
         dict(params=None, industry=True, end="high", compensators=True)),
    ]

    # EV-01-only model: CLT rule alone
    def ev01(a, **_):
        t = clt_thickness(a)
        if t is not None and a["source"] == "Warneford" and a["area_m2"]:
            return t * a["area_m2"] * CLT_DENSITY / 1000.0
        return v52.predict(a, NEUTRAL, SPLIT)

    def block_ev01(rows):
        ape, sgn = [], []
        per_p, per_c = collections.defaultdict(list), collections.defaultdict(list)
        for a in rows:
            ref = float(a["reference_t"]); s = (ev01(a) - ref) / ref
            ape.append(abs(s)); sgn.append(s)
            per_p[a["source"]].append(abs(s)); per_c[a["case_id"]].append(abs(s))
        return dict(n=len(rows), obs=statistics.median(ape),
                    case=statistics.fmean(statistics.median(v) for v in per_c.values()),
                    paper=statistics.fmean(statistics.median(v) for v in per_p.values()),
                    bias=statistics.fmean(sgn),
                    w10=statistics.fmean(x <= .10 for x in ape),
                    w20=statistics.fmean(x <= .20 for x in ape),
                    w30=statistics.fmean(x <= .30 for x in ape))

    results = []
    for name, kw in MODELS:
        if name == "Codex EV-01 only":
            results.append((name, block_ev01(ATOMS), block_ev01(dev), block_ev01(hold)))
        else:
            results.append((name, block(ATOMS, **kw), block(dev, **kw), block(hold, **kw)))

    # ── per-rule register ────────────────────────────────────────────────────
    REGISTER = [
        ("1  CLT panel mass", "Stora Enso CLT technical brochure; KLH Building Physics",
         "470 kg/m3 at 12% moisture (thickness x area x density)", "1_clt", "EVALUATED", ""),
        ("2  PT slab overall depth", "Concrete Centre, 'High tension', Figure 1",
         "depth by span and imposed load", None, "NOT EVALUABLE",
         "Figure 1 is a span/imposed-load indexed chart. The numeric table is not held here and "
         "the frozen observation carries no span or imposed-load index, so no applicable value "
         "can be read. Not approximated."),
        ("3  PT tendon intensity", "Concrete Centre, 'High tension', Figure 1",
         "3.5-11.7 kg/m2 across documented spans/loads", "3_pt_tendon", "SENSITIVITY ONLY",
         "The aggregate range is known but not the span/load index needed to select within it, "
         "so the boundary is not satisfied. Reported as a low/high band, excluded from Model I."),
        ("4  PT mild reinforcement", "Concrete Centre, 'High tension', Figure 1",
         "14-27 kg/m2 mesh + loose rebar", "4_pt_mild", "SENSITIVITY ONLY",
         "Same index limitation as rule 3. Reported as a low/high band, excluded from Model I."),
        ("5  RC column reinforcement", "Concrete Centre Concept",
         "3.5% internal / 4.0% edge of gross column area", "5_rc_column_rho", "EVALUATED (BAND)",
         "Gross column geometry is recoverable from the frozen assembly, but internal/edge "
         "position is not, so both endpoints are carried as low/high. No endpoint selected."),
        ("6  Hollowcore self-weight", "Milbank manufacturer data",
         "150 mm = 2.48 / 2.95 kN/m2; +50 mm topping = 3.68 / 4.17 / 4.66", "6_hollowcore_milbank",
         "OUT OF BOUNDARY", "The only 150 mm hollowcore in the population is an FP McCann unit "
         "(fpmccann_hc_150, 2.360 kN/m2) with a 60 mm topping, not a Milbank unit with 50 mm. "
         "Manufacturer and topping both differ, so the stated boundary is not satisfied. "
         "Evaluated as a diagnostic sensitivity only; excluded from Model I."),
        ("7  Waffle slab void volume", "Manufacturer / IStructE mould data",
         "exact mould depth / grid / topping", None, "NOT EVALUABLE",
         "No waffle-slab observation is scored in the frozen population (0 rows). No generic "
         "multiplier was substituted."),
        ("8  Steel connections and fittings", "SteelConstruction.info / SCI cost planning",
         "+5-10%; checkpoints 1.05 / 1.075 / 1.10", None, "NOT EVALUABLE",
         "Zero applicable rows. All 8 structural-steel observations are profiled metal deck, "
         "which the rule excludes; the 21 member-steel rows are removed from the scored "
         "population by the validation-independence rule leakage_excluded_steel_column_selection."),
        ("9  Steel-frame quantity envelope", "SCI P449",
         "beam/column/bracing kg/m2 by building height", None, "DIAGNOSTIC ONLY",
         "Declared by the rule as a professional range, not a replacement. No case boundary and "
         "building class match exactly, so it is not applied."),
        ("10 Mass-timber concrete topping", "WoodWorks",
         "explicit topping thickness x concrete density; 1.5-3.0 in is a boundary", None,
         "NOT EVALUABLE",
         "No scored observation carries an explicit topping thickness. MKA Design A's Topping "
         "Slab reference is excluded from the scored population on the reference side."),
        ("11 Screed installed mass", "Tarmac Topflow Screed A Eco data sheet",
         "2000 kg/m3 dry - 2200 kg/m3 wet x specified thickness", "11_screed", "EVALUATED (BAND)",
         "Screed volume is present in the frozen assembly. NOTE: the catalogue screed depth for "
         "this variant equals the CLT panel thickness (0.120 m), which is more likely a "
         "catalogue artefact than a specified screed. Reported, and flagged."),
        ("12 Composite slab ponding", "SCI P300 / SMD White Book",
         "+0.7*delta thickness when delta > h/10", None, "NOT EVALUABLE",
         "Deck deflection delta and slab depth h are not both recorded for any scored row."),
        ("13 Composite slab reinforcement", "SCI P359 / composite slab guidance",
         "0.2% above-profile area unpropped; 0.4% propped", "13_composite_mesh",
         "EVALUATED (BAND)",
         "Above-profile depth is known from the deck product (ComFlor 80, 80 mm). Propping "
         "status is not recorded, so both endpoints are carried. No endpoint selected."),
        ("14 Profiled metal deck mass", "Tata Steel ComFlor manual",
         "ComFlor 80 at 0.9 mm gauge = 10.8487 kg/m2", "14_deck_profile", "EVALUATED (NO-OP)",
         "Profile and gauge are both present, and EDCA already uses the manufacturer sheet mass "
         "verbatim. Applying the rule changes nothing."),
    ]

    reg_rows = []
    for rid, source, value, key, status, note in REGISTER:
        rows = RR.get(key, []) if key else []
        if rows:
            raw = statistics.median(float(a["raw_ape"]) for a in rows)
            def adj(end):
                out = []
                for a in rows:
                    ref = float(a["reference_t"])
                    q = industry_quantity(a, end)
                    if q is None:          # sensitivity-only rules
                        if key == "3_pt_tendon":
                            q = PT_TENDON_KGM2[end] * a["area_m2"] / 1000.0
                        elif key == "4_pt_mild":
                            q = PT_MILD_KGM2[end] * a["area_m2"] / 1000.0
                        elif key == "6_hollowcore_milbank":
                            q = (HC_150_SWT[end] * 1000 / G) * a["area_m2"] / 1000.0
                        else:
                            continue
                    out.append(abs((q - ref) / ref))
                return statistics.median(out) if out else None
            lo, hi = adj("low"), adj("high")
            band = (f"{lo*100:.1f}%" if lo is not None else "—") + (
                f" / {hi*100:.1f}%" if hi is not None and abs((hi or 0) - (lo or 0)) > 1e-12 else "")
            delta = (f"{(lo-raw)*100:+.1f} pp" if lo is not None else "—") + (
                f" / {(hi-raw)*100:+.1f} pp" if hi is not None and abs((hi or 0)-(lo or 0)) > 1e-12 else "")
        else:
            raw, band, delta = None, "—", "—"
        reg_rows.append(dict(rule=rid, external_source=source, exact_external_value=value,
                             applicable_rows=len(rows), status=status,
                             raw_error_on_affected_rows=(f"{raw*100:.1f}%" if raw is not None else "—"),
                             industry_adjusted_error=band, delta_error=delta, note=note))

    with (CAL / "V5_2_INDUSTRY_RULE_REGISTER.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg_rows[0]))
        w.writeheader(); w.writerows(reg_rows)

    # per-source effect of Model I (low) vs raw
    per_source = []
    for s in sorted({a["source"] for a in ATOMS}):
        rows = [a for a in ATOMS if a["source"] == s]
        r0 = statistics.median(float(a["raw_ape"]) for a in rows)
        r1 = statistics.median(abs((predict(a, None, industry=True, end="low") - float(a["reference_t"]))
                                   / float(a["reference_t"])) for a in rows)
        r2 = statistics.median(abs((predict(a, None, industry=True, end="high") - float(a["reference_t"]))
                                   / float(a["reference_t"])) for a in rows)
        per_source.append(dict(source=s, n=len(rows), raw_mdape=f"{r0*100:.1f}%",
                               model_I_low=f"{r1*100:.1f}%", model_I_high=f"{r2*100:.1f}%",
                               delta_low=f"{(r1-r0)*100:+.1f} pp", delta_high=f"{(r2-r0)*100:+.1f} pp"))
    with (CAL / "V5_2_INDUSTRY_SWEEP_BY_SOURCE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_source[0])); w.writeheader(); w.writerows(per_source)

    payload = {"models": [{"model": n,
                           "all": a, "development": d, "holdout": h}
                          for n, a, d, h in results],
               "rule_register": reg_rows, "by_source": per_source}
    (CAL / "V5_2_INDUSTRY_SWEEP.json").write_text(json.dumps(payload, indent=2) + "\n")

    def fmt(b):
        return ("—" if b is None else
                f"{b['obs']*100:6.1f}% {b['case']*100:6.1f}% {b['paper']*100:6.1f}% "
                f"{b['bias']*100:+7.1f}% {b['w10']*100:5.1f}% {b['w20']*100:5.1f}% {b['w30']*100:5.1f}%")
    print(f"{'model':40s} | {'ALL (421)':^52s}")
    print(f"{'':40s} | {'obs':>6s} {'case':>6s} {'paper':>6s} {'bias':>7s} {'±10':>5s} {'±20':>5s} {'±30':>5s}")
    for n, a, d, h in results:
        print(f"{n:40s} | {fmt(a)}")
    print()
    for scope, idx in (("DEVELOPMENT", 2), ("HOLDOUT", 3)):
        print(f"--- {scope} ---")
        for r in results:
            print(f"{r[0]:40s} | {fmt(r[idx])}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
