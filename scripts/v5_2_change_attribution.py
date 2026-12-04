"""Phase 6 — attribute every material V5.1 -> V5.2 observation change (>5%).

Attribution is mechanical, not narrative: each observation's V5.1 and V5.2
selected assembly are compared field by field, and the change is assigned to the
repair whose signature it carries.  Signatures:

  code_family_repair (R-A)      the selected column/floor family changed from an
                                ec_* to an aci_* concrete member (or vice versa)
  pt_floor (R-B)                the selected PT floor family's thickness changed
  link_calculation (R-C)        beam rebar changed while beam concrete did not
  stirrup_geometry (R-D)        (reported jointly with R-C -- both act only on
                                link steel and cannot be separated from output
                                quantities alone; the register records the pair)
  beam_count (R-E)              secondary-beam mass went to zero
  integral_band_volume (R-F)    beam concrete changed with no section change
  longitudinal_reinforcement    (R-G withdrawn: must never appear)
  restored_analytical_coverage  V5.1 had no prediction, V5.2 has one
  crosswalk_correction          the reference/field mapping changed (R-H..R-K)
  multiple_repair_interaction   more than one signature present
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V51 = ROOT / "outputs/validation_v5_1_workbook/V5_1_validation_comparisons_corrected.csv"
V52 = ROOT / "outputs/validation_v5_2/V5_2_validation_comparisons.csv"
OUT = ROOT / "outputs/validation_v5_2/V5_2_CHANGE_ATTRIBUTION.csv"
CORR = ROOT / "outputs/validation_v5_2/V5_2_CROSSWALK_CORRECTIONS.csv"
THRESHOLD = 0.05


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path, key="observation_id"):
    with path.open(encoding="utf-8-sig") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def thickness_token(variant: str) -> str:
    v = (variant or "").lower()
    for part in v.replace("-", "_").split("_"):
        if part.endswith("in") or part.endswith("mm"):
            return part
    return ""


def attribute(a: dict, b: dict, repaired: set[str]) -> tuple[str, str]:
    """Return (category, evidence)."""
    sig, why = [], []
    a_pred, b_pred = num(a.get("prediction_t")), num(b.get("prediction_t"))

    if b.get("crosswalk_repair"):
        sig.append("crosswalk_correction")
        why.append(f"crosswalk repair {b['crosswalk_repair']}")
    if a_pred is None and b_pred is not None:
        sig.append("restored_analytical_coverage")
        why.append(f"V5.1 status '{a.get('status')}' -> V5.2 comparable")
    if a_pred is not None and b_pred is None:
        sig.append("coverage_lost")
        why.append(f"V5.1 comparable -> V5.2 '{b.get('status')}'")

    fa, fb = a.get("floor_variant", ""), b.get("floor_variant", "")
    ca, cb = a.get("column_variant", ""), b.get("column_variant", "")
    ba, bb = a.get("beam_variant", ""), b.get("beam_variant", "")

    def cross_code(x, y):
        x, y = (x or "").lower(), (y or "").lower()
        return (x.startswith("ec_") and y.startswith("aci_")) or \
               (x.startswith("aci_") and y.startswith("ec_")) or \
               (x.startswith("ec_") and y.startswith("aisc_")) or \
               (x.startswith("ec_") and not y.startswith("ec_") and y != "") or \
               (y.startswith("ec_") and not x.startswith("ec_") and x != "")

    if cross_code(ca, cb) or cross_code(fa, fb):
        sig.append("code_family_repair")
        why.append(f"column {ca or '-'} -> {cb or '-'}; floor {fa or '-'} -> {fb or '-'}")
    if "pt" in (fa + fb).lower() and fa != fb and \
            thickness_token(fa) != thickness_token(fb):
        sig.append("pt_floor")
        why.append(f"PT thickness {thickness_token(fa) or '-'} -> {thickness_token(fb) or '-'}")

    fields = set((b.get("output_fields") or "").split("+"))
    beam_rebar = {"primary_beam_rebar_mass_kg", "secondary_beam_rebar_mass_kg"} & fields
    beam_conc = {"primary_beam_concrete_mass_kg", "secondary_beam_concrete_mass_kg"} & fields
    if beam_rebar and ba == bb and a_pred and b_pred and abs(b_pred - a_pred) / a_pred > THRESHOLD:
        sig.append("link_calculation_and_stirrup_geometry")
        why.append("beam reinforcement changed with an unchanged beam section (R-C + R-D)")
    if beam_conc and ba == bb and a_pred and b_pred and abs(b_pred - a_pred) / a_pred > THRESHOLD:
        sig.append("integral_band_volume_or_beam_count")
        why.append("beam concrete changed with an unchanged beam section")
    if "secondary_beam" in (b.get("output_fields") or "") and not (b.get("beam_variant") or ""):
        sig.append("beam_count")
        why.append("secondary-beam contribution removed")

    if not sig:
        if a_pred is not None and b_pred is not None and a_pred and \
                abs(b_pred - a_pred) / a_pred > THRESHOLD:
            return "unattributed_selection_change", (
                f"floor {fa} -> {fb}; beam {ba} -> {bb}; column {ca} -> {cb}")
        return "no_material_change", ""
    if len(sig) > 1:
        return "multiple_repair_interaction", "; ".join(f"{s}: {w}" for s, w in zip(sig, why))
    return sig[0], why[0]


def v51_variants() -> dict:
    """V5.1's published comparison CSV carries no variant columns; recover them
    by joining assembly_id back to the V5.1 raw run summary it names."""
    import pandas as pd
    cache, out = {}, {}
    with V51.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            path = r.get("output_file") or ""
            if not path or not r.get("assembly_id"):
                continue
            if path not in cache:
                fp = ROOT / path
                if not fp.exists():
                    cache[path] = None
                else:
                    cache[path] = pd.read_csv(fp, low_memory=False).set_index("assembly_id")
            table = cache[path]
            if table is None:
                continue
            try:
                row = table.loc[int(float(r["assembly_id"]))]
            except (KeyError, ValueError, TypeError):
                continue
            if hasattr(row, "iloc") and getattr(row, "ndim", 1) > 1:
                row = row.iloc[0]
            out[r["observation_id"]] = {k: ("" if pd.isna(row.get(k)) else str(row.get(k)))
                                        for k in ("floor_variant", "beam_variant", "column_variant")}
    return out


def rerun_cases() -> set[str]:
    import json as _json
    cases = set()
    for m in (ROOT / "outputs/validation_v5_2/raw_runs").glob("*.manifest.json"):
        rec = _json.loads(m.read_text())
        if rec.get("exit_status") == 0:
            cases.add(rec["case"])
    return cases


def main() -> int:
    a_rows, b_rows = load(V51), load(V52)
    variants = v51_variants()
    for oid, r in a_rows.items():
        r.update(variants.get(oid, {}))
    done = rerun_cases()
    repaired = set()
    if CORR.exists():
        with CORR.open(encoding="utf-8-sig") as f:
            repaired = {r["case_id"] for r in csv.DictReader(f)}

    out = []
    for oid, b in b_rows.items():
        a = a_rows.get(oid)
        if a is None:
            continue
        if b["status"] == "case_not_yet_rerun_under_v5_2" or b["case_id"] not in done:
            continue
        ap, bp = num(a.get("prediction_t")), num(b.get("prediction_t"))
        if ap is None and bp is None:
            continue
        if ap is not None and bp is not None:
            if ap == 0 or abs(bp - ap) / abs(ap) <= THRESHOLD:
                continue
        category, evidence = attribute(a, b, repaired)
        if category == "no_material_change":
            continue
        out.append(dict(
            observation_id=oid, source=b["source"], case_id=b["case_id"],
            component=b["component"], material=b["material"],
            reference_t=b["reference_t"],
            v5_1_prediction_t=a.get("prediction_t"), v5_2_prediction_t=b.get("prediction_t"),
            change_pct=(round((bp - ap) / ap * 100, 2) if (ap and bp) else ""),
            v5_1_ape=a.get("ape"), v5_2_ape=b.get("ape"),
            v5_1_status=a.get("status"), v5_2_status=b.get("status"),
            attribution=category, evidence=evidence,
            v5_1_floor_variant=a.get("floor_variant"), v5_2_floor_variant=b.get("floor_variant"),
            v5_1_column_variant=a.get("column_variant"), v5_2_column_variant=b.get("column_variant"),
            v5_1_beam_variant=a.get("beam_variant"), v5_2_beam_variant=b.get("beam_variant"),
        ))
    out.sort(key=lambda r: (r["source"], r["case_id"], r["component"]))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["observation_id"])
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    print(json.dumps({"changed_observations": len(out),
                      "by_attribution": Counter(r["attribution"] for r in out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
