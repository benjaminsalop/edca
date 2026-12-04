"""Freeze candidate inputs/sets before any V5.1 validation output is generated."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edca_code.scripts.core.parse import ControlFile
from edca_code.scripts.core.spans import resolve_span_values
from edca_code.scripts.core.loads import build_load_context
from edca_code.scripts.run_edca import _load_component_catalog, resolve_code_family

OUT = ROOT / "outputs/validation_v5_1"
RECOVERY = ROOT / "outputs/01a04d7e-5fd3-7180-b7cb-105cd44c60a8/compatibility_recovery/recovery_data.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls():
    # Only case IDs are read. No residual/quantity participates in this step.
    meta = json.loads(RECOVERY.read_text())
    cases = sorted({p["case"] for p in meta["projects"] + meta["prediction_only"] if p.get("case")})
    paths = list((ROOT / "setup/control_files").rglob("control_file_*.yaml"))
    byname = {}
    for p in paths:
        byname.setdefault(p.stem.lower().replace("control_file_", ""), []).append(p)
    result, missing = {}, {}
    for case in cases:
        if case.startswith("hart_"):
            base = case.removesuffix("_rc").removesuffix("_timber")
            exact = ROOT / "setup/control_files/hart" / f"control_file_{base}_PROVISIONAL.yaml"
            if exact.exists():
                result[case] = exact
                continue
        names = [case.lower(), case.lower()+"_provisional"]
        if case.startswith("hart_"):
            names += [case.removesuffix("_rc").lower()+"_provisional"]
        hits = []
        for name in names:
            hits.extend(byname.get(name, []))
        hits = sorted(set(hits))
        if len(hits) == 1:
            result[case] = hits[0]
        else:
            missing[case] = [str(p.relative_to(ROOT)) for p in hits]
    return result, missing


def main():
    selected, missing = controls()
    if missing:
        print(json.dumps({"control_resolution_required": missing}, indent=2))
        return 2
    frozen_path = OUT / "PRE_RUN_FREEZE.json"
    if frozen_path.exists():
        raise RuntimeError("Freeze already exists; do not overwrite a pre-run record")
    records = []
    generated = []
    for case, control in selected.items():
        cf = ControlFile.from_path(control)
        resolve_code_family(cf)
        spans = resolve_span_values(cf, SimpleNamespace(no_sweep=True))
        loads, _, _ = build_load_context(cf, ROOT/"inputs/canonical/occupancies.csv")
        sx = sy = max(spans)
        if cf.one_way_irregular and cf.one_way_beam_min_span and cf.one_way_slab_min_span:
            sx, sy = cf.one_way_beam_min_span, cf.one_way_slab_min_span
        count = 0
        for component in ("floor", "beam"):
            span, trib = (sy, sx) if component == "floor" else (sx, sy)
            df = _load_component_catalog(canonical_dir=ROOT/"inputs/canonical", component=component,
                unit_filter=cf.unit, design_context=dict(span_m=span, tributary_width_m=trib,
                    sdl_kpa=float(loads.get("max_sdl", 0) or 0), ll_kpa=float(loads.get("max_ll", 0) or 0)))
            if "generation_basis" in df:
                subset = df[df.generation_basis.notna()].copy()
                subset.insert(0, "freeze_case_id", case)
                generated.extend(json.loads(subset.to_json(orient="records")))
                count += len(subset)
        records.append(dict(case=case, control_file=str(control.relative_to(ROOT)), control_sha256=sha(control),
                            span_x_m=sx, span_y_m=sy, loads=loads, generated_count=count))
        print(json.dumps({"frozen_case":case,"generated":count}), flush=True)
    candidates = OUT / "FROZEN_GENERATED_CANDIDATES.json"
    candidates.write_text(json.dumps(generated, indent=2)+"\n")
    files = list((ROOT/"edca_code/scripts").rglob("*.py"))
    files += list((ROOT/"inputs/canonical").glob("*.parquet"))
    files += list((ROOT/"inputs/canonical").glob("*.csv"))
    files += list((ROOT/"inputs/canonical").glob("*.yaml"))
    files += list((ROOT/"inputs/validation").glob("*.csv"))
    files += list((ROOT/"inputs/reference_workbooks").glob("*.xlsx"))
    files += [RECOVERY]
    files += [OUT/"INDEPENDENT_ACI_RC_PT_DESIGN_SPACE_SPECIFICATION.md", OUT/"V5_1_RELEASE_RULES.md",
              OUT/"FINAL_LEAKAGE_DISPOSITION.json", OUT/"FINAL_LEAKAGE_SCAN_EVIDENCE.json",
              ROOT/"scripts/prepare_v5_1_release.py", ROOT/"scripts/run_v5_1_release.py", candidates]
    record = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), revision="V5.1 raw analytical",
                  calibration_requested=False, validation_results_inspected=False,
                  scope="All validation-corpus controls: general component loading and RC floor integrity affect the whole dependency set",
                  cases=records, sha256={str(p.relative_to(ROOT)):sha(p) for p in files})
    frozen_path.write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps({"freeze":str(frozen_path),"cases":len(records),"candidate_rows":len(generated)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
