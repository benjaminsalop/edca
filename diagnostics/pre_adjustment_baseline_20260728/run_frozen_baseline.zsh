#!/usr/bin/env zsh
# Clean, all-controls, unadjusted baseline runner.  Do not add factors here.
set -euo pipefail
repo="${0:A:h:h:h}"
cd "$repo"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
out_root="$repo/outputs/frozen_baseline_${timestamp}"
[[ ! -e "$out_root" ]] || { print -u2 "REFUSE: output root already exists: $out_root"; exit 2; }
mkdir -p "$out_root/logs" "$out_root/cases"
print "git commit: $(git rev-parse HEAD)"
print "git dirty status:"; git status --short
PYTHONPATH=. python -c 'import edca_code; print("edca_code:", edca_code.__file__)'
PYTHONPATH=. python diagnostics/pre_adjustment_baseline_20260728/build_expected_case_inventory.py
PYTHONPATH=. python diagnostics/pre_adjustment_baseline_20260728/build_scope_baseline.py
PYTHONPATH=. python -c 'import json; p="calibration_specs/secondary_beam_quantity_calibration_spec.json"; d=json.load(open(p)); assert not d.get("activated") and d.get("fitted_coefficient") is None, "non-neutral secondary calibration spec"; print("empirical calibration factors: neutral/disabled")'
[[ -f diagnostics/secondary_framing_closure_20260728/AUTHORITATIVE_VALIDATION_POPULATION.csv ]] || { print -u2 "missing authoritative population"; exit 2; }
[[ -f diagnostics/secondary_framing_closure_20260728/VALIDATION_EXCLUSION_MAPPING.csv ]] || { print -u2 "missing exclusion mapping"; exit 2; }
while IFS=$'\t' read -r case_id control; do
  print "Running $case_id"
  PYTHONPATH=. python edca_code/scripts/run_edca.py --control "$control" \
    --systems inputs/canonical/floor_variants.parquet inputs/canonical/beam_variants.parquet inputs/canonical/column_variants.parquet inputs/canonical/lateral_variants.parquet \
    --materials inputs/canonical/materials.csv --occupancies inputs/canonical/occupancies.csv \
    --out "$out_root/cases/$case_id" --summary-only --no-plots >"$out_root/logs/$case_id.log" 2>&1
done < <(tail -n +2 diagnostics/pre_adjustment_baseline_20260728/EXPECTED_CASE_INVENTORY.tsv)
PYTHONPATH=. python diagnostics/pre_adjustment_baseline_20260728/finalize_case_run_manifest.py "$out_root"
cp diagnostics/secondary_framing_closure_20260728/VALIDATION_EXCLUSION_MAPPING.csv "$out_root/VALIDATION_EXCLUSION_MAPPING.csv"
cp diagnostics/secondary_framing_closure_20260728/AUTHORITATIVE_VALIDATION_POPULATION.csv "$out_root/SCOPE_MAPPING_SNAPSHOT.csv"
print "Production complete and case manifest validated: $out_root"
print "Return this output root to Codex for fresh-output observation extraction; no stale EDCA quantities are copied into a numerical baseline."
