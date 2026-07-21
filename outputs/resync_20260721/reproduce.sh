#!/bin/bash
# Clean-checkout reproduction for the 2026-07-21 validation-closure resync.
# Run from anywhere; resolves the repo root from this script's own location.
#
# Exit status: 0 only if the test suite passed AND every one of the 19
# controls ran to completion AND the mapping rebuild succeeded. A nonzero
# exit means at least one required stage failed -- check
# outputs/resync_reproduction/status.csv and outputs/resync_reproduction/logs/
# for which one.
cd "$(dirname "$0")/../.." || exit 1
REPO_ROOT="$(pwd)"

PY=/opt/miniconda3/bin/python3   # or any Python 3.10+ with project deps installed
OUT_ROOT="outputs/resync_reproduction"
STATUS_FILE="${OUT_ROOT}/status.csv"

mkdir -p "${OUT_ROOT}"
mkdir -p "${OUT_ROOT}/logs"
mkdir -p "${OUT_ROOT}/workbooks"

echo "stage,name,result,detail" > "${STATUS_FILE}"

overall_status=0

run_case() {
    local stage="$1"
    local name="$2"
    shift 2

    if "$@" >"${OUT_ROOT}/logs/${name}.log" 2>&1; then
        printf '%s,%s,PASS,\n' "${stage}" "${name}" >> "${STATUS_FILE}"
        return 0
    else
        local rc=$?
        printf '%s,%s,FAIL,exit_%s\n' "${stage}" "${name}" "${rc}" >> "${STATUS_FILE}"
        overall_status=1
        return "${rc}"
    fi
}

echo "=== 1/3: full test suite ==="
run_case "tests" "full_suite" env PYTHONPATH="${REPO_ROOT}" "${PY}" -m pytest tests/ -q

CASES=(
  "warneford_6.6" "warneford_7.5" "warneford_9.0" "ucsb" "kumar"
  "hawkins" "hawkins_concrete" "hawkins_steel" "hawkins_timber"
  "mka" "mka_A" "mka_B" "mka_C" "mka_D"
  "zeitz" "zeitz_precast" "zeitz_cellular_steel" "zeitz_mass_timber" "zeitz_pt"
)
SYSTEMS_ARR=(
  inputs/canonical/floor_variants.parquet
  inputs/canonical/beam_variants.parquet
  inputs/canonical/column_variants.parquet
  inputs/canonical/lateral_variants.parquet
)

echo "=== 2/3: regenerate all ${#CASES[@]} manifests -> ${OUT_ROOT}/<case>/ ==="
completed_cases=()
for case in "${CASES[@]}"; do
    control_file="setup/control_files/control_file_${case}.yaml"
    if [ ! -f "${control_file}" ]; then
        printf '%s,%s,FAIL,control_file_missing\n' "manifest" "${case}" >> "${STATUS_FILE}"
        overall_status=1
        continue
    fi
    if run_case "manifest" "${case}" env PYTHONPATH="${REPO_ROOT}" "${PY}" edca_code/scripts/run_edca.py \
        --control "${control_file}" \
        --systems "${SYSTEMS_ARR[@]}" \
        --materials inputs/canonical/materials.csv \
        --occupancies inputs/canonical/occupancies.csv \
        --no-sweep \
        --out "${OUT_ROOT}/${case}"; then
        completed_cases+=("${case}")
    fi
done

n_completed=${#completed_cases[@]}
n_total=${#CASES[@]}
echo "Manifests completed: ${n_completed}/${n_total}"
if [ "${n_completed}" -lt "${n_total}" ]; then
    echo "WARNING: ${n_total} controls attempted, only ${n_completed} completed -- see ${STATUS_FILE}"
fi

echo "=== 3/3: rebuild observation mapping against ONLY the manifests that actually completed this run ==="
# Never silently fall back to a previously committed/older output directory --
# the mapping script is only pointed at this run's own fresh OUT_ROOT, and any
# manifest missing from completed_cases will legitimately resolve to
# "unavailable" in the mapping output rather than reusing stale data.
if [ "${n_completed}" -gt 0 ]; then
    run_case "mapping" "build_observation_mapping" env PYTHONPATH="${REPO_ROOT}" "${PY}" \
        scripts/observation_mapping/build_observation_mapping.py \
        --root "${OUT_ROOT}" \
        --supplemental outputs/resync_20260721/hawkins_new_observations_registry.csv \
        --supplemental outputs/resync_20260721/ucsb_new_observations_registry.csv \
        --out "${OUT_ROOT}/validation_resolved_mapping_raw.csv"
else
    printf '%s,%s,FAIL,no_manifests_completed\n' "mapping" "build_observation_mapping" >> "${STATUS_FILE}"
    overall_status=1
fi

echo
echo "=== Summary (${STATUS_FILE}) ==="
column -s, -t "${STATUS_FILE}" 2>/dev/null || cat "${STATUS_FILE}"
echo "=== regenerate all 3 comparison workbooks ==="
# Reference workbooks are repo-controlled (inputs/reference_workbooks/), not
# read from any personal OneDrive path -- a clean checkout must be
# self-contained. Only the Structural_BoM workbook's Zeitz sheet is actually
# rewritten with verified fixes this session; UCSB/Warneford are copied
# through unchanged (not yet regenerated -- see VALIDATION_CLOSURE_REPORT.md).
run_case "workbooks" "generate_workbooks" env PYTHONPATH="${REPO_ROOT}" "${PY}" \
    scripts/observation_mapping/generate_workbooks.py \
    --structural-bom inputs/reference_workbooks/Structural_BoM_Validation_Comparison_Format_Final.xlsx \
    --ucsb inputs/reference_workbooks/UCSB_Comparison_populated.xlsx \
    --warneford inputs/reference_workbooks/Warneford_Comparison_Regenerated_rowmatched_formulae.xlsx \
    --out-dir "${OUT_ROOT}/workbooks"

echo
if [ "${overall_status}" -eq 0 ]; then
    echo "ALL STAGES PASSED."
else
    echo "AT LEAST ONE STAGE FAILED -- see ${STATUS_FILE} and ${OUT_ROOT}/logs/*.log"
fi

exit "${overall_status}"
