#!/bin/zsh
# Rerun for the pre-registered RC primary-beam fix (2026-10-20).
# See outputs/rc_beam_fix_20261020/PREREGISTRATION.md and AMENDMENT_01.md.
#
#   1. Hart: every existing outputs/summaries/hart/runs/<case> is rerun in place
#      (rc / steel / timber family flags as in run_uncalibrated.zsh).
#   2. Non-Hart: scripts/rerun_nonhart_summaries.py (writes outputs/rerun_check/).
#   3. Rebuild outputs/mass_error_oct2026/ (baseline already snapshotted in
#      outputs/rc_beam_fix_20261020/baseline/) and evaluate A1-A5.
#
# Usage:  zsh run_scripts/run_rc_beam_fix_20261020.zsh

cd ~/Desktop/Oxford/Research/edca
conda activate ceenv
setopt interactivecomments
set -o pipefail

git rev-parse --short HEAD
git status --short | wc -l | xargs echo "uncommitted paths:"

export PYTHONPATH=.
export MPLCONFIGDIR="/tmp/matplotlib-$USER"
mkdir -p "$MPLCONFIGDIR"

SYSTEMS=(
  inputs/canonical/floor_variants.parquet
  inputs/canonical/beam_variants.parquet
  inputs/canonical/column_variants.parquet
  inputs/canonical/lateral_variants.parquet
)
MATERIALS="inputs/canonical/materials.parquet"
OCCUPANCIES="inputs/source/presets/loads/occupancies.csv"

TIMBER=(--floor-material-family timber --primary-beam-material-family timber --secondary-beam-material-family timber)
STEEL=(--floor-material-family composite --primary-beam-material-family steel --secondary-beam-material-family steel)
CONCRETE=(--floor-material-family concrete)

typeset -ga FAILED_CASES
FAILED_CASES=()

HART_RUNS="outputs/summaries/hart/runs"
HART_BASELINE="outputs/rc_beam_fix_20261020/baseline_hart_runs"
if [[ ! -d "$HART_BASELINE" ]]; then
  echo "Copying pre-change Hart runs to $HART_BASELINE"
  cp -R "$HART_RUNS" "$HART_BASELINE"
fi

for dir in $HART_RUNS/hart_*_(rc|steel|timber)(/N); do
  case_name="${dir:t}"
  num="${${case_name#hart_}%%_*}"
  kind="${case_name##*_}"
  control=(setup/control_files/hart/control_file_hart_${num}_*.yaml(N))
  if (( ${#control} != 1 )); then
    echo "[MISSING] $case_name — control not found"; FAILED_CASES+=("$case_name"); continue
  fi
  case $kind in
    rc)     flags=("${CONCRETE[@]}") ;;
    steel)  flags=("${STEEL[@]}") ;;
    timber) flags=("${TIMBER[@]}") ;;
  esac
  rm -rf "$dir"; mkdir -p "$dir"
  echo "RUNNING: $case_name"
  caffeinate -dimsu python -m edca_code.scripts.run_edca \
    --control "${control[1]}" \
    --systems "${SYSTEMS[@]}" \
    --materials "$MATERIALS" \
    --occupancies "$OCCUPANCIES" \
    --out "$dir" \
    --run-codechecks --no-sweep --summary-only \
    "${flags[@]}" > "$dir/run.log" 2>&1
  if (( $? != 0 )) || [[ ! -s "$dir/summary_assemblies_ranked_mass.csv" ]]; then
    echo "[FAIL] $case_name"; FAILED_CASES+=("$case_name")
  fi
done

caffeinate -dimsu python scripts/rerun_nonhart_summaries.py || echo "[WARN] some non-Hart reruns failed (see output above)"

python scripts/build_mass_error_oct2026.py
python scripts/evaluate_rc_beam_fix_20261020.py

echo
echo "Hart failures: ${#FAILED_CASES}"
for c in $FAILED_CASES; do echo "  $c"; done
