#!/bin/zsh
# Full (plots ON) baseline run of the default EC office control -> outputs/edca_run
# Produces the pipeline-native figures and component catalogues that the
# summary-only run scripts skip:
#   outputs/edca_run/comparison_chart_verified_feasible_no_lateral.png
#   outputs/edca_run/figures/carbon_distribution_by_type.png
#   outputs/edca_run/components/floor/candidates_floor.csv  (floor overlay figures)
# Usage:  zsh run_scripts/run_baseline_full.zsh

cd ~/Desktop/Oxford/Research/edca
conda activate ceenv
setopt interactivecomments
set -o pipefail

git rev-parse --short HEAD

export PYTHONPATH=.
export MPLCONFIGDIR="/tmp/matplotlib-$USER"
mkdir -p "$MPLCONFIGDIR"

# Same as control_file.yaml plus STEEL_BEAMS_FULLY_RESTRAINED: true, so steel-beam typologies are admitted.
CONTROL=${CONTROL:-setup/control_files/control_file_geometry_sweep.yaml}
OUT=${OUT:-outputs/edca_run}

if [[ ! -s "$CONTROL" ]]; then
  echo "[MISSING/EMPTY] control file: $CONTROL"
  exit 1
fi

# Start clean so stale files from an older run cannot be mistaken for new output.
if [[ -d "$OUT" ]]; then
  echo "[RESET] removing $OUT"
  rm -rf "$OUT"
fi
mkdir -p "$OUT"

caffeinate -dimsu python -m edca_code.scripts.run_edca \
  --control "$CONTROL" \
  --systems inputs/canonical/floor_variants.parquet \
            inputs/canonical/beam_variants.parquet \
            inputs/canonical/column_variants.parquet \
            inputs/canonical/lateral_variants.parquet \
  --materials inputs/canonical/materials.parquet \
  --occupancies inputs/source/presets/loads/occupancies.csv \
  --out "$OUT" \
  --run-codechecks \
  2>&1 | tee "$OUT/run.log"

exit_code=${pipestatus[1]}

if (( exit_code != 0 )); then
  echo "[FAIL] baseline full run — exit code $exit_code"
  exit $exit_code
fi

for f in "$OUT/comparison_chart_verified_feasible_no_lateral.png" \
         "$OUT/figures/carbon_distribution_by_type.png" \
         "$OUT/components/floor/candidates_floor.csv"; do
  [[ -s "$f" ]] && echo "[OK] $f" || echo "[MISSING] $f"
done
echo "[DONE] baseline full run"
