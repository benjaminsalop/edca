#!/bin/zsh
# Consolidated figure generation. Run after the run scripts have finished.
# Usage:  zsh run_scripts/make_figures.zsh
#         GEOMETRY=0 skip geometry-sweep plots | CALIBRATED=0 skip calibrated plots
# Geometry-sweep plots need outputs/geometry_sweep (not produced by the run scripts).

cd ~/Desktop/Oxford/Research/edca
conda activate ceenv
setopt interactivecomments
set -o pipefail

export PYTHONPATH=.
export MPLCONFIGDIR="/tmp/matplotlib-$USER"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MPLCONFIGDIR"

GEOMETRY=${GEOMETRY:-1}
CALIBRATED=${CALIBRATED:-1}

REF=inputs/reference_workbooks

typeset -ga FAILED
FAILED=()

step() {
  local label="$1"; shift
  echo
  echo "=== $label ==="
  python -m "$@" || { echo "[FAIL] $label"; FAILED+=("$label"); }
}

# --- Geometry sweep (optional) ---------------------------------------------
if (( GEOMETRY )) && [[ -d outputs/geometry_sweep ]]; then
  step "geometry: height/span" edca_code.scripts.figures.make_height_span_plots \
    --base outputs/geometry_sweep --out figures/geometry_sweep --exclude-regex ''

  step "geometry: carbon vs span" edca_code.scripts.figures.edca_geometry_carbon_plots \
    --root outputs/geometry_sweep --out figures/geometry_carbon_span_only \
    --spans 4 5 6 7 8 9 10 11 12 13 14 15 16 --height 4.0

  step "geometry: extra plots" edca_code.scripts.figures.edca_geometry_extra_plots \
    --root outputs/geometry_sweep --out figures/thesis_extra_plots_geometry_sweep \
    --span-min 4 --span-max 16 --height 4.0

  step "span mechanisms (three-panel)" edca_code.scripts.figures.plot_span_mechanisms \
    --sweep outputs/geometry_sweep --out figures/span_mechanisms --height 4.0

  # one subfolder per span: figures/baseline_run/span_6m, span_10m
  step "baseline charts from sweep points (6 m, 10 m; 5 m height)" edca_code.scripts.figures.plot_baseline_figures \
    --sweep outputs/geometry_sweep --span 6 10 --height 5 --out figures/baseline_run

  step "floor distribution + sweep optima" edca_code.scripts.figures.plot_floor_distribution_span_optima \
    --sweep outputs/geometry_sweep --out-dir figures/load_span_curves --height 4.0
else
  echo "[SKIP] geometry-sweep plots (GEOMETRY=0 or outputs/geometry_sweep missing)"
fi

# --- Floor candidate overlays ---------------------------------------------
# Prefer the baseline-geometry sweep point (6 m, 5 m); fall back to a full baseline run.
FLOOR_CANDIDATES=outputs/geometry_sweep/span_6m__height_5m/components/floor/candidates_floor.csv
[[ -s "$FLOOR_CANDIDATES" ]] || FLOOR_CANDIDATES=outputs/edca_run/components/floor/candidates_floor.csv
if [[ -s "$FLOOR_CANDIDATES" ]]; then
  step "floor presentation overlays" edca_code.scripts.figures.make_floor_presentation_overlays \
    --input "$FLOOR_CANDIDATES" --output-dir figures/load_span_curves/floor_presentation_overlays
else
  echo "[SKIP] floor overlays (no candidates_floor.csv in the sweep or outputs/edca_run)"
fi

# --- Validation vs reference (uncalibrated) --------------------------------
step "validation comparison" edca_code.scripts.figures.compare_edca_to_reference \
  --workbook $REF/Structural_Literature_Comparison.xlsx \
  --workbook $REF/UCSB_Comparison.xlsx \
  --workbook $REF/Warneford_Comparison.xlsx \
  --out figures/validation_comparison

step "warneford visuals" edca_code.scripts.figures.generate_warneford_visuals \
  --input $REF/Warneford_Comparison.xlsx \
  --output figures/warneford_visuals \
  --tool-summary-root outputs/summaries

# --- Validation vs reference (calibrated) ----------------------------------
if (( CALIBRATED )); then
  step "calibrated comparison" edca_code.scripts.figures.compare_edca_to_reference \
    --workbook $REF/Calibration_Complete.xlsx \
    --workbook $REF/Structural_Literature_Comparison.xlsx \
    --workbook $REF/UCSB_Comparison.xlsx \
    --workbook $REF/Warneford_Comparison.xlsx \
    --out figures/calibrated_visuals

  step "warneford calibrated visuals" edca_code.scripts.figures.generate_warneford_visuals \
    --input $REF/Warneford_Comparison.xlsx \
    --output figures/warneford_calibrated_visuals
fi

# --- Uncalibrated vs calibrated error charts (identical rows, shared axes) ---
# Needs Calibration_Industry_V5_2_FINAL.xlsx (looked for in inputs/reference_workbooks, then
# outputs/superseded/industry_calibration_v5_2, then ~/Downloads).
step "uncalibrated vs calibrated error charts" edca_code.scripts.figures.plot_error_comparison \
  --out figures/error_comparison

echo
if (( ${#FAILED[@]} )); then
  echo "[FAILED STEPS]"
  printf ' - %s\n' "${FAILED[@]}"
  exit 1
fi
echo "[SUCCESS] Figures complete."
