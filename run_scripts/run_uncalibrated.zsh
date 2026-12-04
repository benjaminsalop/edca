#!/bin/zsh
# Uncalibrated (raw) baseline run for every case study.
# Output: outputs/summaries/<case>/
# Usage:  zsh run_scripts/run_uncalibrated.zsh      (FORCE=1 to rerun existing)

cd ~/Desktop/Oxford/Research/edca
conda activate ceenv
setopt interactivecomments
set -o pipefail

git rev-parse --short HEAD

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

ROOT="outputs/summaries"
FORCE=${FORCE:-0}

mkdir -p "$ROOT"

typeset -ga FAILED_CASES
FAILED_CASES=()

run_summary() {
  local name="$1"
  local control="$2"
  shift 2

  local output="$ROOT/$name"
  local summary="$output/summary_assemblies_ranked_mass.csv"
  local log="$output/run.log"

  if [[ ! -s "$control" ]]; then
    echo "[MISSING/EMPTY] $name — $control"
    FAILED_CASES+=("$name")
    return 0
  fi

  if (( ! FORCE )) && [[ -s "$summary" ]]; then
    echo "[SKIP] $name — summary already exists"
    return 0
  fi

  if [[ -d "$output" ]]; then
    echo "[RESET] $name — removing stale or partial output"
    rm -rf "$output"
  fi

  mkdir -p "$output"

  echo
  echo "======================================================================"
  echo "RUNNING: $name"
  echo "CONTROL: $control"
  echo "OUTPUT:  $output"
  echo "======================================================================"

  caffeinate -dimsu python -m edca_code.scripts.run_edca \
    --control "$control" \
    --systems "${SYSTEMS[@]}" \
    --materials "$MATERIALS" \
    --occupancies "$OCCUPANCIES" \
    --out "$output" \
    --run-codechecks \
    --no-sweep \
    --summary-only \
    "$@" \
    2>&1 | tee "$log"

  local exit_code=${pipestatus[1]}

  if (( exit_code != 0 )); then
    echo "[FAIL] $name — exit code $exit_code"
    FAILED_CASES+=("$name")
    return 0
  fi

  if [[ ! -s "$summary" ]]; then
    echo "[FAIL] $name — run exited successfully but summary is missing:"
    echo "       $summary"
    FAILED_CASES+=("$name")
    return 0
  fi

  echo "[DONE] $name"
}

# Family-flag shorthands
TIMBER=(--floor-material-family timber --primary-beam-material-family timber --secondary-beam-material-family timber)
STEEL=(--floor-material-family composite --primary-beam-material-family steel --secondary-beam-material-family steel)
CONCRETE=(--floor-material-family concrete)
PT=(--floor-type pt_slab)

# WARNEFORD
run_summary warneford_6.6 setup/control_files/control_file_warneford_6.6.yaml
run_summary warneford_7.5 setup/control_files/control_file_warneford_7.5.yaml
run_summary warneford_9.0 setup/control_files/control_file_warneford_9.0.yaml

# UCSB
run_summary ucsb setup/control_files/control_file_ucsb.yaml "${PT[@]}"

# HAWKINS
run_summary hawkins_concrete setup/control_files/control_file_hawkins_concrete.yaml "${CONCRETE[@]}"
run_summary hawkins_steel    setup/control_files/control_file_hawkins_steel.yaml    "${STEEL[@]}"
run_summary hawkins_timber   setup/control_files/control_file_hawkins_timber.yaml   "${TIMBER[@]}"

# MKA
run_summary mka_A setup/control_files/control_file_mka_A.yaml "${TIMBER[@]}"
run_summary mka_B setup/control_files/control_file_mka_B.yaml "${STEEL[@]}"
run_summary mka_C setup/control_files/control_file_mka_C.yaml "${PT[@]}"
run_summary mka_D setup/control_files/control_file_mka_D.yaml "${CONCRETE[@]}"

# KUMAR
run_summary kumar_mt    setup/control_files/control_file_kumar_mt.yaml    "${TIMBER[@]}"
run_summary kumar_steel setup/control_files/control_file_kumar_steel.yaml "${STEEL[@]}"
run_summary kumar_rc    setup/control_files/control_file_kumar_rc.yaml    "${CONCRETE[@]}"

# ZEITZ
run_summary zeitz_precast        setup/control_files/control_file_zeitz_precast.yaml        --floor-category precast
run_summary zeitz_cellular_steel setup/control_files/control_file_zeitz_cellular_steel.yaml "${STEEL[@]}"
run_summary zeitz_pt             setup/control_files/control_file_zeitz_pt.yaml             "${PT[@]}"
run_summary zeitz_mass_timber    setup/control_files/control_file_zeitz_mass_timber.yaml    "${TIMBER[@]}"

# HEMMATI / ADOHI
run_summary hemmati_adohi_mt    setup/control_files/control_file_hemmati_adohi_mt.yaml    "${TIMBER[@]}"
run_summary hemmati_adohi_steel setup/control_files/control_file_hemmati_adohi_steel.yaml "${STEEL[@]}"

# CHEN (timber floor, steel beams)
CHEN_HYBRID=(--floor-material-family timber --primary-beam-material-family steel --secondary-beam-material-family steel)
run_summary chen_hybrid_basic   setup/control_files/control_file_chen_hybrid_basic.yaml   "${CHEN_HYBRID[@]}"
run_summary chen_hybrid_stretch setup/control_files/control_file_chen_hybrid_stretch.yaml "${CHEN_HYBRID[@]}"

# HAFEZ
for combo in 5st_5m 10st_5m 5st_7p5m 10st_7p5m; do
  for system in flatslab slabonbeams waffle; do
    run_summary "hafez_${combo}_${system}" \
      "setup/control_files/control_file_hafez_${combo}_${system}.yaml" \
      "${CONCRETE[@]}"
  done
done

# PIEROBON
run_summary pierobon_rc                  setup/control_files/control_file_pierobon_rc.yaml                  "${CONCRETE[@]}"
run_summary pierobon_hybrid_fireproofing setup/control_files/control_file_pierobon_hybrid_fireproofing.yaml "${TIMBER[@]}"
run_summary pierobon_hybrid_charring     setup/control_files/control_file_pierobon_hybrid_charring.yaml     "${TIMBER[@]}"

# SEAOC
run_summary seaoc_concrete_pt_provisional     setup/control_files/control_file_seaoc_concrete_pt_PROVISIONAL.yaml     "${PT[@]}"
run_summary seaoc_steel_composite_provisional setup/control_files/control_file_seaoc_steel_composite_PROVISIONAL.yaml "${STEEL[@]}"
run_summary seaoc_heavy_timber_provisional    setup/control_files/control_file_seaoc_heavy_timber_PROVISIONAL.yaml    "${TIMBER[@]}"

# DODOO / AL-NAJJAR
run_summary dodoo_clt_synergy_provisional     setup/control_files/control_file_dodoo_clt_synergy_PROVISIONAL.yaml     "${TIMBER[@]}"
run_summary alnajjar_modular_clt_provisional  setup/control_files/control_file_alnajjar_modular_clt_PROVISIONAL.yaml  "${TIMBER[@]}"

# IQBAL
run_summary iqbal_concrete   setup/control_files/control_file_iqbal_concrete.yaml   "${CONCRETE[@]}"
run_summary iqbal_hybrid_4p5 setup/control_files/control_file_iqbal_hybrid_4p5.yaml "${TIMBER[@]}"
run_summary iqbal_hybrid_3p0 setup/control_files/control_file_iqbal_hybrid_3p0.yaml "${TIMBER[@]}"

# GU
run_summary gu_iuc_steel_provisional  setup/control_files/control_file_gu_iuc_steel_PROVISIONAL.yaml  "${STEEL[@]}"
run_summary gu_iuc_timber_provisional setup/control_files/control_file_gu_iuc_timber_PROVISIONAL.yaml "${TIMBER[@]}"

# LIANG
run_summary liang_mass_timber_provisional setup/control_files/control_file_liang_mass_timber_PROVISIONAL.yaml "${TIMBER[@]}"
run_summary liang_concrete_provisional    setup/control_files/control_file_liang_concrete_PROVISIONAL.yaml    "${CONCRETE[@]}"

# ROBERTSON
run_summary robertson_concrete_provisional setup/control_files/control_file_robertson_concrete_PROVISIONAL.yaml "${CONCRETE[@]}"
run_summary robertson_timber_provisional   setup/control_files/control_file_robertson_timber_PROVISIONAL.yaml   "${TIMBER[@]}"

# BAHRAMI / MUTLU
run_summary bahrami_rc_provisional     setup/control_files/control_file_bahrami_rc_PROVISIONAL.yaml     "${CONCRETE[@]}"
run_summary bahrami_timber_provisional setup/control_files/control_file_bahrami_timber_PROVISIONAL.yaml "${TIMBER[@]}"
run_summary mutlu_rc_provisional       setup/control_files/control_file_mutlu_rc_PROVISIONAL.yaml       "${CONCRETE[@]}"
run_summary mutlu_timber_provisional   setup/control_files/control_file_mutlu_timber_PROVISIONAL.yaml   "${TIMBER[@]}"

# HART ET AL. — each geometry run as RC, steel/composite and timber.
# CROSS-MODEL / SYNTHETIC, not empirical validation.
for control in setup/control_files/hart/control_file_hart_*_PROVISIONAL.yaml; do
  stem="${control:t:r}"
  case_name="${stem#control_file_}"
  case_name="${case_name%_PROVISIONAL}"

  run_summary "${case_name}_rc"     "$control" "${CONCRETE[@]}"
  run_summary "${case_name}_steel"  "$control" "${STEEL[@]}"
  run_summary "${case_name}_timber" "$control" "${TIMBER[@]}"
done

# BELIZARIO-SILVA ET AL. (2025) — 28 hypothetical RC structures.
# DESIGN-LEVEL CROSS-MODEL BENCHMARK, not as-built validation.
for control in setup/control_files/belizario/control_file_belizario_2025_*_PROVISIONAL.yaml; do
  stem="${control:t:r}"
  case_name="${stem#control_file_}"
  case_name="${case_name%_PROVISIONAL}"

  run_summary "$case_name" "$control" "${CONCRETE[@]}"
done

echo
echo "======================================================================"
echo "RUN COMPLETE"
echo "======================================================================"

if (( ${#FAILED_CASES[@]} )); then
  echo "[FAILED CASES]"
  printf ' - %s\n' "${FAILED_CASES[@]}"
  exit 1
else
  echo "[SUCCESS] All cases completed."
fi
