# =============================================================================
# BELIZARIO-SILVA ET AL. (2025) — 28 DESIGN-LEVEL CROSS-MODEL BENCHMARKS
#
# These are NOT the 53 real constructed buildings from the 2024 JBE paper.
# Keep results separate from empirical/as-built validation statistics.
#
# Assumes files are copied to:
#   setup/control_files/belizario_2025/
# =============================================================================

for control in setup/control_files/belizario_2025/control_file_belizario_2025_*_PROVISIONAL.yaml; do
  stem="${control:t:r}"                          # filename without path or .yaml
  case_name="${stem#control_file_}"             # belizario_2025_a_5p0_PROVISIONAL
  case_name="${case_name%_PROVISIONAL}"         # belizario_2025_a_5p0

  run_summary "$case_name" \
    "$control" \
    --floor-material-family concrete
done
