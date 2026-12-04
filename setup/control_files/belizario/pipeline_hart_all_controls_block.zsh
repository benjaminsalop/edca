# =============================================================================
# HART ET AL. — RUN EVERY CONTROL IN setup/control_files/hart
#
# Each Hart geometry is run as RC, steel/composite, and timber so that the
# outputs can be compared against the three published Hart reference masses.
# Keep Hart labelled as CROSS-MODEL / SYNTHETIC, not empirical validation.
# =============================================================================

for control in setup/control_files/hart/control_file_hart_*_PROVISIONAL.yaml; do
  stem="${control:t:r}"                  # e.g. control_file_hart_005_PROVISIONAL
  case_name="${stem#control_file_}"      # hart_005_PROVISIONAL
  case_name="${case_name%_PROVISIONAL}"  # hart_005

  run_summary "${case_name}_rc" \
    "$control" \
    --floor-material-family concrete

  run_summary "${case_name}_steel" \
    "$control" \
    --floor-material-family composite \
    --primary-beam-material-family steel \
    --secondary-beam-material-family steel

  run_summary "${case_name}_timber" \
    "$control" \
    --floor-material-family timber \
    --primary-beam-material-family timber \
    --secondary-beam-material-family timber
done
