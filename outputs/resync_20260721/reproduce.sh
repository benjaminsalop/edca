#!/bin/bash
# Clean-checkout reproduction for the 2026-07-21 validation-closure resync.
# Run from the repo root on commit-or-later state that includes this session's
# changes (see VALIDATION_CLOSURE_REPORT.md for the exact commit hash).
set -e
cd "$(dirname "$0")/../.."

PY=/opt/miniconda3/bin/python3   # or any Python 3.10+ with project deps installed

echo "1/3: full test suite"
PYTHONPATH=. "$PY" -m pytest tests/ -q

CASES=(
  "warneford_6.6" "warneford_7.5" "warneford_9.0" "ucsb" "kumar"
  "hawkins" "hawkins_concrete" "hawkins_steel" "hawkins_timber"
  "mka" "mka_A" "mka_B" "mka_C" "mka_D"
  "zeitz" "zeitz_precast" "zeitz_cellular_steel" "zeitz_mass_timber" "zeitz_pt"
)
SYSTEMS="inputs/canonical/floor_variants.parquet inputs/canonical/beam_variants.parquet inputs/canonical/column_variants.parquet inputs/canonical/lateral_variants.parquet"

echo "2/3: regenerate all 19 manifests -> outputs/resync_reproduction/"
for case in "${CASES[@]}"; do
  PYTHONPATH=. "$PY" edca_code/scripts/run_edca.py \
    --control "setup/control_files/control_file_${case}.yaml" \
    --systems $SYSTEMS \
    --materials inputs/canonical/materials.csv \
    --occupancies inputs/canonical/occupancies.csv \
    --no-sweep \
    --out "outputs/resync_reproduction/${case}" \
    > "outputs/resync_reproduction/${case}.log" 2>&1 || echo "FAILED: $case"
done

echo "3/3: rebuild observation mapping against the fresh reproduction"
PYTHONPATH=. "$PY" scripts/observation_mapping/build_observation_mapping.py \
  --root outputs/resync_reproduction \
  --out outputs/resync_reproduction/validation_resolved_mapping_raw.csv

echo "Done. Compare outputs/resync_reproduction/*/summary_assemblies_ranked_mass.csv"
echo "against outputs/resync_20260721/*/summary_assemblies_ranked_mass.csv -- should match."
