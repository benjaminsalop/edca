#!/bin/bash
# Regenerates all 8 authoritative case-study manifests and records provenance.
# Run from repo root.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUT_ROOT="outputs/final_runs"
PROV_LOG="outputs/final_repair_2026_07_12/manifest_provenance.csv"
mkdir -p "$OUT_ROOT" "outputs/final_repair_2026_07_12"

GIT_COMMIT=$(git rev-parse HEAD)

SYSTEMS="inputs/canonical/floor_variants.parquet inputs/canonical/beam_variants.parquet inputs/canonical/column_variants.parquet inputs/canonical/lateral_variants.parquet"
MATERIALS="inputs/canonical/materials.csv"
OCCUPANCIES="inputs/canonical/occupancies.csv"

sha() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}';
  else shasum -a 256 "$1" | awk '{print $1}'; fi
}

CATALOGUE_HASH=$(cat $SYSTEMS $MATERIALS $OCCUPANCIES | (command -v sha256sum >/dev/null 2>&1 && sha256sum || shasum -a 256) | awk '{print $1}')

echo "case_study,git_commit,command,start_utc,end_utc,exit_status,control_file_sha256,catalogue_inputs_sha256" > "$PROV_LOG"

for cs in warneford_6.6 warneford_7.5 warneford_9.0 ucsb hawkins mka kumar zeitz; do
  CTRL="setup/control_files/control_file_${cs}.yaml"
  CTRL_HASH=$(sha "$CTRL")
  OUT_DIR="$OUT_ROOT/${cs}"
  rm -rf "$OUT_DIR"
  CMD="PYTHONPATH=. python3 edca_code/scripts/run_edca.py --control $CTRL --systems $SYSTEMS --materials $MATERIALS --occupancies $OCCUPANCIES --no-sweep --out $OUT_DIR"
  START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  eval "$CMD" > "$OUT_ROOT/${cs}.log" 2>&1
  STATUS=$?
  END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "${cs},${GIT_COMMIT},\"${CMD}\",${START},${END},${STATUS},${CTRL_HASH},${CATALOGUE_HASH}" >> "$PROV_LOG"
  echo "[$cs] exit=$STATUS start=$START end=$END"
done

echo "Provenance log: $PROV_LOG"
