#!/bin/zsh
# Geometry sweep (span x floor-to-floor height) for one occupancy.
# Output: outputs/geometry_sweep/span_<S>m__height_<H>m/  + sweep_index.csv
# Consumed by the geometry figures in run_scripts/make_figures.zsh.
#
# Usage:  zsh run_scripts/run_geometry_sweep.zsh
# Override with env vars, e.g.
#   SPANS=6,10 HEIGHTS=4 zsh run_scripts/run_geometry_sweep.zsh     (quick test)
#   FORCE=1 zsh run_scripts/run_geometry_sweep.zsh                  (write into a non-empty OUT)

cd ~/Desktop/Oxford/Research/edca
conda activate ceenv
setopt interactivecomments
set -o pipefail

git rev-parse --short HEAD

export PYTHONPATH=.
export MPLCONFIGDIR="/tmp/matplotlib-$USER"
mkdir -p "$MPLCONFIGDIR"

# control_file_geometry_sweep.yaml = control_file.yaml (EC Office baseline, the control behind the
# original geometry figures) plus STEEL_BEAMS_FULLY_RESTRAINED: true so steel frames are admitted.
# control_file_span_sweep.yaml (Warneford EC2 regression) produces no steel-frame or waffle
# families, so the span-mechanism figure cannot be drawn from it.
CONTROL=${CONTROL:-setup/control_files/control_file_geometry_sweep.yaml}
OCCUPANCY=${OCCUPANCY:-Office_EC}
# SPANS / HEIGHTS are metres: start:stop:step or a comma list
SPANS=${SPANS:-4:16:1}
HEIGHTS=${HEIGHTS:-3:5:0.5}
OUT=${OUT:-outputs/geometry_sweep}
FORCE=${FORCE:-0}

if [[ -z "$SPANS" || -z "$HEIGHTS" ]]; then
  echo "[STOP] SPANS and HEIGHTS must not be empty (SPANS='$SPANS' HEIGHTS='$HEIGHTS')"
  exit 1
fi

if [[ ! -s "$CONTROL" ]]; then
  echo "[MISSING/EMPTY] control file: $CONTROL"
  exit 1
fi

EXTRA=()
if [[ -d "$OUT" ]] && [[ -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
  if (( FORCE )); then
    echo "[FORCE] $OUT is not empty; points will be overwritten in place (stale points are kept)"
    EXTRA+=(--overwrite)
  else
    echo "[STOP] $OUT already has content. Use FORCE=1 to overwrite in place, or OUT=<new dir>."
    exit 1
  fi
fi

echo
echo "======================================================================"
echo "GEOMETRY SWEEP"
echo "CONTROL:   $CONTROL"
echo "OCCUPANCY: $OCCUPANCY"
echo "SPANS:     $SPANS"
echo "HEIGHTS:   $HEIGHTS"
echo "OUTPUT:    $OUT"
echo "======================================================================"

mkdir -p "$OUT"

# --load-patterns (not --occupancy): the span-sweep control's PROGRAM only contains
# Assembly_EC (floor 0) and Laboratory_EC (floors 1-2), so --occupancy Office_EC matches
# nothing. --load-patterns appends an Office_EC override for floors 1+ and keeps the
# Assembly_EC ground floor.
# --run-codechecks: the floor-distribution figure keeps only code-verified rows.
# --keep-going: one failed point should not end the whole sweep.
caffeinate -dimsu python scripts/run_geometry_sweep.py \
  --control "$CONTROL" \
  --load-patterns "$OCCUPANCY" \
  --spans "$SPANS" \
  --heights "$HEIGHTS" \
  --out "$OUT" \
  --run-codechecks \
  --keep-going \
  "${EXTRA[@]}" \
  2>&1 | tee "$OUT/sweep.log"

exit_code=${pipestatus[1]}

echo
if (( exit_code != 0 )); then
  echo "[FAIL] geometry sweep — exit code $exit_code (see $OUT/sweep.log)"
  exit $exit_code
fi

# --keep-going returns 0 even if individual points failed; report them.
python - "$OUT" <<'PY'
import sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
index = out / "sweep_index.csv"
if not index.exists() or index.stat().st_size == 0:
    print(f"[FAIL] {index} is missing or empty: the sweep ran 0 points")
    sys.exit(1)
df = pd.read_csv(index)
failed = df[df["exit_code"].fillna(0).astype(int) != 0]
print(f"[SWEEP] {len(df)} points, {len(failed)} failed")
for _, row in failed.iterrows():
    print(f" - {row['run_dir']} (exit {int(row['exit_code'])})")
sys.exit(1 if len(failed) else 0)
PY
sweep_status=$?

if (( sweep_status == 0 )); then
  echo "[SUCCESS] Sweep complete. Next: zsh run_scripts/make_figures.zsh"
fi
exit $sweep_status
