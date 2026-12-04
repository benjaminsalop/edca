#!/bin/zsh
# Calibrated run for every case study, grouped by source, with combined CSVs/plots per group.
# Output: outputs/summaries/<group>/runs/<case>/  and  outputs/summaries/<group>/combined_*
# Usage:  zsh run_scripts/run_calibrated.zsh
#         FORCE=1 rerun existing | CALIBRATED=0 raw | DIAGNOSTICS=1 calibration diagnostics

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

CALIBRATED=${CALIBRATED:-1}
DIAGNOSTICS=${DIAGNOSTICS:-0}
CALIBRATION_PROFILE="typology_mass_simplified_corrected_v1"

mkdir -p "$ROOT"

typeset -ga FAILED_CASES
FAILED_CASES=()

typeset -ga COMPLETED_RUNS
COMPLETED_RUNS=()

# Family-flag shorthands
TIMBER=(--floor-material-family timber --primary-beam-material-family timber --secondary-beam-material-family timber)
STEEL=(--floor-material-family composite --primary-beam-material-family steel --secondary-beam-material-family steel)
CONCRETE=(--floor-material-family concrete)
PT=(--floor-type pt_slab)
CHEN_HYBRID=(--floor-material-family timber --primary-beam-material-family steel --secondary-beam-material-family steel)

# Calibration flags as an array (safe word-splitting)
CAL_ARGS=()
if (( CALIBRATED )); then
  CAL_ARGS+=(--mass-calibration "$CALIBRATION_PROFILE")
  if (( DIAGNOSTICS )); then
    CAL_ARGS+=(--mass-calibration-diagnostics)
  fi
fi

run_variant() {
  local group="$1"
  local name="$2"
  local control="$3"
  shift 3

  local output="$ROOT/$group/runs/$name"
  local summary="$output/summary_assemblies_ranked_mass.csv"
  local log="$output/run.log"

  if [[ ! -s "$control" ]]; then
    echo "[MISSING/EMPTY] $group/$name — $control"
    FAILED_CASES+=("$group/$name")
    return 0
  fi

  if (( ! FORCE )) && [[ -s "$summary" ]]; then
    echo "[SKIP] $group/$name — summary already exists"
    COMPLETED_RUNS+=("$group/$name")
    return 0
  fi

  if [[ -d "$output" ]]; then
    echo "[RESET] $group/$name — removing stale or partial output"
    rm -rf "$output"
  fi

  mkdir -p "$output"

  echo
  echo "======================================================================"
  echo "RUNNING: $group/$name"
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
    "${CAL_ARGS[@]}" \
    "$@" \
    2>&1 | tee "$log"

  local exit_code=${pipestatus[1]}

  if (( exit_code != 0 )); then
    echo "[FAIL] $group/$name — exit code $exit_code"
    FAILED_CASES+=("$group/$name")
    return 0
  fi

  if [[ ! -s "$summary" ]]; then
    echo "[FAIL] $group/$name — run exited successfully but summary is missing:"
    echo "       $summary"
    FAILED_CASES+=("$group/$name")
    return 0
  fi

  echo "[DONE] $group/$name"
  COMPLETED_RUNS+=("$group/$name")
}

combine_group() {
  local group="$1"
  shift

  local group_dir="$ROOT/$group"
  local runs_dir="$group_dir/runs"

  mkdir -p "$group_dir"

  echo
  echo "======================================================================"
  echo "COMBINING GROUP: $group"
  echo "OUTPUT: $group_dir"
  echo "======================================================================"

  python - "$group" "$group_dir" "$runs_dir" "$@" <<'PY'
import sys
import shutil
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

group = sys.argv[1]
group_dir = Path(sys.argv[2])
runs_dir = Path(sys.argv[3])
run_names = sys.argv[4:]

group_dir.mkdir(parents=True, exist_ok=True)

combined_csv_dir = group_dir / "combined_csvs"
combined_viz_dir = group_dir / "combined_visualizations"
variant_viz_dir = group_dir / "variant_visualizations"

combined_csv_dir.mkdir(exist_ok=True)
combined_viz_dir.mkdir(exist_ok=True)
variant_viz_dir.mkdir(exist_ok=True)

manifest_rows = []
all_csv_names = set()

# 1. Manifest + discover CSVs
for run_name in run_names:
    run_dir = runs_dir / run_name
    summary_mass = run_dir / "summary_assemblies_ranked_mass.csv"

    manifest_rows.append({
        "case_group": group,
        "case_variant": run_name,
        "run_dir": str(run_dir),
        "run_dir_exists": run_dir.exists(),
        "summary_mass_exists": summary_mass.exists(),
        "summary_mass_nonzero": summary_mass.exists() and summary_mass.stat().st_size > 0,
        "summary_mass_size_bytes": summary_mass.stat().st_size if summary_mass.exists() else 0,
    })

    if run_dir.exists():
        for path in run_dir.rglob("*.csv"):
            all_csv_names.add(path.name)

pd.DataFrame(manifest_rows).to_csv(group_dir / "run_manifest.csv", index=False)

# 2. Combine every CSV basename found across child runs
for csv_name in sorted(all_csv_names):
    frames = []

    for run_name in run_names:
        run_dir = runs_dir / run_name
        for path in run_dir.rglob(csv_name):
            if not path.exists() or path.stat().st_size == 0:
                continue
            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f"[WARN] Could not read {path}: {e}")
                continue

            df.insert(0, "case_group", group)
            df.insert(1, "case_variant", run_name)
            df.insert(2, "source_output_dir", str(run_dir))
            df.insert(3, "source_file", str(path.relative_to(run_dir)))
            frames.append(df)

    if not frames:
        continue

    combined = pd.concat(frames, ignore_index=True, sort=False)

    out_path = combined_csv_dir / csv_name
    combined.to_csv(out_path, index=False)
    print(f"[COMBINED CSV] {out_path} rows={len(combined)}")

    if csv_name in {
        "summary_assemblies_ranked_mass.csv",
        "summary_assemblies_ranked.csv",
        "summary_assemblies_ranked_mass_calibration_detail.csv",
    }:
        root_out = group_dir / csv_name
        combined.to_csv(root_out, index=False)
        print(f"[PROMOTED] {root_out}")

# 3. Copy per-run visualizations into one browsable folder
image_exts = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}

for run_name in run_names:
    run_dir = runs_dir / run_name
    dest_dir = variant_viz_dir / run_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        continue

    copied = 0
    for path in run_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in image_exts:
            rel = path.relative_to(run_dir)
            shutil.copy2(path, dest_dir / "__".join(rel.parts))
            copied += 1

    if copied:
        print(f"[COPIED VISUALS] {run_name}: {copied} files")

# 4. Combined visualizations from merged data
def read_csv_safely(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[WARN] Could not read {path}: {e}")
        return None

def pick_numeric_column(df, preferred):
    for c in preferred:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if df[c].notna().any():
                return c
    for c in df.columns:
        if any(token in c.lower() for token in ["mass", "gwp", "carbon", "co2"]):
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().any():
                df[c] = converted
                return c
    return None

def pick_group_column(df, preferred):
    for c in preferred:
        if c in df.columns:
            return c
    return None

mass_summary = read_csv_safely(group_dir / "summary_assemblies_ranked_mass.csv")

if mass_summary is not None and not mass_summary.empty:
    mass_col = pick_numeric_column(
        mass_summary,
        [
            "effective_mass", "adjusted_mass", "analytical_mass",
            "total_mass_kg", "total_material_mass_kg", "material_mass_kg",
            "mass_kg", "total_mass", "mass",
        ],
    )

    if mass_col:
        case_totals = (
            mass_summary.groupby("case_variant", dropna=False)[mass_col]
            .sum().sort_values(ascending=False)
        )

        plt.figure(figsize=(10, 5))
        case_totals.plot(kind="bar")
        plt.ylabel(mass_col)
        plt.title(f"{group}: total {mass_col} by variant")
        plt.tight_layout()
        plt.savefig(combined_viz_dir / "total_mass_by_variant.png", dpi=200)
        plt.close()

        group_col = pick_group_column(
            mass_summary,
            [
                "calibration_group", "material_family", "material_category",
                "material", "component_material", "component", "category",
                "floor_type", "floor_system",
            ],
        )

        if group_col:
            family_totals = (
                mass_summary.groupby(group_col, dropna=False)[mass_col]
                .sum().sort_values(ascending=False).head(25)
            )

            plt.figure(figsize=(12, 6))
            family_totals.plot(kind="bar")
            plt.ylabel(mass_col)
            plt.title(f"{group}: top {group_col} totals")
            plt.tight_layout()
            plt.savefig(combined_viz_dir / f"total_mass_by_{group_col}.png", dpi=200)
            plt.close()

            pivot = mass_summary.pivot_table(
                index="case_variant", columns=group_col, values=mass_col,
                aggfunc="sum", fill_value=0,
            )
            top_cols = pivot.sum(axis=0).sort_values(ascending=False).head(12).index
            pivot = pivot[top_cols]

            plt.figure(figsize=(12, 6))
            pivot.plot(kind="bar", stacked=True)
            plt.ylabel(mass_col)
            plt.title(f"{group}: {mass_col} by variant and {group_col}")
            plt.tight_layout()
            plt.savefig(combined_viz_dir / f"stacked_mass_by_variant_and_{group_col}.png", dpi=200)
            plt.close()

cal_detail = read_csv_safely(group_dir / "summary_assemblies_ranked_mass_calibration_detail.csv")

if cal_detail is not None and not cal_detail.empty:
    raw_col = pick_numeric_column(cal_detail, ["analytical_mass", "raw_mass", "mass_analytical"])
    adj_col = pick_numeric_column(cal_detail, ["adjusted_mass", "mass_adjusted"])
    eff_col = pick_numeric_column(cal_detail, ["effective_mass", "mass_effective"])

    cols = [c for c in [raw_col, adj_col, eff_col] if c]

    if cols:
        totals = cal_detail.groupby("case_variant", dropna=False)[cols].sum().sort_index()

        plt.figure(figsize=(12, 6))
        totals.plot(kind="bar")
        plt.ylabel("Mass")
        plt.title(f"{group}: analytical vs adjusted/effective mass")
        plt.tight_layout()
        plt.savefig(combined_viz_dir / "analytical_adjusted_effective_mass_by_variant.png", dpi=200)
        plt.close()

    factor_col = None
    for c in ["calibration_factor", "factor", "empirical_mass_factor"]:
        if c in cal_detail.columns:
            cal_detail[c] = pd.to_numeric(cal_detail[c], errors="coerce")
            factor_col = c
            break

    group_col = pick_group_column(
        cal_detail, ["calibration_group", "component", "material", "material_family"],
    )

    if factor_col and group_col:
        factors = (
            cal_detail.dropna(subset=[factor_col])
            .groupby(group_col, dropna=False)[factor_col]
            .median().sort_values(ascending=False)
        )
        nonunity = factors[(factors - 1.0).abs() > 1e-9]

        if not nonunity.empty:
            nonunity = nonunity.head(30)
            plt.figure(figsize=(12, 7))
            nonunity.plot(kind="bar")
            plt.ylabel("Calibration factor")
            plt.title(f"{group}: non-unity calibration factors exercised")
            plt.tight_layout()
            plt.savefig(combined_viz_dir / "nonunity_calibration_factors_exercised.png", dpi=200)
            plt.close()

print(f"[DONE COMBINE] {group}")
print(f"  Combined CSVs: {combined_csv_dir}")
print(f"  Promoted key CSVs: {group_dir}")
print(f"  Existing visuals copied to: {variant_viz_dir}")
print(f"  New combined visuals: {combined_viz_dir}")
PY
}

CF=setup/control_files

# WARNEFORD
run_variant warneford warneford_6.6 $CF/control_file_warneford_6.6.yaml
run_variant warneford warneford_7.5 $CF/control_file_warneford_7.5.yaml
run_variant warneford warneford_9.0 $CF/control_file_warneford_9.0.yaml
combine_group warneford warneford_6.6 warneford_7.5 warneford_9.0

# UCSB
run_variant ucsb ucsb $CF/control_file_ucsb.yaml "${PT[@]}"
combine_group ucsb ucsb

# HAWKINS
run_variant hawkins hawkins_concrete $CF/control_file_hawkins_concrete.yaml "${CONCRETE[@]}"
run_variant hawkins hawkins_steel    $CF/control_file_hawkins_steel.yaml    "${STEEL[@]}"
run_variant hawkins hawkins_timber   $CF/control_file_hawkins_timber.yaml   "${TIMBER[@]}"
combine_group hawkins hawkins_concrete hawkins_steel hawkins_timber

# MKA
run_variant mka mka_A $CF/control_file_mka_A.yaml "${TIMBER[@]}"
run_variant mka mka_B $CF/control_file_mka_B.yaml "${STEEL[@]}"
run_variant mka mka_C $CF/control_file_mka_C.yaml "${PT[@]}"
run_variant mka mka_D $CF/control_file_mka_D.yaml "${CONCRETE[@]}"
combine_group mka mka_A mka_B mka_C mka_D

# KUMAR
run_variant kumar kumar_mt    $CF/control_file_kumar_mt.yaml    "${TIMBER[@]}"
run_variant kumar kumar_steel $CF/control_file_kumar_steel.yaml "${STEEL[@]}"
run_variant kumar kumar_rc    $CF/control_file_kumar_rc.yaml    "${CONCRETE[@]}"
combine_group kumar kumar_mt kumar_steel kumar_rc

# ZEITZ
run_variant zeitz zeitz_precast        $CF/control_file_zeitz_precast.yaml        --floor-category precast
run_variant zeitz zeitz_cellular_steel $CF/control_file_zeitz_cellular_steel.yaml "${STEEL[@]}"
run_variant zeitz zeitz_pt             $CF/control_file_zeitz_pt.yaml             "${PT[@]}"
run_variant zeitz zeitz_mass_timber    $CF/control_file_zeitz_mass_timber.yaml    "${TIMBER[@]}"
combine_group zeitz zeitz_precast zeitz_cellular_steel zeitz_pt zeitz_mass_timber

# HEMMATI / ADOHI
run_variant hemmati_adohi hemmati_adohi_mt    $CF/control_file_hemmati_adohi_mt.yaml    "${TIMBER[@]}"
run_variant hemmati_adohi hemmati_adohi_steel $CF/control_file_hemmati_adohi_steel.yaml "${STEEL[@]}"
combine_group hemmati_adohi hemmati_adohi_mt hemmati_adohi_steel

# CHEN
run_variant chen chen_hybrid_basic   $CF/control_file_chen_hybrid_basic.yaml   "${CHEN_HYBRID[@]}"
run_variant chen chen_hybrid_stretch $CF/control_file_chen_hybrid_stretch.yaml "${CHEN_HYBRID[@]}"
combine_group chen chen_hybrid_basic chen_hybrid_stretch

# HAFEZ
typeset -ga HAFEZ_RUNS
HAFEZ_RUNS=()
for combo in 5st_5m 10st_5m 5st_7p5m 10st_7p5m; do
  for system in flatslab slabonbeams waffle; do
    name="hafez_${combo}_${system}"
    HAFEZ_RUNS+=("$name")
    run_variant hafez "$name" "$CF/control_file_${name}.yaml" "${CONCRETE[@]}"
  done
done
combine_group hafez "${HAFEZ_RUNS[@]}"

# PIEROBON
run_variant pierobon pierobon_rc                  $CF/control_file_pierobon_rc.yaml                  "${CONCRETE[@]}"
run_variant pierobon pierobon_hybrid_fireproofing $CF/control_file_pierobon_hybrid_fireproofing.yaml "${TIMBER[@]}"
run_variant pierobon pierobon_hybrid_charring     $CF/control_file_pierobon_hybrid_charring.yaml     "${TIMBER[@]}"
combine_group pierobon pierobon_rc pierobon_hybrid_fireproofing pierobon_hybrid_charring

# SEAOC
run_variant seaoc seaoc_concrete_pt_provisional     $CF/control_file_seaoc_concrete_pt_PROVISIONAL.yaml     "${PT[@]}"
run_variant seaoc seaoc_steel_composite_provisional $CF/control_file_seaoc_steel_composite_PROVISIONAL.yaml "${STEEL[@]}"
run_variant seaoc seaoc_heavy_timber_provisional    $CF/control_file_seaoc_heavy_timber_PROVISIONAL.yaml    "${TIMBER[@]}"
combine_group seaoc seaoc_concrete_pt_provisional seaoc_steel_composite_provisional seaoc_heavy_timber_provisional

# DODOO
run_variant dodoo dodoo_clt_synergy_provisional $CF/control_file_dodoo_clt_synergy_PROVISIONAL.yaml "${TIMBER[@]}"
combine_group dodoo dodoo_clt_synergy_provisional

# AL-NAJJAR
run_variant alnajjar alnajjar_modular_clt_provisional $CF/control_file_alnajjar_modular_clt_PROVISIONAL.yaml "${TIMBER[@]}"
combine_group alnajjar alnajjar_modular_clt_provisional

# IQBAL
run_variant iqbal iqbal_concrete   $CF/control_file_iqbal_concrete.yaml   "${CONCRETE[@]}"
run_variant iqbal iqbal_hybrid_4p5 $CF/control_file_iqbal_hybrid_4p5.yaml "${TIMBER[@]}"
run_variant iqbal iqbal_hybrid_3p0 $CF/control_file_iqbal_hybrid_3p0.yaml "${TIMBER[@]}"
combine_group iqbal iqbal_concrete iqbal_hybrid_4p5 iqbal_hybrid_3p0

# GU
run_variant gu gu_iuc_steel_provisional  $CF/control_file_gu_iuc_steel_PROVISIONAL.yaml  "${STEEL[@]}"
run_variant gu gu_iuc_timber_provisional $CF/control_file_gu_iuc_timber_PROVISIONAL.yaml "${TIMBER[@]}"
combine_group gu gu_iuc_steel_provisional gu_iuc_timber_provisional

# LIANG
run_variant liang liang_mass_timber_provisional $CF/control_file_liang_mass_timber_PROVISIONAL.yaml "${TIMBER[@]}"
run_variant liang liang_concrete_provisional    $CF/control_file_liang_concrete_PROVISIONAL.yaml    "${CONCRETE[@]}"
combine_group liang liang_mass_timber_provisional liang_concrete_provisional

# ROBERTSON
run_variant robertson robertson_concrete_provisional $CF/control_file_robertson_concrete_PROVISIONAL.yaml "${CONCRETE[@]}"
run_variant robertson robertson_timber_provisional   $CF/control_file_robertson_timber_PROVISIONAL.yaml   "${TIMBER[@]}"
combine_group robertson robertson_concrete_provisional robertson_timber_provisional

# BAHRAMI
run_variant bahrami bahrami_rc_provisional     $CF/control_file_bahrami_rc_PROVISIONAL.yaml     "${CONCRETE[@]}"
run_variant bahrami bahrami_timber_provisional $CF/control_file_bahrami_timber_PROVISIONAL.yaml "${TIMBER[@]}"
combine_group bahrami bahrami_rc_provisional bahrami_timber_provisional

# MUTLU
run_variant mutlu mutlu_rc_provisional     $CF/control_file_mutlu_rc_PROVISIONAL.yaml     "${CONCRETE[@]}"
run_variant mutlu mutlu_timber_provisional $CF/control_file_mutlu_timber_PROVISIONAL.yaml "${TIMBER[@]}"
combine_group mutlu mutlu_rc_provisional mutlu_timber_provisional

# HART ET AL. — RC, steel/composite, timber per geometry (CROSS-MODEL / SYNTHETIC)
typeset -ga HART_RUNS
HART_RUNS=()
for control in $CF/hart/control_file_hart_*_PROVISIONAL.yaml; do
  stem="${control:t:r}"
  case_name="${stem#control_file_}"
  case_name="${case_name%_PROVISIONAL}"

  run_variant hart "${case_name}_rc"     "$control" "${CONCRETE[@]}"
  run_variant hart "${case_name}_steel"  "$control" "${STEEL[@]}"
  run_variant hart "${case_name}_timber" "$control" "${TIMBER[@]}"
  HART_RUNS+=("${case_name}_rc" "${case_name}_steel" "${case_name}_timber")
done
combine_group hart "${HART_RUNS[@]}"

# BELIZARIO-SILVA ET AL. (2025) — design-level cross-model benchmark
typeset -ga BELIZARIO_RUNS
BELIZARIO_RUNS=()
for control in $CF/belizario/control_file_belizario_2025_*_PROVISIONAL.yaml; do
  stem="${control:t:r}"
  case_name="${stem#control_file_}"
  case_name="${case_name%_PROVISIONAL}"

  run_variant belizario "$case_name" "$control" "${CONCRETE[@]}"
  BELIZARIO_RUNS+=("$case_name")
done
combine_group belizario "${BELIZARIO_RUNS[@]}"

echo
echo "======================================================================"
echo "RUN COMPLETE"
echo "======================================================================"

if (( ${#FAILED_CASES[@]} )); then
  echo "[FAILED CASES]"
  printf ' - %s\n' "${FAILED_CASES[@]}"
  exit 1
else
  echo "[SUCCESS] All requested cases completed and combined."
fi
