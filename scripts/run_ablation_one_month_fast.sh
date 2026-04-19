#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONUNBUFFERED=1

# Fast preset targeting one-month (Jan 2024) ablation.
export PANGU_FILETYPE=${PANGU_FILETYPE:-netcdf}
export PANGU_MODEL=${PANGU_MODEL:-2D}
export PANGU_NUM_EPOCHS=${PANGU_NUM_EPOCHS:-10}
export PANGU_BATCH_SIZE=${PANGU_BATCH_SIZE:-8}
export PANGU_SUBSET_SIZE=${PANGU_SUBSET_SIZE:-none}
export PANGU_VALID_SUBSET_SIZE=${PANGU_VALID_SUBSET_SIZE:-20}
export PANGU_SKIP_VALIDATION=${PANGU_SKIP_VALIDATION:-0}
export PANGU_USE_AMP=${PANGU_USE_AMP:-1}

export PANGU_C=${PANGU_C:-8}
export PANGU_SPATIAL_STRIDE=${PANGU_SPATIAL_STRIDE:-32}
export PANGU_NUM_WORKERS=${PANGU_NUM_WORKERS:-0}
export PANGU_PIN_MEMORY=${PANGU_PIN_MEMORY:-0}
export PANGU_PERSISTENT_WORKERS=${PANGU_PERSISTENT_WORKERS:-0}
export PANGU_PREFETCH_FACTOR=${PANGU_PREFETCH_FACTOR:-2}

export PANGU_OPTIMIZER=${PANGU_OPTIMIZER:-adamw}
export PANGU_LR=${PANGU_LR:-5e-4}
export PANGU_WEIGHT_DECAY=${PANGU_WEIGHT_DECAY:-1e-5}

SRC_DATA_DIR=${PANGU_ONE_MONTH_SRC_DATA_DIR:-$REPO_ROOT/my_data/cds_netcdf}
ONE_MONTH_DATA_DIR=${PANGU_ONE_MONTH_DATA_DIR:-$REPO_ROOT/my_data/cds_netcdf_1m}

mkdir -p "$ONE_MONTH_DATA_DIR"
rm -f "$ONE_MONTH_DATA_DIR"/*_sfc.nc "$ONE_MONTH_DATA_DIR"/*_pl.nc
cp -f "$SRC_DATA_DIR"/202401*_sfc.nc "$ONE_MONTH_DATA_DIR"/
cp -f "$SRC_DATA_DIR"/202401*_pl.nc "$ONE_MONTH_DATA_DIR"/

export PANGU_TRAIN_DATA_PATH="$ONE_MONTH_DATA_DIR"
export PANGU_VALID_DATA_PATH="$ONE_MONTH_DATA_DIR"
export PANGU_PRESSURE_STATIC_PATH=${PANGU_PRESSURE_STATIC_PATH:-$REPO_ROOT/constant_masks/pressure_zarr.npy}
export PANGU_SURFACE_STATIC_PATH=${PANGU_SURFACE_STATIC_PATH:-$REPO_ROOT/constant_masks/surface_zarr.npy}

export PANGU_PAA_ALPHA=${PANGU_PAA_ALPHA:-0.15}
export PANGU_PHYS_LAMBDA=${PANGU_PHYS_LAMBDA:-0.10}
export PANGU_OP_LAMBDA=${PANGU_OP_LAMBDA:-0.05}
export PANGU_SPEC_LAMBDA=${PANGU_SPEC_LAMBDA:-0.02}

SEEDS=${PANGU_ABLATION_SEEDS:-"1"}
VARIANTS=${PANGU_ABLATION_VARIANTS:-"baseline paa_phys scl full"}

JAN_SFC_COUNT=$(find "$PANGU_TRAIN_DATA_PATH" -maxdepth 1 -type f -name '202401*_sfc.nc' | wc -l | awk '{print $1}')
JAN_PL_COUNT=$(find "$PANGU_TRAIN_DATA_PATH" -maxdepth 1 -type f -name '202401*_pl.nc' | wc -l | awk '{print $1}')

if [[ "$JAN_SFC_COUNT" -eq 0 || "$JAN_PL_COUNT" -eq 0 ]]; then
  echo "[error] January NetCDF files not found in $PANGU_TRAIN_DATA_PATH"
  echo "[hint] expected files like 2024010100_2024010718_{sfc,pl}.nc"
  exit 2
fi

mkdir -p logs

echo "[ablation-1m] Jan files: sfc=$JAN_SFC_COUNT pl=$JAN_PL_COUNT"
echo "[ablation-1m] seeds=${SEEDS}"
echo "[ablation-1m] variants=${VARIANTS}"
echo "[ablation-1m] data=${PANGU_TRAIN_DATA_PATH}"

for seed in $SEEDS; do
  export PANGU_SEED="$seed"
  for variant in $VARIANTS; do
    echo "[run] seed=${seed} variant=${variant}"
    VARIANT="$variant" bash scripts/run_variant.sh 2>&1 | tee "logs/ablation1m_${variant}_seed${seed}.log"
  done
done

PANGU_VARIANT_LOG_GLOB="logs/variant_*_seed*.log" \
PANGU_VARIANT_SUMMARY_CSV="logs/variant_one_month_fast_summary.csv" \
PANGU_VARIANT_SUMMARY_PNG="logs/variant_one_month_fast_summary.png" \
python3 scripts/visualize_small_ablation.py

echo "[done] summary: logs/variant_one_month_fast_summary.csv"
