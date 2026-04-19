#!/usr/bin/env bash
set -euo pipefail

# One-command pluggable run launcher.
# Usage:
#   VARIANT=baseline bash scripts/run_variant.sh
#   VARIANT=full PANGU_NUM_EPOCHS=1 PANGU_SUBSET_SIZE=2 bash scripts/run_variant.sh

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
export PANGU_SPATIAL_STRIDE=2
export PYTHONUNBUFFERED=1
export VARIANT=${VARIANT:-baseline}
export DRY_RUN=${DRY_RUN:-0}

# Safe low-memory defaults (can be overridden by env)
export PANGU_FILETYPE=${PANGU_FILETYPE:-netcdf}
export PANGU_MODEL=${PANGU_MODEL:-2D}
export PANGU_NUM_EPOCHS=${PANGU_NUM_EPOCHS:-1}
export PANGU_SUBSET_SIZE=${PANGU_SUBSET_SIZE:-2}
export PANGU_VALID_SUBSET_SIZE=${PANGU_VALID_SUBSET_SIZE:-1}
export PANGU_SKIP_VALIDATION=${PANGU_SKIP_VALIDATION:-0}
export PANGU_C=${PANGU_C:-4}
export PANGU_SPATIAL_STRIDE=${PANGU_SPATIAL_STRIDE:-64}
export PANGU_NUM_WORKERS=${PANGU_NUM_WORKERS:-0}
export PANGU_PIN_MEMORY=${PANGU_PIN_MEMORY:-0}
export PANGU_OPTIMIZER=${PANGU_OPTIMIZER:-sgd}
export PANGU_LR=${PANGU_LR:-1e-3}

export PANGU_TRAIN_DATA_PATH=${PANGU_TRAIN_DATA_PATH:-/tmp/pangu_local/cds_netcdf}
export PANGU_VALID_DATA_PATH=${PANGU_VALID_DATA_PATH:-/tmp/pangu_local/cds_netcdf}
export PANGU_PRESSURE_STATIC_PATH=${PANGU_PRESSURE_STATIC_PATH:-/tmp/pangu_local/constant_masks/pressure_zarr.npy}
export PANGU_SURFACE_STATIC_PATH=${PANGU_SURFACE_STATIC_PATH:-/tmp/pangu_local/constant_masks/surface_zarr.npy}

# Default all modules off, then selectively enable.
export PANGU_PAA_ENABLE=0
export PANGU_PHYS_ENABLE=0
export PANGU_OP_ENABLE=0
export PANGU_SPEC_ENABLE=0
export PANGU_SCL_ENABLE=0

case "$VARIANT" in
  baseline)
    ;;
  paa)
    export PANGU_PAA_ENABLE=1
    ;;
  phys)
    export PANGU_PHYS_ENABLE=1
    ;;
  op)
    export PANGU_OP_ENABLE=1
    ;;
  spec)
    export PANGU_SPEC_ENABLE=1
    ;;
  scl)
    export PANGU_SCL_ENABLE=1
    ;;
  paa_phys)
    export PANGU_PAA_ENABLE=1
    export PANGU_PHYS_ENABLE=1
    ;;
  paa_phys_op)
    export PANGU_PAA_ENABLE=1
    export PANGU_PHYS_ENABLE=1
    export PANGU_OP_ENABLE=1
    ;;
  full)
    export PANGU_PAA_ENABLE=1
    export PANGU_PHYS_ENABLE=1
    export PANGU_OP_ENABLE=1
    export PANGU_SPEC_ENABLE=1
    export PANGU_SCL_ENABLE=1
    ;;
  *)
    echo "Unknown VARIANT=$VARIANT"
    echo "Supported: baseline paa phys op spec scl paa_phys paa_phys_op full"
    exit 2
    ;;
esac

mkdir -p logs
export PANGU_LOG_DIR=${PANGU_LOG_DIR:-logs}
mkdir -p "$PANGU_LOG_DIR"
LOG_FILE="$PANGU_LOG_DIR/variant_${VARIANT}_seed${PANGU_SEED:-1}_$(date +%Y%m%d_%H%M%S).log"

echo "[run_variant] VARIANT=$VARIANT"
echo "[run_variant] log=$LOG_FILE"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[run_variant] DRY_RUN=1, skip training."
  env | rg '^PANGU_|^VARIANT|^DRY_RUN' | sort
  exit 0
fi

python3 -u train.py 2>&1 | tee "$LOG_FILE"
