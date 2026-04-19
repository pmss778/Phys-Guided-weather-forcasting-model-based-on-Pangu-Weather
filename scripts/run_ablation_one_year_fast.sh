#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONUNBUFFERED=1

# Canonical one-year ablation preset.
# Keep this aligned with PROJECT_CONTEXT.md unless intentionally overridden.
export PANGU_FILETYPE=${PANGU_FILETYPE:-netcdf}
export PANGU_MODEL=${PANGU_MODEL:-2D}
export PANGU_NUM_EPOCHS=${PANGU_NUM_EPOCHS:-5}
export PANGU_SUBSET_SIZE=${PANGU_SUBSET_SIZE:-none}
export PANGU_VALID_SUBSET_SIZE=${PANGU_VALID_SUBSET_SIZE:-none}
export PANGU_SKIP_VALIDATION=${PANGU_SKIP_VALIDATION:-0}
export PANGU_USE_AMP=${PANGU_USE_AMP:-1}
export PANGU_WARMUP_T=${PANGU_WARMUP_T:-1}

export PANGU_C=${PANGU_C:-64}
export PANGU_SPATIAL_STRIDE=${PANGU_SPATIAL_STRIDE:-32}
export PANGU_BATCH_SIZE=${PANGU_BATCH_SIZE:-16}
export PANGU_NUM_WORKERS=${PANGU_NUM_WORKERS:-2}
export PANGU_PIN_MEMORY=${PANGU_PIN_MEMORY:-1}
export PANGU_PERSISTENT_WORKERS=${PANGU_PERSISTENT_WORKERS:-1}
export PANGU_PREFETCH_FACTOR=${PANGU_PREFETCH_FACTOR:-2}

export PANGU_OPTIMIZER=${PANGU_OPTIMIZER:-adamw}
export PANGU_LR=${PANGU_LR:-5e-6}
export PANGU_TRAIN_SPLIT=${PANGU_TRAIN_SPLIT:-0.8}
export PANGU_GRAD_CLIP_NORM=${PANGU_GRAD_CLIP_NORM:-1.0}
export PANGU_SHUFFLE_SEED=${PANGU_SHUFFLE_SEED:-42}

export PANGU_TRAIN_DATA_PATH=${PANGU_TRAIN_DATA_PATH:-${PANGU_ONE_YEAR_DATA_DIR:-/srv/pangu_data_2024}}
export PANGU_VALID_DATA_PATH=${PANGU_VALID_DATA_PATH:-${PANGU_ONE_YEAR_DATA_DIR:-/srv/pangu_data_2024}}
export PANGU_PRESSURE_STATIC_PATH=${PANGU_PRESSURE_STATIC_PATH:-${PANGU_ONE_YEAR_STATIC_DIR:-/srv/pangu_data_2024_static}/pressure_zarr.npy}
export PANGU_SURFACE_STATIC_PATH=${PANGU_SURFACE_STATIC_PATH:-${PANGU_ONE_YEAR_STATIC_DIR:-/srv/pangu_data_2024_static}/surface_zarr.npy}

if [[ ! -f "$PANGU_PRESSURE_STATIC_PATH" || ! -f "$PANGU_SURFACE_STATIC_PATH" ]]; then
  FALLBACK_PRESSURE="$REPO_ROOT/constant_masks/pressure_zarr.npy"
  FALLBACK_SURFACE="$REPO_ROOT/constant_masks/surface_zarr.npy"
  if [[ -f "$FALLBACK_PRESSURE" && -f "$FALLBACK_SURFACE" ]]; then
    export PANGU_PRESSURE_STATIC_PATH="$FALLBACK_PRESSURE"
    export PANGU_SURFACE_STATIC_PATH="$FALLBACK_SURFACE"
    echo "[ablation-1y] static fallback: $PANGU_PRESSURE_STATIC_PATH"
  fi
fi

export PANGU_PAA_ALPHA=${PANGU_PAA_ALPHA:-0.15}
export PANGU_PHYS_LAMBDA=${PANGU_PHYS_LAMBDA:-0.10}
export PANGU_OP_LAMBDA=${PANGU_OP_LAMBDA:-0.05}
export PANGU_SPEC_LAMBDA=${PANGU_SPEC_LAMBDA:-0.02}

SEEDS=${PANGU_ABLATION_SEEDS:-"42"}
VARIANTS=${PANGU_ABLATION_VARIANTS:-"scl full"}
RUN_TAG=${PANGU_RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
RUN_LOG_DIR=${PANGU_LOG_DIR:-logs/ablation_one_year_fast_${RUN_TAG}}

# -------------------------------------------------------------------
# 修改部分：将所有输出重定向到单一目标日志文件
# -------------------------------------------------------------------
TARGET_LOG="/webdav/MyData/PanguWeather/logs/ablation_one_year_fast_serial_1y_seed42_lr5e6_ep5_20260415_102007/FINAL.log"
mkdir -p "$(dirname "$TARGET_LOG")"

# 如果希望终端也看到实时输出，可使用 "tee -a" 同时写入终端和日志，这里保持仅写入日志以简洁。
exec >> "$TARGET_LOG" 2>&1

# -------------------------------------------------------------------
# 原有检查与信息输出（现在都会进入 TARGET_LOG）
# -------------------------------------------------------------------
SFC_COUNT=$(find "$PANGU_TRAIN_DATA_PATH" -maxdepth 1 -type f -name '*_sfc.nc' | wc -l | awk '{print $1}')
PL_COUNT=$(find "$PANGU_TRAIN_DATA_PATH" -maxdepth 1 -type f -name '*_pl.nc' | wc -l | awk '{print $1}')

if [[ "$SFC_COUNT" -eq 0 || "$PL_COUNT" -eq 0 ]]; then
  echo "[error] One-year data directory is not ready yet: $PANGU_TRAIN_DATA_PATH"
  echo "[error] Need at least one *_sfc.nc and one *_pl.nc file"
  exit 2
fi

if [[ "$SFC_COUNT" -ne "$PL_COUNT" ]]; then
  echo "[error] Mismatched one-year data pairs in $PANGU_TRAIN_DATA_PATH: sfc=$SFC_COUNT pl=$PL_COUNT"
  exit 2
fi

if [[ ! -f "$PANGU_PRESSURE_STATIC_PATH" || ! -f "$PANGU_SURFACE_STATIC_PATH" ]]; then
  echo "[error] Normalization files are missing."
  echo "[error] Expected:"
  [[ -f "$PANGU_PRESSURE_STATIC_PATH" ]] || echo "  - $PANGU_PRESSURE_STATIC_PATH"
  [[ -f "$PANGU_SURFACE_STATIC_PATH" ]] || echo "  - $PANGU_SURFACE_STATIC_PATH"
  exit 2
fi

mkdir -p "$RUN_LOG_DIR"

echo "[ablation-1y] seeds=${SEEDS}"
echo "[ablation-1y] variants=${VARIANTS}"
echo "[ablation-1y] data=${PANGU_TRAIN_DATA_PATH}"
echo "[ablation-1y] pairs=sfc:${SFC_COUNT} pl:${PL_COUNT}"
echo "[ablation-1y] model=${PANGU_MODEL} C=${PANGU_C} stride=${PANGU_SPATIAL_STRIDE} batch=${PANGU_BATCH_SIZE} workers=${PANGU_NUM_WORKERS}"
echo "[ablation-1y] epochs=${PANGU_NUM_EPOCHS} optimizer=${PANGU_OPTIMIZER} lr=${PANGU_LR} warmup_t=${PANGU_WARMUP_T}"
echo "[ablation-1y] split=train:${PANGU_TRAIN_SPLIT} holdout:$(python3 - <<'PY'
split_ratio = float(__import__('os').environ.get('PANGU_TRAIN_SPLIT', '0.8'))
print(f"{1.0 - split_ratio:.1f}")
PY
) grad_clip=${PANGU_GRAD_CLIP_NORM} shuffle_seed=${PANGU_SHUFFLE_SEED}"
echo "[ablation-1y] log_dir=${RUN_LOG_DIR}"
echo "[ablation-1y] master_log=${TARGET_LOG} (all output merged here)"
echo "============================================================"
echo "EXPERIMENT START: $(date)"
echo "============================================================"

# -------------------------------------------------------------------
# 主循环：运行所有变体，输出全部进入 TARGET_LOG
# -------------------------------------------------------------------
for seed in $SEEDS; do
  export PANGU_SEED="$seed"
  for variant in $VARIANTS; do
    echo "[run] seed=${seed} variant=${variant} | $(date)"
    
    # 调用 run_variant.sh，其输出会被 exec 重定向捕获
    PANGU_LOG_DIR="$RUN_LOG_DIR" VARIANT="$variant" bash scripts/run_variant.sh
    
    echo "[done] seed=${seed} variant=${variant} | $(date)"
    echo "------------------------------------------------------------"
  done
done

# -------------------------------------------------------------------
# 后处理（可视化等）
# -------------------------------------------------------------------
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[done] dry run complete: $RUN_LOG_DIR"
  exit 0
fi

echo "[summary] Generating plots and CSV..."
PANGU_VARIANT_LOG_GLOB="$RUN_LOG_DIR/variant_*_seed*.log" \
PANGU_VARIANT_SUMMARY_CSV="$RUN_LOG_DIR/variant_one_year_fast_summary.csv" \
PANGU_VARIANT_SUMMARY_PNG="$RUN_LOG_DIR/variant_one_year_fast_summary.png" \
python3 scripts/visualize_small_ablation.py

echo "[done] summary: $RUN_LOG_DIR/variant_one_year_fast_summary.csv"
echo "============================================================"
echo "EXPERIMENT COMPLETED: $(date)"
echo "============================================================"