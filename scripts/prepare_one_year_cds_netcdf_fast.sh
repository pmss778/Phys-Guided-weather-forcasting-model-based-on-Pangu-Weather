#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONUNBUFFERED=1

OUT_DIR=${PANGU_ONE_YEAR_DATA_DIR:-/srv/pangu_data_2024}
STATIC_DIR=${PANGU_ONE_YEAR_STATIC_DIR:-/srv/pangu_data_2024_static}
START_DATE=${PANGU_START_DATE:-2024-01-01-00}
END_DATE=${PANGU_END_DATE:-2024-12-31-18}
CHUNK_DAYS=${PANGU_CHUNK_DAYS:-7}
FREQ_HOURS=${PANGU_FREQ_HOURS:-6}
MAX_RETRY=${PANGU_DOWNLOAD_RETRY:-3}
STATIC_SAMPLES=${PANGU_STATIC_SAMPLES:-256}
STATIC_SEED=${PANGU_STATIC_SEED:-42}
FORCE_STATIC=${PANGU_FORCE_STATIC_REBUILD:-0}
USE_FAST_GRIB=${PANGU_SERVER_FAST_GRIB:-0}
CDS_AREA=${PANGU_CDS_AREA:-}
REUSE_SURFACE_GRIB=${PANGU_REUSE_SURFACE_GRIB:-0}
SURFACE_GRIB_PATH=${PANGU_SURFACE_GRIB_PATH:-/srv/single_levels_global_2024_2025.grib}

mkdir -p "$OUT_DIR" "$STATIC_DIR"

to_gnu_date() {
  local ts="$1"
  echo "${ts:0:10} ${ts:11:2}:00:00"
}

cleanup_partial_artifacts() {
  find "$OUT_DIR" -maxdepth 1 \( -name 'surface_raw_*' -o -name 'upper_raw_*' -o -name '*.part*.grib' -o -name '*.part*.nc' \) -delete || true
}

run_download_chunk() {
  local start="$1"
  local end="$2"

  local cmd=(
    python3 data_download/download_era5_cds_netcdf.py
    --start "$start"
    --end "$end"
    --freq-hours "$FREQ_HOURS"
    --output-dir "$OUT_DIR"
  )

  if [[ "$USE_FAST_GRIB" == "1" ]]; then
    cmd+=(--server-fast-grib)
  fi

  if [[ -n "$CDS_AREA" ]]; then
    local north west south east
    read -r north west south east <<<"$CDS_AREA"
    cmd+=(--area "$north" "$west" "$south" "$east")
  fi

  "${cmd[@]}"
}

run_download_pressure_only_chunk() {
  local start="$1"
  local end="$2"

  local cmd=(
    python3 data_download/download_era5_cds_netcdf.py
    --start "$start"
    --end "$end"
    --freq-hours "$FREQ_HOURS"
    --output-dir "$OUT_DIR"
    --skip-surface
  )

  if [[ "$USE_FAST_GRIB" == "1" ]]; then
    cmd+=(--server-fast-grib)
  fi

  if [[ -n "$CDS_AREA" ]]; then
    local north west south east
    read -r north west south east <<<"$CDS_AREA"
    cmd+=(--area "$north" "$west" "$south" "$east")
  fi

  "${cmd[@]}"
}

cleanup_partial_artifacts

if [[ "$REUSE_SURFACE_GRIB" == "1" ]]; then
  if [[ ! -f "$SURFACE_GRIB_PATH" ]]; then
    echo "[error] requested GRIB reuse but file is missing: $SURFACE_GRIB_PATH"
    exit 2
  fi
  echo "[surface] reusing existing GRIB: $SURFACE_GRIB_PATH"
  python3 data_download/split_single_levels_grib_to_weekly_netcdf.py \
    --grib-path "$SURFACE_GRIB_PATH" \
    --output-dir "$OUT_DIR" \
    --start "$START_DATE" \
    --end "$END_DATE" \
    --freq-hours "$FREQ_HOURS" \
    --chunk-days "$CHUNK_DAYS"
fi

current_start="$START_DATE"
end_epoch=$(date -d "$(to_gnu_date "$END_DATE")" +%s)

while true; do
  current_epoch=$(date -d "$(to_gnu_date "$current_start")" +%s)
  if [[ "$current_epoch" -gt "$end_epoch" ]]; then
    break
  fi

  chunk_span_seconds=$((CHUNK_DAYS * 24 * 3600 - FREQ_HOURS * 3600))
  chunk_end_epoch=$((current_epoch + chunk_span_seconds))
  chunk_end=$(date -d "@${chunk_end_epoch}" +%Y-%m-%d-%H)
  if [[ "$chunk_end_epoch" -gt "$end_epoch" ]]; then
    chunk_end="$END_DATE"
    chunk_end_epoch=$end_epoch
  fi

  start="$current_start"
  end="$chunk_end"
  key="$(date -d "$(to_gnu_date "$start")" +%Y%m%d%H)_$(date -d "$(to_gnu_date "$end")" +%Y%m%d%H)"
  sfc="${OUT_DIR}/${key}_sfc.nc"
  pl="${OUT_DIR}/${key}_pl.nc"

  if [[ -f "$sfc" && -f "$pl" ]]; then
    echo "[skip] ${key} already exists"
    current_start=$(date -d "@$((chunk_end_epoch + FREQ_HOURS * 3600))" +%Y-%m-%d-%H)
    continue
  fi

  rm -f "$sfc" "$pl"
  cleanup_partial_artifacts

  echo "[download] ${key} -> ${start} to ${end}"
  ok=0
  for ((attempt=1; attempt<=MAX_RETRY; attempt++)); do
    if [[ "$REUSE_SURFACE_GRIB" == "1" ]]; then
      if run_download_pressure_only_chunk "$start" "$end"; then
        ok=1
        break
      fi
    elif run_download_chunk "$start" "$end"; then
      ok=1
      break
    fi
    echo "[retry] ${key}, attempt ${attempt}/${MAX_RETRY} failed"
    if [[ "$REUSE_SURFACE_GRIB" != "1" ]]; then
      rm -f "$sfc"
    fi
    rm -f "$pl"
    cleanup_partial_artifacts
  done

  if [[ "$ok" -ne 1 ]]; then
    echo "[error] failed downloading ${key} after ${MAX_RETRY} attempts"
    exit 2
  fi

  echo "[done] ${key}"
  current_start=$(date -d "@$((chunk_end_epoch + FREQ_HOURS * 3600))" +%Y-%m-%d-%H)
done

cleanup_partial_artifacts

sfc_count=$(find "$OUT_DIR" -maxdepth 1 -type f -name '*_sfc.nc' | wc -l | awk '{print $1}')
pl_count=$(find "$OUT_DIR" -maxdepth 1 -type f -name '*_pl.nc' | wc -l | awk '{print $1}')

if [[ "$sfc_count" -eq 0 || "$pl_count" -eq 0 ]]; then
  echo "[error] no ERA5 NetCDF pairs were prepared in $OUT_DIR"
  exit 2
fi

if [[ "$sfc_count" -ne "$pl_count" ]]; then
  echo "[error] mismatched ERA5 pair count: sfc=$sfc_count pl=$pl_count"
  exit 2
fi

echo "[summary] 2024 NetCDF pairs ready: sfc=$sfc_count pl=$pl_count"

pressure_static="$STATIC_DIR/pressure_zarr.npy"
surface_static="$STATIC_DIR/surface_zarr.npy"

if [[ "$FORCE_STATIC" == "1" || ! -f "$pressure_static" || ! -f "$surface_static" ]]; then
  echo "[static] building normalization files in $STATIC_DIR"
  python3 data_download/calculate_static_netcdf.py \
    --data-dir "$OUT_DIR" \
    --output-dir "$STATIC_DIR" \
    --samples "$STATIC_SAMPLES" \
    --seed "$STATIC_SEED"
else
  echo "[static] reuse existing normalization files in $STATIC_DIR"
fi

echo "[ready] training inputs are prepared"
echo "[ready] export the following variables before training:"
echo "export PANGU_FILETYPE=netcdf"
echo "export PANGU_TRAIN_DATA_PATH=$OUT_DIR"
echo "export PANGU_VALID_DATA_PATH=$OUT_DIR"
echo "export PANGU_PRESSURE_STATIC_PATH=$pressure_static"
echo "export PANGU_SURFACE_STATIC_PATH=$surface_static"
echo "python train.py"
echo "VARIANT=baseline PANGU_TRAIN_DATA_PATH=$OUT_DIR PANGU_VALID_DATA_PATH=$OUT_DIR PANGU_PRESSURE_STATIC_PATH=$pressure_static PANGU_SURFACE_STATIC_PATH=$surface_static bash scripts/run_variant.sh"