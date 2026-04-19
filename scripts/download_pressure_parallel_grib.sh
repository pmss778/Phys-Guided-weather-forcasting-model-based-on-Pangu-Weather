#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONUNBUFFERED=1

OUT_DIR=${PANGU_ONE_YEAR_DATA_DIR:-/srv/pangu_data_2024}
START_DATE=${PANGU_START_DATE:-2024-01-01-00}
END_DATE=${PANGU_END_DATE:-2024-12-31-18}
CHUNK_DAYS=${PANGU_CHUNK_DAYS:-7}
FREQ_HOURS=${PANGU_FREQ_HOURS:-6}
MAX_RETRY=${PANGU_DOWNLOAD_RETRY:-3}
PARALLEL_WORKERS=${PANGU_PARALLEL_WORKERS:-3}
CDS_AREA=${PANGU_CDS_AREA:-}
FORCE_REDOWNLOAD=${PANGU_FORCE_REDOWNLOAD:-0}
LOG_DIR=${PANGU_PRESSURE_PARALLEL_LOG_DIR:-$REPO_ROOT/logs/pressure_parallel_grib}

mkdir -p "$OUT_DIR" "$LOG_DIR"

to_gnu_date() {
  local ts="$1"
  echo "${ts:0:10} ${ts:11:2}:00:00"
}

build_key() {
  local start="$1"
  local end="$2"
  echo "$(date -d "$(to_gnu_date "$start")" +%Y%m%d%H)_$(date -d "$(to_gnu_date "$end")" +%Y%m%d%H)"
}

validate_pressure_file() {
  local path="$1"
  [[ -f "$path" ]] || return 1

  python3 - "$path" <<'PY'
import sys
import xarray as xr

path = sys.argv[1]
try:
    with xr.open_dataset(path, cache=False) as ds:
        time_name = "time" if "time" in ds.coords else "valid_time"
        ok = (
            time_name in ds.coords
            and int(ds.sizes[time_name]) > 0
            and all(name in ds.data_vars for name in ["Z", "Q", "T", "U", "V"])
        )
    raise SystemExit(0 if ok else 1)
except Exception:
    raise SystemExit(1)
PY
}

cleanup_key_artifacts() {
  local key="$1"
  rm -f \
    "$OUT_DIR/${key}_pl.nc" \
    "$OUT_DIR/upper_raw_${key}" \
    "$OUT_DIR/upper_raw_${key}.part"*.nc \
    "$OUT_DIR/upper_raw_${key}.part"*.grib
}

download_pressure_key() {
  local key="$1"
  local start="$2"
  local end="$3"
  local pl_path="$OUT_DIR/${key}_pl.nc"

  if [[ "$FORCE_REDOWNLOAD" != "1" ]] && validate_pressure_file "$pl_path"; then
    echo "[skip] ${key} already valid"
    return 0
  fi

  for ((attempt=1; attempt<=MAX_RETRY; attempt++)); do
    cleanup_key_artifacts "$key"

    local cmd=(
      python3 data_download/download_era5_cds_netcdf.py
      --start "$start"
      --end "$end"
      --freq-hours "$FREQ_HOURS"
      --output-dir "$OUT_DIR"
      --skip-surface
      --server-fast-grib
    )

    if [[ -n "$CDS_AREA" ]]; then
      local north west south east
      read -r north west south east <<<"$CDS_AREA"
      cmd+=(--area "$north" "$west" "$south" "$east")
    fi

    echo "[download] ${key} attempt ${attempt}/${MAX_RETRY}"
    if "${cmd[@]}" && validate_pressure_file "$pl_path"; then
      echo "[done] ${key}"
      return 0
    fi

    echo "[retry] ${key} attempt ${attempt}/${MAX_RETRY} failed"
  done

  echo "[error] ${key} failed after ${MAX_RETRY} attempts"
  return 1
}

check_no_existing_downloader() {
  local current_pid="$$"
  local active
  active=$(ps -eo pid=,args= | grep 'download_era5_cds_netcdf.py' | grep -v grep | awk '{print $1}') || true
  if [[ -n "$active" ]]; then
    echo "[error] found active downloader process(es): ${active}"
    echo "[error] wait for current week to finish before starting parallel GRIB pressure downloads"
    exit 2
  fi
}

launch_all_missing_keys() {
  local current_start="$START_DATE"
  local end_epoch
  local active_jobs=0
  local fail=0
  end_epoch=$(date -d "$(to_gnu_date "$END_DATE")" +%s)

  while true; do
    local current_epoch
    current_epoch=$(date -d "$(to_gnu_date "$current_start")" +%s)
    if [[ "$current_epoch" -gt "$end_epoch" ]]; then
      break
    fi

    local chunk_span_seconds chunk_end_epoch chunk_end start end key log_path
    chunk_span_seconds=$((CHUNK_DAYS * 24 * 3600 - FREQ_HOURS * 3600))
    chunk_end_epoch=$((current_epoch + chunk_span_seconds))
    chunk_end=$(date -d "@${chunk_end_epoch}" +%Y-%m-%d-%H)
    if [[ "$chunk_end_epoch" -gt "$end_epoch" ]]; then
      chunk_end="$END_DATE"
      chunk_end_epoch=$end_epoch
    fi

    start="$current_start"
    end="$chunk_end"
    key="$(build_key "$start" "$end")"
    log_path="$LOG_DIR/${key}.log"

    if [[ "$FORCE_REDOWNLOAD" != "1" ]] && validate_pressure_file "$OUT_DIR/${key}_pl.nc"; then
      echo "[skip] ${key} already valid"
      current_start=$(date -d "@$((chunk_end_epoch + FREQ_HOURS * 3600))" +%Y-%m-%d-%H)
      continue
    fi

    echo "[launch] ${key} -> ${log_path}"
    (
      set -euo pipefail
      download_pressure_key "$key" "$start" "$end"
    ) >"$log_path" 2>&1 &

    active_jobs=$((active_jobs + 1))
    if [[ "$active_jobs" -ge "$PARALLEL_WORKERS" ]]; then
      if ! wait -n; then
        fail=1
      fi
      active_jobs=$((active_jobs - 1))
    fi

    current_start=$(date -d "@$((chunk_end_epoch + FREQ_HOURS * 3600))" +%Y-%m-%d-%H)
  done

  while [[ "$active_jobs" -gt 0 ]]; do
    if ! wait -n; then
      fail=1
    fi
    active_jobs=$((active_jobs - 1))
  done

  if [[ "$fail" -ne 0 ]]; then
    echo "[error] one or more parallel GRIB pressure jobs failed"
    exit 2
  fi
}

check_no_existing_downloader
launch_all_missing_keys

pl_count=$(find "$OUT_DIR" -maxdepth 1 -type f -name '*_pl.nc' | wc -l | awk '{print $1}')
echo "[summary] valid/created pressure files now present: ${pl_count}"
echo "[summary] logs: ${LOG_DIR}"