#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import xarray as xr


@dataclass(frozen=True)
class Chunk:
    key: str
    start: str
    end: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run pressure GRIB download and NetCDF conversion as two separate worker pools."
    )
    parser.add_argument("--start", default=os.environ.get("PANGU_START_DATE", "2024-01-01-00"))
    parser.add_argument("--end", default=os.environ.get("PANGU_END_DATE", "2024-12-31-18"))
    parser.add_argument("--freq-hours", type=int, default=int(os.environ.get("PANGU_FREQ_HOURS", "6")))
    parser.add_argument("--chunk-days", type=int, default=int(os.environ.get("PANGU_CHUNK_DAYS", "7")))
    parser.add_argument("--output-dir", default=os.environ.get("PANGU_ONE_YEAR_DATA_DIR", "/srv/pangu_data_2024"))
    parser.add_argument(
        "--download-workers",
        type=int,
        default=int(os.environ.get("PANGU_DOWNLOAD_WORKERS", os.environ.get("PANGU_PARALLEL_WORKERS", "6"))),
    )
    parser.add_argument(
        "--convert-workers",
        type=int,
        default=int(os.environ.get("PANGU_CONVERT_WORKERS", "2")),
    )
    parser.add_argument("--max-retry", type=int, default=int(os.environ.get("PANGU_DOWNLOAD_RETRY", "3")))
    parser.add_argument("--force-redownload", action="store_true", default=os.environ.get("PANGU_FORCE_REDOWNLOAD") == "1")
    parser.add_argument("--dry-run", action="store_true", help="Print planned work without starting download/conversion.")
    parser.add_argument(
        "--log-dir",
        default=os.environ.get(
            "PANGU_PRESSURE_PIPELINE_LOG_DIR",
            "/webdav/MyData/PanguWeather/logs/pressure_pipeline_grib",
        ),
    )
    parser.add_argument(
        "--area",
        nargs=4,
        type=float,
        default=None,
        metavar=("N", "W", "S", "E"),
        help="Optional CDS area [north west south east].",
    )
    return parser.parse_args()


def to_dt(value):
    return datetime.strptime(value, "%Y-%m-%d-%H")


def build_key(start_dt, end_dt):
    return f"{start_dt.strftime('%Y%m%d%H')}_{end_dt.strftime('%Y%m%d%H')}"


def iter_chunks(start, end, freq_hours, chunk_days):
    current = to_dt(start)
    end_dt = to_dt(end)
    while current <= end_dt:
        chunk_end = current + timedelta(days=chunk_days) - timedelta(hours=freq_hours)
        if chunk_end > end_dt:
            chunk_end = end_dt
        yield Chunk(
            key=build_key(current, chunk_end),
            start=current.strftime("%Y-%m-%d-%H"),
            end=chunk_end.strftime("%Y-%m-%d-%H"),
        )
        current = chunk_end + timedelta(hours=freq_hours)


def validate_pressure_file(path):
    if not path.exists():
        return False
    try:
        with xr.open_dataset(path, cache=False) as ds:
            time_name = "time" if "time" in ds.coords else "valid_time"
            return (
                time_name in ds.coords
                and int(ds.sizes[time_name]) > 0
                and all(name in ds.data_vars for name in ["Z", "Q", "T", "U", "V"])
            )
    except Exception:
        return False


def find_active_downloaders():
    result = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=False)
    active = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_text, _, cmd = line.partition(" ")
        if not pid_text.isdigit():
            continue
        pid = int(pid_text)
        if pid == os.getpid():
            continue
        if "data_download/download_era5_cds_netcdf.py" in cmd or "scripts/download_pressure_parallel_grib.sh" in cmd:
            active.append((pid, cmd))
    return active


def raw_pressure_path(output_dir, key):
    return output_dir / f"upper_raw_{key}"


def final_pressure_path(output_dir, key):
    return output_dir / f"{key}_pl.nc"


def cleanup_download_artifacts(output_dir, key):
    patterns = [
        output_dir / f"upper_raw_{key}",
        output_dir / f"upper_raw_{key}.part001.grib",
        output_dir / f"upper_raw_{key}.part001.nc",
    ]
    for path in output_dir.glob(f"upper_raw_{key}.part*.grib"):
        patterns.append(path)
    for path in output_dir.glob(f"upper_raw_{key}.part*.nc"):
        patterns.append(path)
    for path in patterns:
        if path.exists():
            path.unlink()


def append_log(log_path, message):
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def run_stage(chunk, args, repo_root, stage):
    log_path = Path(args.log_dir) / f"{chunk.key}.log"
    cmd = [
        sys.executable,
        "data_download/download_era5_cds_netcdf.py",
        "--start",
        chunk.start,
        "--end",
        chunk.end,
        "--freq-hours",
        str(args.freq_hours),
        "--output-dir",
        str(args.output_dir),
        "--skip-surface",
        "--server-fast-grib",
    ]
    if args.area is not None:
        cmd.extend(["--area", *(str(value) for value in args.area)])
    if stage == "download":
        cmd.append("--download-pressure-only")
    elif stage == "convert":
        cmd.append("--convert-pressure-only")
    else:
        raise ValueError(stage)

    try:
        for attempt in range(1, args.max_retry + 1):
            if stage == "download":
                cleanup_download_artifacts(Path(args.output_dir), chunk.key)
            append_log(log_path, f"[{stage}] {chunk.key} attempt {attempt}/{args.max_retry}")
            with log_path.open("a", encoding="utf-8") as handle:
                result = subprocess.run(
                    cmd,
                    cwd=repo_root,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
            append_log(log_path, f"[{stage}-returncode] {chunk.key} rc={result.returncode}")
            if result.returncode == 0:
                if stage == "download" and raw_pressure_path(Path(args.output_dir), chunk.key).exists():
                    append_log(log_path, f"[{stage}-done] {chunk.key}")
                    return True
                if stage == "convert" and validate_pressure_file(final_pressure_path(Path(args.output_dir), chunk.key)):
                    append_log(log_path, f"[{stage}-done] {chunk.key}")
                    return True
            append_log(log_path, f"[{stage}-retry] {chunk.key} attempt {attempt}/{args.max_retry} failed")
    except Exception as exc:
        append_log(log_path, f"[{stage}-exception] {chunk.key} {type(exc).__name__}: {exc}")
        return False

    append_log(log_path, f"[{stage}-error] {chunk.key} failed after {args.max_retry} attempts")
    return False


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir)
    log_dir = Path(args.log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    chunks = list(iter_chunks(args.start, args.end, args.freq_hours, args.chunk_days))

    completed = []
    need_download = []
    ready_convert = deque()

    for chunk in chunks:
        final_path = final_pressure_path(output_dir, chunk.key)
        raw_path = raw_pressure_path(output_dir, chunk.key)
        if not args.force_redownload and validate_pressure_file(final_path):
            completed.append(chunk)
            continue
        if raw_path.exists() and not args.force_redownload:
            ready_convert.append(chunk)
        else:
            need_download.append(chunk)

    print(
        f"[plan] completed={len(completed)} ready_convert={len(ready_convert)} "
        f"need_download={len(need_download)} download_workers={args.download_workers} convert_workers={args.convert_workers}"
    , flush=True)

    if args.dry_run:
        return 0

    active = find_active_downloaders()
    if active:
        print("[error] found active downloader process(es); stop them before starting the pipeline:", flush=True)
        for pid, cmd in active:
            print(f"  pid={pid} cmd={cmd}", flush=True)
        return 2

    download_futures = {}
    convert_futures = {}
    failures = []
    need_download = deque(need_download)

    with ThreadPoolExecutor(max_workers=args.download_workers) as download_pool, ThreadPoolExecutor(
        max_workers=args.convert_workers
    ) as convert_pool:
        while need_download or ready_convert or download_futures or convert_futures:
            while need_download and len(download_futures) < args.download_workers:
                chunk = need_download.popleft()
                future = download_pool.submit(run_stage, chunk, args, repo_root, "download")
                download_futures[future] = chunk

            while ready_convert and len(convert_futures) < args.convert_workers:
                chunk = ready_convert.popleft()
                if not args.force_redownload and validate_pressure_file(final_pressure_path(output_dir, chunk.key)):
                    continue
                future = convert_pool.submit(run_stage, chunk, args, repo_root, "convert")
                convert_futures[future] = chunk

            pending = set(download_futures) | set(convert_futures)
            if not pending:
                continue
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    result = future.result()
                except Exception as exc:
                    result = False
                    if future in download_futures:
                        append_log(Path(args.log_dir) / f"{download_futures[future].key}.log", f"[future-exception] {type(exc).__name__}: {exc}")
                    elif future in convert_futures:
                        append_log(Path(args.log_dir) / f"{convert_futures[future].key}.log", f"[future-exception] {type(exc).__name__}: {exc}")
                if future in download_futures:
                    chunk = download_futures.pop(future)
                    if result:
                        ready_convert.append(chunk)
                    else:
                        failures.append((chunk.key, "download"))
                elif future in convert_futures:
                    chunk = convert_futures.pop(future)
                    if not result:
                        failures.append((chunk.key, "convert"))

    final_count = sum(1 for chunk in chunks if validate_pressure_file(final_pressure_path(output_dir, chunk.key)))
    print(f"[summary] valid pressure files: {final_count}/{len(chunks)}", flush=True)
    print(f"[summary] logs: {log_dir}", flush=True)
    if failures:
        print(f"[summary] failed stages: {failures}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())