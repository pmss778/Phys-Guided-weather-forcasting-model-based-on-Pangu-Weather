import argparse
import os
from datetime import datetime, timedelta

import xarray as xr


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split an existing ERA5 single-level GRIB file into weekly *_sfc.nc files compatible with training."
    )
    parser.add_argument("--grib-path", required=True, help="Path to the existing single-level ERA5 GRIB file")
    parser.add_argument("--output-dir", required=True, help="Directory where weekly *_sfc.nc files are written")
    parser.add_argument("--start", required=True, help="Start datetime, format YYYY-MM-DD-HH")
    parser.add_argument("--end", required=True, help="End datetime, format YYYY-MM-DD-HH")
    parser.add_argument("--freq-hours", type=int, default=6, help="Sampling interval in hours")
    parser.add_argument("--chunk-days", type=int, default=7, help="Number of days per output NetCDF file")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing *_sfc.nc files")
    return parser.parse_args()


def normalize_surface(ds):
    if "valid_time" in ds.coords and "time" in ds.coords:
        ds = ds.assign_coords(time=ds["valid_time"]).drop_vars("valid_time")
    rename_map = {
        "msl": "MSL",
        "u10": "U10M",
        "v10": "V10M",
        "t2m": "T2M",
        "valid_time": "time",
        "latitude": "lat",
        "longitude": "lon",
    }
    present = {k: v for k, v in rename_map.items() if k in ds.variables or k in ds.coords}
    ds = ds.rename(present)
    drop_coords = [name for name in ("number", "step", "surface") if name in ds.coords or name in ds.variables]
    if drop_coords:
        ds = ds.drop_vars(drop_coords)
    return ds[["MSL", "U10M", "V10M", "T2M"]]


def build_output_paths(output_dir, start_dt, end_dt):
    key = f"{start_dt.strftime('%Y%m%d%H')}_{end_dt.strftime('%Y%m%d%H')}"
    surface_out = os.path.join(output_dir, f"{key}_sfc.nc")
    pressure_out = os.path.join(output_dir, f"{key}_pl.nc")
    return key, surface_out, pressure_out


def iter_time_chunks(start_dt, end_dt, chunk_days, freq_hours):
    current = start_dt
    while current <= end_dt:
        chunk_end = current + timedelta(days=chunk_days) - timedelta(hours=freq_hours)
        if chunk_end > end_dt:
            chunk_end = end_dt
        yield current, chunk_end
        current = chunk_end + timedelta(hours=freq_hours)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    start_dt = datetime.strptime(args.start, "%Y-%m-%d-%H")
    end_dt = datetime.strptime(args.end, "%Y-%m-%d-%H")
    if end_dt < start_dt:
        raise ValueError("--end must be >= --start")

    print(f"Opening GRIB: {args.grib_path}", flush=True)
    ds = xr.open_dataset(args.grib_path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    ds = normalize_surface(ds).sortby("time")

    try:
        trimmed = ds.sel(time=slice(start_dt, end_dt))
        if trimmed.sizes.get("time", 0) == 0:
            raise ValueError("Selected time range has no records in the GRIB file")

        for chunk_start, chunk_end in iter_time_chunks(start_dt, end_dt, args.chunk_days, args.freq_hours):
            _, surface_out, _ = build_output_paths(args.output_dir, chunk_start, chunk_end)
            if os.path.exists(surface_out) and not args.overwrite:
                print(f"[skip] {os.path.basename(surface_out)} already exists", flush=True)
                continue

            temp_out = surface_out + ".tmp"
            if os.path.exists(temp_out):
                os.remove(temp_out)

            print(
                f"[write] {os.path.basename(surface_out)} from {chunk_start.strftime('%Y-%m-%d-%H')} to {chunk_end.strftime('%Y-%m-%d-%H')}",
                flush=True,
            )
            chunk = trimmed.sel(time=slice(chunk_start, chunk_end))
            if chunk.sizes.get("time", 0) == 0:
                print(f"[skip] no records for {os.path.basename(surface_out)}", flush=True)
                continue

            chunk.to_netcdf(temp_out)
            os.replace(temp_out, surface_out)

    finally:
        ds.close()


if __name__ == "__main__":
    main()