import argparse
import os
from datetime import datetime, timedelta

import cdsapi
import xarray as xr


SURFACE_VARIABLES = [
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
]

PRESSURE_VARIABLES = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
]

PRESSURE_LEVELS = ["1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100", "50"]
PRESSURE_CHUNK_DAYS = 7


def parse_args():
    parser = argparse.ArgumentParser(description="Download ERA5 from CDS in one request per dataset and save as *_sfc.nc/*_pl.nc.")
    parser.add_argument("--start", required=True, help="Start datetime, format YYYY-MM-DD-HH")
    parser.add_argument("--end", required=True, help="End datetime, format YYYY-MM-DD-HH")
    parser.add_argument("--freq-hours", type=int, default=6, help="Sampling interval in hours")
    parser.add_argument("--output-dir", required=True, help="Directory where netcdf files are saved")
    parser.add_argument(
        "--area",
        nargs=4,
        type=float,
        default=None,
        metavar=("N", "W", "S", "E"),
        help="Optional CDS area [north west south east]. Omit for true global request without area extraction.",
    )
    parser.add_argument(
        "--server-fast-grib",
        action="store_true",
        help="Request GRIB from CDS and convert locally to NetCDF (faster server-side, less waiting).",
    )
    parser.add_argument(
        "--skip-surface",
        action="store_true",
        help="Skip single-level retrieval/output and only process pressure-level data.",
    )
    parser.add_argument(
        "--skip-pressure",
        action="store_true",
        help="Skip pressure-level retrieval/output and only process single-level data.",
    )
    parser.add_argument(
        "--download-pressure-only",
        action="store_true",
        help="Only download and merge pressure raw files into upper_raw_* without creating *_pl.nc.",
    )
    parser.add_argument(
        "--convert-pressure-only",
        action="store_true",
        help="Only convert an existing upper_raw_* pressure file into *_pl.nc without contacting CDS.",
    )
    return parser.parse_args()


def normalize_surface(ds):
    if "valid_time" in ds and "time" in ds.coords:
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


def normalize_pressure(ds):
    if "valid_time" in ds and "time" in ds.coords:
        ds = ds.assign_coords(time=ds["valid_time"]).drop_vars("valid_time")
    rename_map = {
        "z": "Z",
        "q": "Q",
        "t": "T",
        "u": "U",
        "v": "V",
        "valid_time": "time",
        "latitude": "lat",
        "longitude": "lon",
        "pressure_level": "level",
        "isobaricInhPa": "level",
    }
    present = {k: v for k, v in rename_map.items() if k in ds.variables or k in ds.coords}
    ds = ds.rename(present)
    drop_coords = [name for name in ("number", "step") if name in ds.coords or name in ds.variables]
    if drop_coords:
        ds = ds.drop_vars(drop_coords)
    return ds[["Z", "Q", "T", "U", "V"]]


def decode_pressure_dataset(path):
    ds = xr.open_dataset(path, decode_cf=False)
    drop_coords = [name for name in ("number", "step") if name in ds.coords or name in ds.variables]
    if drop_coords:
        ds = ds.drop_vars(drop_coords)
    return xr.decode_cf(ds)


def convert_pressure_file(raw_path, pressure_out, start_dt, end_dt):
    ds_pressure = trim_time_range(normalize_pressure(decode_pressure_dataset(raw_path)), start_dt, end_dt)
    ds_pressure.to_netcdf(pressure_out)
    ds_pressure.close()


def trim_time_range(ds, start_dt, end_dt):
    if "time" not in ds.coords:
        return ds
    return ds.sel(time=slice(start_dt, end_dt))


def build_time_steps(start_dt, end_dt, freq_hours):
    steps = []
    current = start_dt
    while current <= end_dt:
        steps.append(current)
        current += timedelta(hours=freq_hours)
    return steps


def build_output_paths(output_dir, start_dt, end_dt):
    key = f"{start_dt.strftime('%Y%m%d%H')}_{end_dt.strftime('%Y%m%d%H')}"
    surface_out = os.path.join(output_dir, f"{key}_sfc.nc")
    pressure_out = os.path.join(output_dir, f"{key}_pl.nc")
    return key, surface_out, pressure_out


def open_dataset_local(path, use_grib):
    if use_grib:
        return xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    return xr.open_dataset(path)


def build_cds_request_fields(steps):
    return {
        "year": sorted({dt.strftime("%Y") for dt in steps}),
        "month": sorted({dt.strftime("%m") for dt in steps}),
        "day": sorted({dt.strftime("%d") for dt in steps}),
        "time": sorted({dt.strftime("%H:00") for dt in steps}),
    }


def chunk_days_in_month(steps, chunk_days):
    by_month = {}
    for dt in steps:
        key = (dt.strftime("%Y"), dt.strftime("%m"))
        by_month.setdefault(key, set()).add(dt.strftime("%d"))

    for (year, month) in sorted(by_month.keys()):
        day_list = sorted(by_month[(year, month)])
        for i in range(0, len(day_list), chunk_days):
            yield year, month, day_list[i : i + chunk_days]


def retrieve_pressure_chunked(client, base_request, steps, output_path, chunk_days, use_grib):
    datasets = []
    chunk_ext = "grib" if use_grib else "nc"

    for idx, (year, month, day_chunk) in enumerate(chunk_days_in_month(steps, chunk_days), start=1):
        chunk_path = f"{output_path}.part{idx:03d}.{chunk_ext}"
        chunk_request = dict(base_request)
        chunk_request["year"] = [year]
        chunk_request["month"] = [month]
        chunk_request["day"] = day_chunk
        print(
            f"Downloading pressure chunk {idx}: {year}-{month}-{day_chunk[0]} -> "
            f"{year}-{month}-{day_chunk[-1]} ({len(day_chunk)} days)"
        )
        client.retrieve("reanalysis-era5-pressure-levels", chunk_request, chunk_path)
        datasets.append(open_dataset_local(chunk_path, use_grib=use_grib))

    time_dim = "valid_time" if "valid_time" in datasets[0].dims else "time"
    merged = xr.concat(datasets, dim=time_dim).sortby(time_dim)
    drop_coords = [name for name in ("number", "step") if name in merged.coords or name in merged.variables]
    if drop_coords:
        merged = merged.drop_vars(drop_coords)
    merged.to_netcdf(output_path)

    for ds in datasets:
        ds.close()

    for idx in range(1, len(datasets) + 1):
        os.remove(f"{output_path}.part{idx:03d}.{chunk_ext}")

    merged.close()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    start_dt = datetime.strptime(args.start, "%Y-%m-%d-%H")
    end_dt = datetime.strptime(args.end, "%Y-%m-%d-%H")
    if end_dt < start_dt:
        raise ValueError("--end must be >= --start")

    client = cdsapi.Client()
    use_grib = bool(args.server_fast_grib)
    requested_format = "grib" if use_grib else "netcdf"

    if args.skip_surface and args.skip_pressure:
        raise ValueError("--skip-surface and --skip-pressure cannot both be set")
    if args.download_pressure_only and args.convert_pressure_only:
        raise ValueError("--download-pressure-only and --convert-pressure-only cannot both be set")
    if (args.download_pressure_only or args.convert_pressure_only) and not args.skip_surface:
        raise ValueError("--download-pressure-only/--convert-pressure-only require --skip-surface")
    if (args.download_pressure_only or args.convert_pressure_only) and args.skip_pressure:
        raise ValueError("--download-pressure-only/--convert-pressure-only cannot be used with --skip-pressure")

    steps = build_time_steps(start_dt, end_dt, args.freq_hours)
    request_time_args = build_cds_request_fields(steps)
    key, surface_out, pressure_out = build_output_paths(args.output_dir, start_dt, end_dt)
    surface_tmp = os.path.join(args.output_dir, f"surface_raw_{key}.{requested_format}")
    pressure_tmp = os.path.join(args.output_dir, f"upper_raw_{key}")

    print(f"Downloading ERA5 once for {args.start} -> {args.end} ...")

    if not args.skip_surface:
        surface_request = {
            "product_type": ["reanalysis"],
            "variable": SURFACE_VARIABLES,
            **request_time_args,
            "data_format": requested_format,
            "download_format": "unarchived",
        }
        if args.area is not None:
            surface_request["area"] = args.area

        client.retrieve("reanalysis-era5-single-levels", surface_request, surface_tmp)
        ds_surface = trim_time_range(normalize_surface(open_dataset_local(surface_tmp, use_grib=use_grib)), start_dt, end_dt)
        ds_surface.to_netcdf(surface_out)
        ds_surface.close()
        os.remove(surface_tmp)
        print(f"Saved: {surface_out}")

    if not args.skip_pressure:
        pressure_request = {
            "product_type": ["reanalysis"],
            "variable": PRESSURE_VARIABLES,
            "pressure_level": PRESSURE_LEVELS,
            **request_time_args,
            "data_format": requested_format,
            "download_format": "unarchived",
        }
        if args.area is not None:
            pressure_request["area"] = args.area
        if not args.convert_pressure_only:
            retrieve_pressure_chunked(client, pressure_request, steps, pressure_tmp, PRESSURE_CHUNK_DAYS, use_grib=use_grib)
        if args.download_pressure_only:
            print(f"Saved raw pressure file: {pressure_tmp}")
        else:
            if not os.path.exists(pressure_tmp):
                raise FileNotFoundError(f"Raw pressure file not found: {pressure_tmp}")
            convert_pressure_file(pressure_tmp, pressure_out, start_dt, end_dt)
            os.remove(pressure_tmp)
            print(f"Saved: {pressure_out}")


if __name__ == "__main__":
    main()
