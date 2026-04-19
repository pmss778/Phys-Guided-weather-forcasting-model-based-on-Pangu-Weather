import argparse
import os

import xarray as xr


DEFAULT_SOURCE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr"
DEFAULT_VARIABLES = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
]
DEFAULT_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]


def parse_args():
    parser = argparse.ArgumentParser(description="Download/subset ERA5 WeatherBench2 Zarr into a local training Zarr.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Input Zarr store (can be gs://...)")
    parser.add_argument("--output", required=True, help="Output local Zarr path, e.g. my_data/era_subset.zarr")
    parser.add_argument("--start-date", default="1979-01-01", help="Start date (inclusive), format YYYY-MM-DD")
    parser.add_argument("--end-date", default=None, help="End date (inclusive), format YYYY-MM-DD")
    parser.add_argument("--time-stride", type=int, default=6, help="Keep every Nth hour (6 creates 6-hourly data)")
    parser.add_argument("--variables", nargs="+", default=DEFAULT_VARIABLES, help="Variables to keep")
    parser.add_argument("--levels", nargs="+", type=int, default=DEFAULT_LEVELS, help="Pressure levels (hPa)")
    parser.add_argument("--mode", choices=["w", "a"], default="w", help="Write mode for output Zarr")
    return parser.parse_args()


def _slice_time(ds, start_date, end_date):
    if end_date is None:
        return ds.sel(time=slice(start_date, None))
    return ds.sel(time=slice(start_date, end_date))


def _downsample_time(ds, stride):
    if stride <= 1:
        return ds
    return ds.isel(time=slice(0, None, stride))


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    ds = xr.open_dataset(args.source, engine="zarr", chunks={"time": "auto"})
    ds = _slice_time(ds, args.start_date, args.end_date)

    if "level" in ds.coords:
        ds = ds.sel(level=args.levels)

    ds = ds[args.variables]
    ds = _downsample_time(ds, args.time_stride)

    # Consolidated metadata improves open speed for xarray+zarr readers.
    ds.to_zarr(args.output, mode=args.mode, consolidated=True)
    print(f"Saved subset to: {args.output}")
    print(f"Variables: {args.variables}")
    print(f"Levels: {args.levels}")
    print(f"Time points: {len(ds['time'])}")


if __name__ == "__main__":
    main()