import argparse
import os
from pathlib import Path

import xarray as xr


SURFACE_RENAME = {
    "msl": "MSL",
    "u10": "U10M",
    "v10": "V10M",
    "t2m": "T2M",
    "valid_time": "time",
    "latitude": "lat",
    "longitude": "lon",
}

PRESSURE_RENAME = {
    "z": "Z",
    "q": "Q",
    "t": "T",
    "u": "U",
    "v": "V",
    "valid_time": "time",
    "pressure_level": "level",
    "latitude": "lat",
    "longitude": "lon",
}

TARGET_LEVELS = [1000.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0, 50.0]


def parse_args():
    parser = argparse.ArgumentParser(description="Finalize raw CDS netcdf downloads into paired *_sfc.nc/*_pl.nc files.")
    parser.add_argument("--data-dir", required=True, help="Directory containing surface_raw.nc and upper_raw.nc.part*.nc")
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw files after final chunk files are written")
    return parser.parse_args()


def rename_present(ds, mapping):
    present = {source: target for source, target in mapping.items() if source in ds.variables or source in ds.coords}
    return ds.rename(present)


def format_stamp(value):
    text = str(value)
    return text[:13].replace("-", "").replace("T", "")


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    surface_path = data_dir / "surface_raw.nc"
    pressure_parts = sorted(data_dir.glob("upper_raw.nc.part*.nc"))

    if not surface_path.exists():
        raise FileNotFoundError(f"Missing {surface_path}")
    if not pressure_parts:
        raise FileNotFoundError(f"No upper_raw.nc.part*.nc files found in {data_dir}")

    for pressure_part in pressure_parts:
        print(f"Processing {pressure_part.name}")
        with xr.open_dataset(pressure_part) as ds_pressure_raw:
            pressure_time_name = "valid_time" if "valid_time" in ds_pressure_raw.coords else "time"
            pressure_times = ds_pressure_raw[pressure_time_name].values
            start_stamp = format_stamp(pressure_times[0])
            end_stamp = format_stamp(pressure_times[-1])
            prefix = f"{start_stamp}_{end_stamp}"

            pressure_out = data_dir / f"{prefix}_pl.nc"
            surface_out = data_dir / f"{prefix}_sfc.nc"

        with xr.open_dataset(surface_path) as ds_surface_raw:
            surface_time_name = "valid_time" if "valid_time" in ds_surface_raw.coords else "time"
            ds_surface = ds_surface_raw.sel({surface_time_name: pressure_times})
            ds_surface = rename_present(ds_surface, SURFACE_RENAME)[["MSL", "U10M", "V10M", "T2M"]]
            ds_surface.to_netcdf(surface_out)

        if pressure_out.exists():
            os.remove(pressure_out)

        if args.keep_raw:
            raise RuntimeError("--keep-raw is not supported for pressure chunks because it would require duplicating multi-GB files")

        os.replace(pressure_part, pressure_out)

        print(f"Wrote {pressure_out.name}")
        print(f"Wrote {surface_out.name}")

    if not args.keep_raw:
        os.remove(surface_path)
        print("Removed raw download files")


if __name__ == "__main__":
    main()