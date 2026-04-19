#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import xarray as xr


PRESSURE_VAR_CANDIDATES = [["Z", "z"], ["Q", "q"], ["T", "t"], ["U", "u"], ["V", "v"]]
SURFACE_VAR_CANDIDATES = [["MSL", "msl"], ["U10M", "u10"], ["V10M", "v10"], ["T2M", "t2m"]]
LEVELS = [1000.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0, 50.0]


def open_pressure(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path, cache=False)
    rename = {"pressure_level": "level", "latitude": "lat", "longitude": "lon", "valid_time": "time"}
    present = {k: v for k, v in rename.items() if k in ds.coords or k in ds.variables}
    ds = ds.rename(present)
    if "level" in ds.coords:
        ds = ds.sel(level=LEVELS)
    return ds


def open_surface(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path, cache=False)
    rename = {"latitude": "lat", "longitude": "lon", "valid_time": "time"}
    present = {k: v for k, v in rename.items() if k in ds.coords or k in ds.variables}
    return ds.rename(present)


def pick_var(ds: xr.Dataset, candidates: list[str]) -> str:
    for name in candidates:
        if name in ds.variables:
            return name
    raise KeyError(f"None of variable candidates found: {candidates}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate climatology .npy files from ERA5 NetCDF files.")
    parser.add_argument("--data-dir", default="my_data/cds_netcdf", help="Directory containing *_pl.nc and *_sfc.nc")
    parser.add_argument("--pressure-out", default="constant_masks/pressure_climatology.npy")
    parser.add_argument("--surface-out", default="constant_masks/surface_climatology.npy")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    pressure_files = sorted(data_dir.glob("*_pl.nc"))
    surface_files = sorted(data_dir.glob("*_sfc.nc"))

    if not pressure_files or not surface_files:
        raise FileNotFoundError(f"No NetCDF files found in {data_dir}")
    if len(pressure_files) != len(surface_files):
        raise RuntimeError("Mismatched pressure/surface file counts")

    pressure_sum = None
    surface_sum = None
    total_steps = 0

    for p_path, s_path in zip(pressure_files, surface_files):
        p_ds = open_pressure(p_path)
        s_ds = open_surface(s_path)

        n_steps = int(p_ds.sizes["time"])
        if int(s_ds.sizes["time"]) != n_steps:
            raise RuntimeError(f"Time mismatch between {p_path.name} and {s_path.name}")

        p_partial = []
        for candidates in PRESSURE_VAR_CANDIDATES:
            v = pick_var(p_ds, candidates)
            p_partial.append(p_ds[v].sum(dim="time").values.astype(np.float64))
        p_partial = np.stack(p_partial, axis=0)  # [5, level, lat, lon]

        s_partial = []
        for candidates in SURFACE_VAR_CANDIDATES:
            v = pick_var(s_ds, candidates)
            s_partial.append(s_ds[v].sum(dim="time").values.astype(np.float64))
        s_partial = np.stack(s_partial, axis=0)  # [4, lat, lon]

        pressure_sum = p_partial if pressure_sum is None else (pressure_sum + p_partial)
        surface_sum = s_partial if surface_sum is None else (surface_sum + s_partial)
        total_steps += n_steps

        p_ds.close()
        s_ds.close()

    pressure_climatology = (pressure_sum / total_steps).astype(np.float32)
    surface_climatology = (surface_sum / total_steps).astype(np.float32)

    pressure_out = Path(args.pressure_out)
    surface_out = Path(args.surface_out)
    pressure_out.parent.mkdir(parents=True, exist_ok=True)
    surface_out.parent.mkdir(parents=True, exist_ok=True)

    np.save(pressure_out, pressure_climatology)
    np.save(surface_out, surface_climatology)

    print(f"Saved pressure climatology: {pressure_out} shape={pressure_climatology.shape}")
    print(f"Saved surface climatology:  {surface_out} shape={surface_climatology.shape}")
    print(f"Total timesteps aggregated: {total_steps}")


if __name__ == "__main__":
    main()
