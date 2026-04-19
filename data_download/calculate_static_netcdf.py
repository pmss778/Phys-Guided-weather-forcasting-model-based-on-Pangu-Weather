import argparse
import gc
import glob
import os
import random

import numpy as np
import xarray as xr


def normalize_pressure(ds):
    rename_map = {
        'z': 'Z',
        'q': 'Q',
        't': 'T',
        'u': 'U',
        'v': 'V',
        'valid_time': 'time',
        'pressure_level': 'level',
        'latitude': 'lat',
        'longitude': 'lon',
    }
    present = {k: v for k, v in rename_map.items() if k in ds.variables or k in ds.coords}
    ds = ds.rename(present)
    if 'level' in ds.coords:
        ds = ds.sel(level=[1000.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0, 50.0])
    return ds


def normalize_surface(ds):
    rename_map = {
        'msl': 'MSL',
        'u10': 'U10M',
        'v10': 'V10M',
        't2m': 'T2M',
        'valid_time': 'time',
        'latitude': 'lat',
        'longitude': 'lon',
    }
    present = {k: v for k, v in rename_map.items() if k in ds.variables or k in ds.coords}
    return ds.rename(present)


def parse_args():
    parser = argparse.ArgumentParser(description="Compute normalization statistics from *_pl.nc/*_sfc.nc files.")
    parser.add_argument("--data-dir", required=True, help="Directory containing netcdf pairs *_pl.nc and *_sfc.nc")
    parser.add_argument("--output-dir", default="constant_masks", help="Where to save pressure_zarr.npy/surface_zarr.npy")
    parser.add_argument("--samples", type=int, default=200, help="Number of random time samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def gather_time_index(pl_paths):
    offsets = []
    total = 0
    for idx, path in enumerate(pl_paths, start=1):
        print(f"Indexing pressure file {idx}/{len(pl_paths)}: {os.path.basename(path)}", flush=True)
        ds = normalize_pressure(xr.open_dataset(path, cache=False))
        n = int(len(ds.time))
        ds.close()
        offsets.append((path, total, total + n, n))
        total += n
    return offsets, total


def locate_index(offsets, idx):
    for path, begin, end, _ in offsets:
        if begin <= idx < end:
            return path, idx - begin
    raise IndexError(idx)


def main():
    args = parse_args()
    random.seed(args.seed)

    pl_paths = sorted(glob.glob(os.path.join(args.data_dir, "*_pl.nc")))
    sfc_paths = sorted(glob.glob(os.path.join(args.data_dir, "*_sfc.nc")))

    if not pl_paths or not sfc_paths:
        raise FileNotFoundError("No *_pl.nc or *_sfc.nc files found in --data-dir")
    if len(pl_paths) != len(sfc_paths):
        raise ValueError("Mismatched number of *_pl.nc and *_sfc.nc files")

    print(f"Found {len(pl_paths)} pressure files and {len(sfc_paths)} surface files", flush=True)
    offsets, total_steps = gather_time_index(pl_paths)
    print(f"Indexed {total_steps} total time steps", flush=True)
    if args.samples > total_steps:
        raise ValueError(f"Requested {args.samples} samples but only {total_steps} time steps available")

    indices = random.sample(range(total_steps), args.samples)
    print(f"Sampling {args.samples} time steps for statistics", flush=True)

    pressure_sum = None
    pressure_sumsq = None
    pressure_count = 0
    surface_sum = None
    surface_sumsq = None
    surface_count = 0

    for sample_idx, global_idx in enumerate(indices, start=1):
        pl_path, local_idx = locate_index(offsets, global_idx)
        sfc_path = pl_path.replace("_pl.nc", "_sfc.nc")

        print(
            f"Processing sample {sample_idx}/{args.samples}: "
            f"{os.path.basename(pl_path)} @ local index {local_idx}",
            flush=True,
        )

        ds_pl = normalize_pressure(xr.open_dataset(pl_path, cache=False)).isel(time=local_idx)
        ds_sfc = normalize_surface(xr.open_dataset(sfc_path, cache=False)).isel(time=local_idx)

        try:
            p_vars = ["Z", "Q", "T", "U", "V"]
            for var_idx, var_name in enumerate(p_vars):
                arr = ds_pl[var_name].values.astype(np.float64, copy=False)
                if arr.shape[0] == 13:
                    arr = arr[::-1, :, :]

                arr_sum = arr.sum(axis=(1, 2))
                arr_sumsq = np.square(arr).sum(axis=(1, 2))

                if pressure_sum is None:
                    pressure_sum = np.zeros((5, 13), dtype=np.float64)
                    pressure_sumsq = np.zeros((5, 13), dtype=np.float64)

                pressure_sum[var_idx] += arr_sum
                pressure_sumsq[var_idx] += arr_sumsq

                if pressure_count == 0 and var_idx == 0:
                    pressure_count = int(arr.shape[1] * arr.shape[2])

                del arr

            s_vars = ["MSL", "U10M", "V10M", "T2M"]
            for var_idx, var_name in enumerate(s_vars):
                arr = ds_sfc[var_name].values.astype(np.float64, copy=False)
                arr_sum = arr.sum()
                arr_sumsq = np.square(arr).sum()

                if surface_sum is None:
                    surface_sum = np.zeros((4,), dtype=np.float64)
                    surface_sumsq = np.zeros((4,), dtype=np.float64)

                surface_sum[var_idx] += arr_sum
                surface_sumsq[var_idx] += arr_sumsq

                if surface_count == 0 and var_idx == 0:
                    surface_count = int(arr.shape[0] * arr.shape[1])

                del arr

            if sample_idx > 1:
                pressure_count += int(ds_pl["Z"].shape[1] * ds_pl["Z"].shape[2])
                surface_count += int(ds_sfc["MSL"].shape[0] * ds_sfc["MSL"].shape[1])
        finally:
            ds_pl.close()
            ds_sfc.close()
            gc.collect()

    pressure_mean = (pressure_sum / pressure_count).reshape(5, 13, 1, 1)
    pressure_var = pressure_sumsq / pressure_count - np.square(pressure_mean.reshape(5, 13))
    pressure_std = np.sqrt(np.maximum(pressure_var, 0.0)).reshape(5, 13, 1, 1)

    surface_mean = (surface_sum / surface_count).reshape(4, 1, 1)
    surface_var = surface_sumsq / surface_count - np.square(surface_mean.reshape(4))
    surface_std = np.sqrt(np.maximum(surface_var, 0.0)).reshape(4, 1, 1)

    os.makedirs(args.output_dir, exist_ok=True)
    pressure_out = os.path.join(args.output_dir, "pressure_zarr.npy")
    surface_out = os.path.join(args.output_dir, "surface_zarr.npy")

    print("Writing normalization files...", flush=True)
    np.save(pressure_out, np.stack([pressure_mean, pressure_std]))
    np.save(surface_out, np.stack([surface_mean, surface_std]))

    print(f"Saved pressure statistics to {pressure_out}")
    print(f"Saved surface statistics to {surface_out}")


if __name__ == "__main__":
    main()
