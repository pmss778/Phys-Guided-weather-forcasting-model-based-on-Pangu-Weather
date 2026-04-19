import argparse
import os
import random

import numpy as np
import xarray as xr


def parse_args():
	parser = argparse.ArgumentParser(description="Compute pressure/surface normalization statistics from a Zarr ERA5 dataset.")
	parser.add_argument("--data-path", required=True, help="Input Zarr dataset path")
	parser.add_argument("--output-dir", default="constant_masks", help="Directory to save pressure_zarr.npy and surface_zarr.npy")
	parser.add_argument("--samples", type=int, default=200, help="Random number of time samples used for estimating mean/std")
	parser.add_argument("--seed", type=int, default=42, help="Random seed")
	return parser.parse_args()


def main():
	args = parse_args()
	random.seed(args.seed)

	zarr_data = xr.open_dataset(args.data_path, engine="zarr")
	total_times = len(zarr_data["time"])
	if args.samples > total_times:
		raise ValueError(f"Requested {args.samples} samples but dataset has only {total_times} time steps")

	random_index = random.sample(range(total_times), args.samples)
	data_sample = zarr_data.isel(time=random_index, level=slice(None, None, -1))

	sample_pressure = data_sample[["geopotential", "specific_humidity", "temperature", "u_component_of_wind", "v_component_of_wind"]]
	sample_pressure = np.stack(
		[
			sample_pressure["geopotential"].values,
			sample_pressure["specific_humidity"].values,
			sample_pressure["temperature"].values,
			sample_pressure["u_component_of_wind"].values,
			sample_pressure["v_component_of_wind"].values,
		],
		axis=0,
	)
	sample_pressure = np.transpose(sample_pressure, (1, 0, 2, 3, 4))
	sample_pressure_mean = np.mean(sample_pressure, axis=(0, 3, 4)).reshape(5, 13, 1, 1)
	sample_pressure_std = np.std(sample_pressure, axis=(0, 3, 4)).reshape(5, 13, 1, 1)

	sample_surface = data_sample[["mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature"]]
	sample_surface = np.stack(
		[
			sample_surface["mean_sea_level_pressure"].values,
			sample_surface["10m_u_component_of_wind"].values,
			sample_surface["10m_v_component_of_wind"].values,
			sample_surface["2m_temperature"].values,
		],
		axis=0,
	)
	sample_surface = np.transpose(sample_surface, (1, 0, 2, 3))
	sample_surface_mean = np.mean(sample_surface, axis=(0, 2, 3)).reshape(4, 1, 1)
	sample_surface_std = np.std(sample_surface, axis=(0, 2, 3)).reshape(4, 1, 1)

	os.makedirs(args.output_dir, exist_ok=True)

	pressure_out = os.path.join(args.output_dir, "pressure_zarr.npy")
	surface_out = os.path.join(args.output_dir, "surface_zarr.npy")

	np.save(pressure_out, np.stack([sample_pressure_mean, sample_pressure_std]))
	np.save(surface_out, np.stack([sample_surface_mean, sample_surface_std]))

	print(f"Saved pressure statistics to {pressure_out}")
	print(f"Saved surface statistics to {surface_out}")


if __name__ == "__main__":
	main()
