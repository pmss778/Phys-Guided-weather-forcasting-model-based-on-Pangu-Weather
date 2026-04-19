import argparse
import os
from typing import Dict, Tuple

import numpy as np
import torch
import xarray as xr

from networks.PanguLite2DAttention import PanguModel as PanguLite2D


def normalize_pressure(ds: xr.Dataset) -> xr.Dataset:
    rename_map = {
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
    present = {k: v for k, v in rename_map.items() if k in ds.variables or k in ds.coords}
    ds = ds.rename(present)
    if "level" in ds.coords:
        ds = ds.sel(
            level=[
                1000.0,
                925.0,
                850.0,
                700.0,
                600.0,
                500.0,
                400.0,
                300.0,
                250.0,
                200.0,
                150.0,
                100.0,
                50.0,
            ]
        )
    return ds


def normalize_surface(ds: xr.Dataset) -> xr.Dataset:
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
    return ds.rename(present)


def calc_pad(size: int, patch: int) -> Tuple[int, int]:
    total = (patch - (size % patch)) % patch
    left = total // 2
    right = total - left
    return left, right


def load_checkpoint(model: torch.nn.Module, ckpt_path: str) -> None:
    state = torch.load(ckpt_path, map_location="cpu")
    model_state = state.get("model_state", state)
    fixed = {}
    for k, v in model_state.items():
        fixed[k.replace("module.", "")] = v
    model.load_state_dict(fixed, strict=True)


def build_initial_state(
    data_dir: str,
    spatial_stride: int,
    p_mean: np.ndarray,
    p_std: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    std_floor: float,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, np.ndarray], Dict[str, int]]:
    pl_files = sorted([os.path.join(data_dir, x) for x in os.listdir(data_dir) if x.endswith("_pl.nc")])
    if not pl_files:
        raise FileNotFoundError("No *_pl.nc files found")
    pl_path = pl_files[-1]
    sfc_path = pl_path.replace("_pl.nc", "_sfc.nc")

    ds_pl = normalize_pressure(xr.open_dataset(pl_path, cache=False))
    ds_sf = normalize_surface(xr.open_dataset(sfc_path, cache=False))

    try:
        p = np.stack(
            [
                ds_pl["Z"].isel(time=-1).values,
                ds_pl["Q"].isel(time=-1).values,
                ds_pl["T"].isel(time=-1).values,
                ds_pl["U"].isel(time=-1).values,
                ds_pl["V"].isel(time=-1).values,
            ],
            axis=0,
        )
        s = np.stack(
            [
                ds_sf["MSL"].isel(time=-1).values,
                ds_sf["U10M"].isel(time=-1).values,
                ds_sf["V10M"].isel(time=-1).values,
                ds_sf["T2M"].isel(time=-1).values,
            ],
            axis=0,
        )

        if spatial_stride > 1:
            p = p[:, :, ::spatial_stride, ::spatial_stride]
            s = s[:, ::spatial_stride, ::spatial_stride]

        lat = ds_pl["lat"].values[::spatial_stride]
        lon = ds_pl["lon"].values[::spatial_stride]

    finally:
        ds_pl.close()
        ds_sf.close()

    p_std = np.maximum(p_std, std_floor)
    s_std = np.maximum(s_std, std_floor)

    p_norm = (p - p_mean) / p_std
    s_norm = (s - s_mean) / s_std

    h, w = p_norm.shape[-2], p_norm.shape[-1]
    ph, pw = 8, 8
    y1, y2 = calc_pad(h, ph)
    x1, x2 = calc_pad(w, pw)

    p_pad = np.pad(p_norm, ((0, 0), (0, 0), (y1, y2), (x1, x2)), mode="constant")
    s_pad = np.pad(s_norm, ((0, 0), (y1, y2), (x1, x2)), mode="constant")

    p_in = torch.as_tensor(p_pad.reshape(5 * 13, p_pad.shape[-2], p_pad.shape[-1]), dtype=torch.float32).unsqueeze(0)
    s_in = torch.as_tensor(s_pad, dtype=torch.float32).unsqueeze(0)

    meta = {
        "lat": lat,
        "lon": lon,
        "levels": np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50], dtype=np.int32),
    }
    pads = {"y1": y1, "y2": y2, "x1": x1, "x2": x2}
    return p_in, s_in, meta, pads


def unpad(arr: np.ndarray, pads: Dict[str, int]) -> np.ndarray:
    y1, y2, x1, x2 = pads["y1"], pads["y2"], pads["x1"], pads["x2"]
    y_end = -y2 if y2 > 0 else None
    x_end = -x2 if x2 > 0 else None
    return arr[..., y1:y_end, x1:x_end]


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoregressive 7-day forecast from NetCDF with trained 2D model")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--data-dir", default="my_data/cds_netcdf", help="Directory containing *_pl.nc/*_sfc.nc")
    parser.add_argument("--pressure-static", default="constant_masks/pressure_zarr.npy")
    parser.add_argument("--surface-static", default="constant_masks/surface_zarr.npy")
    parser.add_argument("--output", default="predictions/next_week_forecast.npz")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--spatial-stride", type=int, default=8)
    parser.add_argument("--c", type=int, default=16)
    parser.add_argument("--std-floor", type=float, default=1e-4)
    args = parser.parse_args()

    os.environ["PANGU_SPATIAL_STRIDE"] = str(args.spatial_stride)
    os.environ.setdefault("PANGU_CONSTANT_MASK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "constant_masks"))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = PanguLite2D(device=device, dim=int(1.5 * args.c), patch_size=(8, 8)).to(torch.float32).to(device)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    p_static = np.load(args.pressure_static)
    s_static = np.load(args.surface_static)
    p_mean = p_static[0].reshape(5, 13, 1, 1)
    p_std = p_static[1].reshape(5, 13, 1, 1)
    s_mean = s_static[0].reshape(4, 1, 1)
    s_std = s_static[1].reshape(4, 1, 1)

    p_in, s_in, meta, pads = build_initial_state(
        args.data_dir,
        args.spatial_stride,
        p_mean,
        p_std,
        s_mean,
        s_std,
        args.std_floor,
    )

    p_preds = []
    s_preds = []

    with torch.no_grad():
        p_cur = p_in.to(device)
        s_cur = s_in.to(device)
        for _ in range(args.days):
            out_p, out_s = model(p_cur, s_cur)
            out_p = out_p.reshape(1, 5, 13, out_p.shape[-2], out_p.shape[-1])

            out_p_np = out_p[0].detach().cpu().numpy()
            out_s_np = out_s[0].detach().cpu().numpy()

            p_denorm = out_p_np * np.maximum(p_std, args.std_floor) + p_mean
            s_denorm = out_s_np * np.maximum(s_std, args.std_floor) + s_mean

            p_denorm = unpad(p_denorm, pads)
            s_denorm = unpad(s_denorm, pads)

            p_preds.append(p_denorm)
            s_preds.append(s_denorm)

            p_cur = out_p.reshape(1, 5 * 13, out_p.shape[-2], out_p.shape[-1])
            s_cur = out_s

    p_preds = np.stack(p_preds, axis=0)
    s_preds = np.stack(s_preds, axis=0)

    np.savez_compressed(
        args.output,
        pressure=p_preds,
        surface=s_preds,
        levels=meta["levels"],
        lat=meta["lat"],
        lon=meta["lon"],
    )

    print(f"Saved forecast to {args.output}")
    print(f"pressure shape: {p_preds.shape}")
    print(f"surface shape: {s_preds.shape}")


if __name__ == "__main__":
    main()
