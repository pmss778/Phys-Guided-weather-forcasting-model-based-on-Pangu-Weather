# Phys-Guided weather forcasting model based on Pangu-Weather

This repository is developed from the open-source [DeifiliaTo/PanguWeather](https://github.com/DeifiliaTo/PanguWeather) codebase and extends it with physics-guided training modules for weather forecasting experiments on ERA5 data.

The current project keeps the original Pangu-style backbone variants and adds optional physical constraints that can be switched on and off for ablation studies.

## What is added in this project

Compared with the upstream base project, this repository adds a physics-guided research layer around the training pipeline:

- Physics-aware attention bias (`PAA`)
- Physics residual loss (`PHYS`)
- Operator consistency loss (`OP`)
- Spectral consistency loss (`SPEC`)
- Spectral correction layer (`SCL`)
- ERA5 CDS NetCDF multi-file training pipeline
- Current training, ablation, plotting, and data-preparation scripts

These modules are designed to be optional so the baseline model and the enhanced model can share the same code path.

## Repository structure

- `networks/`: Pangu backbone variants
- `networks/Modules/`: attention, MLP, embedding, sampling, spectral correction
- `utils/`: dataloaders, evaluation, physics operators, plugin losses
- `data_download/`: ERA5 download, chunking, conversion, and static-statistics scripts
- `scripts/`: training, ablation, and data-preparation entry points
- `constant_masks/`: normalization statistics and static masks
- `predictions/`: saved forecast artifacts
- `logs/`: experiment summaries and generated figures

## Supported models

The training entrypoint is [`train.py`](train.py), which currently supports:

- `pangu`
- `panguLite`
- `relativeBias`
- `noBiasLite`
- `2D`
- `threeLayer`
- `positionEmbedding`
- `2DPosEmb`
- `2DPosEmbLite`
- `2Dim192`

The default training model is `2D`.

## Physics-guided modules

### 1. Physics-aware attention

The 2D attention path includes an optional locality-style physics bias term controlled by:

- `PANGU_PAA_ENABLE`
- `PANGU_PAA_ALPHA`
- `PANGU_PAA_SIGMA`
- `PANGU_PAA_LAT_WEIGHT`
- `PANGU_PAA_LON_WEIGHT`

Relevant implementation:

- [`networks/Modules/Attention.py`](networks/Modules/Attention.py)

### 2. Physics residual loss

This branch penalizes mismatch in derived physical fields such as divergence, vorticity, and temperature Laplacian.

Relevant implementation:

- [`utils/physics_loss.py`](utils/physics_loss.py)
- [`utils/physics_operators.py`](utils/physics_operators.py)

Main controls:

- `PANGU_PHYS_ENABLE`
- `PANGU_PHYS_LAMBDA`
- `PANGU_PHYS_SURFACE_WEIGHT`
- `PANGU_PHYS_TEMPERATURE_WEIGHT`
- `PANGU_PHYS_VORTICITY_WEIGHT`

### 3. Operator consistency loss

This branch compares differentiable operators applied to prediction and target fields, including spatial derivatives, divergence, vorticity, and optional advection.

Main controls:

- `PANGU_OP_ENABLE`
- `PANGU_OP_LAMBDA`
- `PANGU_OP_INCLUDE_ADVECTION`

### 4. Spectral consistency loss

This branch constrains radial power spectra in Fourier space to reduce unrealistic high-frequency behavior.

Main controls:

- `PANGU_SPEC_ENABLE`
- `PANGU_SPEC_LAMBDA`
- `PANGU_SPEC_BINS`

### 5. Spectral correction layer

The 2D model supports an optional spectral post-correction layer applied to pressure and surface outputs.

Relevant implementation:

- [`networks/PanguLite2DAttention.py`](networks/PanguLite2DAttention.py)
- [`networks/Modules/SpectralCorrection.py`](networks/Modules/SpectralCorrection.py)

Main controls:

- `PANGU_SCL_ENABLE`
- `PANGU_SCL_KEEP_RATIO`
- `PANGU_SCL_STRENGTH`
- `PANGU_SCL_TARGET_DECAY`
- `PANGU_SCL_SHARPNESS`
- `PANGU_SCL_DYNAMIC_GAIN`

## Environment setup

Install dependencies from [`requirements.txt`](requirements.txt).

Example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If `mpi4py` is not needed for your environment, install a trimmed dependency list for local single-process runs.

## Data preparation

This project supports `zarr`, `netcdf`, and `hdf5`, but the recommended workflow in this repository is CDS ERA5 weekly NetCDF pairs:

- `*_pl.nc` for pressure-level variables
- `*_sfc.nc` for surface variables

### Small local NetCDF workflow

```bash
mkdir -p my_data/cds_netcdf

python data_download/download_era5_cds_netcdf.py \
  --start 2017-01-01-00 \
  --end 2017-01-03-18 \
  --freq-hours 6 \
  --batch-mode all \
  --output-dir my_data/cds_netcdf

python data_download/calculate_static_netcdf.py \
  --data-dir my_data/cds_netcdf \
  --output-dir constant_masks \
  --samples 100 \
  --seed 42
```

### Recommended larger workflow

Use the provided preparation script:

```bash
bash scripts/prepare_one_year_cds_netcdf_fast.sh
```

## Training

The main training entrypoint is:

```bash
python train.py
```

The training script reads most settings from environment variables.

### Minimal local run

```bash
export PANGU_FILETYPE=netcdf
export PANGU_TRAIN_DATA_PATH=$PWD/my_data/cds_netcdf
export PANGU_VALID_DATA_PATH=$PWD/my_data/cds_netcdf
export PANGU_PRESSURE_STATIC_PATH=$PWD/constant_masks/pressure_zarr.npy
export PANGU_SURFACE_STATIC_PATH=$PWD/constant_masks/surface_zarr.npy

export PANGU_MODEL=2D
export PANGU_NUM_EPOCHS=1
export PANGU_SUBSET_SIZE=4
export PANGU_VALID_SUBSET_SIZE=2
export PANGU_C=64

python train.py
```

### Common training controls

- `PANGU_MODEL`
- `PANGU_FILETYPE`
- `PANGU_TRAIN_DATA_PATH`
- `PANGU_VALID_DATA_PATH`
- `PANGU_PRESSURE_STATIC_PATH`
- `PANGU_SURFACE_STATIC_PATH`
- `PANGU_NUM_EPOCHS`
- `PANGU_C`
- `PANGU_LR`
- `PANGU_OPTIMIZER`
- `PANGU_BATCH_SIZE`
- `PANGU_SUBSET_SIZE`
- `PANGU_VALID_SUBSET_SIZE`
- `PANGU_TRAIN_SPLIT`
- `PANGU_NUM_WORKERS`
- `PANGU_USE_AMP`
- `PANGU_GRAD_CLIP_NORM`
- `PANGU_SKIP_VALIDATION`

## Variant and ablation runs

To launch a single variant:

```bash
VARIANT=baseline bash scripts/run_variant.sh
VARIANT=paa_phys bash scripts/run_variant.sh
VARIANT=full bash scripts/run_variant.sh
```

Common supported variants in the current scripts include:

- `baseline`
- `paa`
- `phys`
- `op`
- `spec`
- `scl`
- `paa_phys`
- `paa_phys_op`
- `full`

Current retained scripts:

- `scripts/download_pressure_parallel_grib.sh`
- `scripts/download_pressure_pipeline_grib.py`
- `scripts/download_pressure_pipeline_grib.sh`
- `scripts/plot_best_acc_mse_by_variant.py`
- `scripts/prepare_one_year_cds_netcdf_fast.sh`
- `scripts/run_ablation_one_month_fast.sh`
- `scripts/run_ablation_one_year_fast.sh`
- `scripts/run_variant.sh`
- `scripts/summarize_ablation_logs.py`
- `scripts/visualize_small_ablation.py`

## Inference

Autoregressive NetCDF inference is available through:

```bash
python forecast_next_week_netcdf.py \
  --checkpoint path/to/checkpoint.pt \
  --data-dir my_data/cds_netcdf \
  --pressure-static constant_masks/pressure_zarr.npy \
  --surface-static constant_masks/surface_zarr.npy \
  --output predictions/next_week_forecast.npz
```

Relevant implementation:

- [`forecast_next_week_netcdf.py`](forecast_next_week_netcdf.py)

## Notes on logs and artifacts

The repository keeps only compact summary artifacts and selected figures. Large archived run logs, temporary test logs, and agent-generated context files are intentionally excluded from version control.

## Acknowledgement

This project is based on the public repository [DeifiliaTo/PanguWeather](https://github.com/DeifiliaTo/PanguWeather) and extends it for physics-guided weather forecasting research.
