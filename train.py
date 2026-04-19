import datetime
import json
import os
import time
import logging

import torch
import torch.distributed as dist
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel

import utils.eval as eval
from networks.noBias import PanguModel as NoBiasModel
from networks.pangu import PanguModel as PanguModel
from networks.PanguLite import PanguModel as PanguModelLite
from networks.PanguLite2DAttention import PanguModel as PanguLite2D
from networks.PanguLite2DAttentionPosEmbed import PanguModel as TwoDimPosEmbLite
from networks.PositionalEmbedding import PanguModel as PositionalEmbedding
from networks.relativeBias import PanguModel as RelativeBiasModel
from networks.Three_layers import PanguModel as ThreeLayerModel
from networks.TwoDimensional import PanguModel as TwoDimPosEmb
from utils.data_loader_multifiles import get_data_loader
from utils.plugin_losses import PluginLossConfig, PluginLossManager


def ensure_required_files(params):
    required_paths = [
        params['train_data_path'],
        params['valid_data_path'],
        params['pressure_static_data_path'],
        params['surface_static_data_path'],
    ]
    missing = [path for path in required_paths if not os.path.exists(path)]
    if missing:
        missing_str = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required data files/directories:\n"
            f"{missing_str}\n"
            "Please prepare data first (zarr: download_era5.py + calculate_static_zarr_all.py; netcdf: download_era5_cds_netcdf.py + calculate_static_netcdf.py)."
        )


def env_or_default(name, default):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value

def set_all_seeds(seed):
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed():
    """
    Initialize DistributedDataParallel 
    
    Returns
    -------
    device: String
    slurm_localid: int
    rank: int
    world_size: int
    """
    # Distributed run under SLURM.
    if os.getenv("SLURM_PROCID") is not None and os.getenv("SLURM_NTASKS") is not None and os.getenv("SLURM_LOCALID") is not None:
        rank = int(os.getenv("SLURM_PROCID"))       # Get individual process ID.
        world_size = int(os.getenv("SLURM_NTASKS")) # Get overall number of processes.
        slurm_localid = int(os.getenv("SLURM_LOCALID"))

        # Initialize GPUs and dataloaders
        device = f"cuda:{slurm_localid}"
        torch.cuda.set_device(slurm_localid)

        # Initialize DistributedDataParallel.
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, init_method="env://")

        if dist.is_initialized():
            print(f"Rank {rank}/{world_size}: Process group initialized with torch rank {torch.distributed.get_rank()} and torch world size {torch.distributed.get_world_size()}.")

        return device, slurm_localid, rank, world_size

    # Single-process fallback (no SLURM).
    rank = 0
    world_size = 1
    slurm_localid = 0
    if torch.cuda.is_available():
        device = "cuda:0"
        torch.cuda.set_device(0)
    else:
        device = "cpu"
    print(f"Single-process fallback mode. Device: {device}")
    return device, slurm_localid, rank, world_size

def training_loop(params, device, slurm_localid, rank, world_size):
    """
    train the model.

    params: Dict
    device: String
    slurm_localid: int
    """
    # Define patch size, data loader, model
    dim          = params['C']
    two_dimensional = False
    if params['model'] == '2D' or params['model'] == '2Dim192' or params['model'] == '2DPosEmb' or params['model'] == '2DPosEmbLite':
        two_dimensional = True
        params['patch_size'] = params['patch_size'][-2:] # Patch size should 2 values
    is_distributed = dist.is_available() and dist.is_initialized() and world_size > 1
    train_data_loader = get_data_loader(params, params['train_data_path'], is_distributed, mode='train', patch_size=params['patch_size'], subset_size=params['subset_size'], two_dimensional=two_dimensional)
    valid_data_loader = get_data_loader(params, params['valid_data_path'], is_distributed, mode='validation', patch_size=params['patch_size'], subset_size=params['validation_subset_size'], two_dimensional=two_dimensional)

    # Initialize model based on key
    if params['model'] == 'pangu':
        model = PanguModel(device=device, dim=dim, patch_size=params['patch_size'])
    elif params['model'] == 'panguLite':
        model = PanguModelLite(device=device, dim=dim, patch_size=params['patch_size'])
    elif params['model'] == 'relativeBias':
        model = RelativeBiasModel(device=device, dim=dim, patch_size=params['patch_size'])
    elif params['model'] == 'noBiasLite':
        model = NoBiasModel(device=device, dim=dim, patch_size=params['patch_size'])
    elif params['model'] == '2D':
        model = PanguLite2D(device=device, dim=int(1.5*dim), patch_size=params['patch_size'])
    elif params['model'] == 'threeLayer':
        model = ThreeLayerModel(device=device, dim=dim, patch_size=params['patch_size'])
    elif params['model'] == 'positionEmbedding':
        model = PositionalEmbedding(device=device, dim=dim, patch_size=params['patch_size'])
    elif params['model'] == '2DPosEmb':
        model = TwoDimPosEmb(device=device, dim=int(1.5*dim), patch_size=params['patch_size'])
    elif params['model'] == '2DPosEmbLite':
        model = TwoDimPosEmbLite(device=device, dim=int(1.5*dim), patch_size=params['patch_size'])
    elif params['model'] == '2Dim192':
        model = PanguLite2D(device=device, dim=int(dim), patch_size=params['patch_size'])
    else: 
        raise NotImplementedError(params['model'] + ' model does not exist.')

    model = model.to(torch.float32).to(device)

    # DistributedDataParallel wrapper for multi-rank runs only.
    if is_distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[slurm_localid],
            output_device=slurm_localid
        )
    
    optimizer_name = str(params.get('optimizer', 'adam')).strip().lower()
    weight_decay = float(params.get('weight_decay', 3e-6))
    if optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(params.get('lr', 5e-4)),
            momentum=float(params.get('sgd_momentum', 0.0)),
            weight_decay=weight_decay,
        )
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(params.get('lr', 5e-4)),
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(params.get('lr', 5e-4)),
            weight_decay=weight_decay,
        )
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=params['num_epochs'],
        warmup_t=int(params.get('warmup_t', 5)),
        warmup_lr_init=float(params.get('warmup_lr_init', params.get('lr', 5e-4))),
    )
        
    if params['restart']:
        if rank == 0:
            print("params['save_dir'][params['model']]", params['save_dir'][params['model']] + str(params['save_counter']))
        state = torch.load(params['save_dir'][params['model']] + str(params['save_counter']) + '_' + params['model'] + params['hash'] + '.pt', map_location='cpu') #, map_location=f'cuda:{rank}')
        model.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer_state'])
        scheduler.load_state_dict(state['scheduler_state'])
        start_epoch = state['epoch'] + 1
        model = model.to(device)
    else:
        start_epoch = 0

    # Training loop
    train_loss_history = []
    valid_loss_history = []
    best_val_loss = 100000           # Arbitrary large number

    loss1 = torch.nn.L1Loss()
    loss2 = torch.nn.L1Loss()

    plugin_cfg = PluginLossConfig(
        phys_enable=bool(params.get('phys_enable', False)),
        phys_lambda=float(params.get('phys_lambda', 0.1)),
        phys_surface_weight=float(params.get('phys_surface_weight', 0.5)),
        phys_temperature_weight=float(params.get('phys_temperature_weight', 0.1)),
        phys_vorticity_weight=float(params.get('phys_vorticity_weight', 0.1)),
        op_enable=bool(params.get('op_enable', False)),
        op_lambda=float(params.get('op_lambda', 0.05)),
        op_include_advection=bool(params.get('op_include_advection', True)),
        spec_enable=bool(params.get('spec_enable', False)),
        spec_lambda=float(params.get('spec_lambda', 0.05)),
        spec_bins=int(params.get('spec_bins', 32)),
    )
    plugin_manager = PluginLossManager(plugin_cfg, device=device)

    if rank == 0:
        print(
            "Plugin switches: "
            f"PAA={os.getenv('PANGU_PAA_ENABLE', '0')} | "
            f"PHYS={int(plugin_cfg.phys_enable)}(lambda={plugin_cfg.phys_lambda:.3f}) | "
            f"OP={int(plugin_cfg.op_enable)}(lambda={plugin_cfg.op_lambda:.3f}) | "
            f"SPEC={int(plugin_cfg.spec_enable)}(lambda={plugin_cfg.spec_lambda:.3f}) | "
            f"SCL={os.getenv('PANGU_SCL_ENABLE', '0')}"
        )

    if params['save_counter'] is not None and params['restart'] is True:
        save_counter = params['save_counter'] 
    else:
        save_counter = 0

    # Z, Q, T, U, V
    pressure_weights = torch.tensor([3.00, 0.6, 1.5, 0.77, 0.54]).view(1, 5, 1, 1, 1).to(device)
    surface_weights  = torch.tensor([1.5, 0.77, 0.66, 3.0]).view(1, 4, 1, 1).to(device)

    use_amp = bool(params.get('use_amp', True))
    scaler = GradScaler(enabled=device.startswith("cuda") and use_amp)

    early_stopping = 0 # tracks how many epochs have passed since the validation loss has improved
    num_epochs = params['num_epochs']

    for epoch in range(start_epoch, start_epoch + num_epochs):
        if rank == 0 and epoch == start_epoch:
            lr = optimizer.param_groups[0]['lr'] # write to variable so that we can print...
            print("learning rate:", lr)
            print(
                f"data split: train={len(train_data_loader.dataset)} "
                f"validation={len(valid_data_loader.dataset)} "
                f"train_ratio={params['train_split_ratio']:.2f}"
            )
            print(f"seed: train={params['seed']} shuffle={params['shuffle_seed']}")
            print(f"gradient clipping max_norm: {params['grad_clip_norm']:.2f}")
        start_epoch_time = time.perf_counter()
        model.train()
        
        if is_distributed and hasattr(train_data_loader, "sampler") and hasattr(train_data_loader.sampler, "set_epoch"):
            train_data_loader.sampler.set_epoch(epoch)
        epoch_average_loss = 0
        epoch_average_data_loss = 0
        epoch_average_phys_loss = 0
        epoch_average_op_loss = 0
        epoch_average_spec_loss = 0
        total_loss = 0
        for i, data in enumerate(train_data_loader):        # Load weather data at time t as the input; load weather data at time t+1/3/6/24 as the output
            input, input_surface, target, target_surface = data[0], data[1], data[2][0], data[3][0]
            input = input.to(torch.float32).to(device)
            input_surface = input_surface.to(torch.float32).to(device)
            target = target.to(torch.float32).to(device)
            target_surface = target_surface.to(torch.float32).to(device)

            autocast_device = "cuda" if device.startswith("cuda") else "cpu"
            with torch.autocast(device_type=autocast_device, enabled=device.startswith("cuda") and use_amp):
                optimizer.zero_grad()
                # Call the model and get the output
                output, output_surface = model(input, input_surface)
                if params['model'] == '2D' or params['model'] == '2Dim192' or params['model'] == '2DPosEmb' or params['model'] == '2DPosEmbLite':
                    output = output.reshape(-1, 5, 13, output.shape[-2], output.shape[-1])
                    target = target.reshape(-1, 5, 13, target.shape[-2], target.shape[-1])

                branch_losses = plugin_manager.compute_unweighted(output, output_surface, target, target_surface)

                # We use the MAE loss to train the model
                # The weight of surface loss is 0.25
                # Different weights can be applied for different fields if needed
                output, output_surface = output * pressure_weights, output_surface * surface_weights
                target, target_surface = target * pressure_weights, target_surface * surface_weights
                data_loss = 1 * loss1(output, target) + 0.25 * loss2(output_surface, target_surface)
                total_loss, weighted_branch_losses = plugin_manager.compose_total(data_loss, branch_losses)
            if not torch.isfinite(total_loss):
                if rank == 0:
                    print(f"Skipping non-finite loss at epoch {epoch+1}, batch {i}: {total_loss}")
                optimizer.zero_grad(set_to_none=True)
                continue
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            if params['grad_clip_norm'] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=params['grad_clip_norm'])
            # Call the backward algorithm and calculate the gradient of parameters
            scaler.step(optimizer)
            scaler.update()

            total_loss_to_log = total_loss.detach()
            data_loss_to_log = data_loss.detach()
            phys_loss_to_log = branch_losses["phys"].detach()
            op_loss_to_log = branch_losses["op"].detach()
            spec_loss_to_log = branch_losses["spec"].detach()

            if is_distributed:
                dist.all_reduce(total_loss_to_log) # Allreduce rank-local mini-batch losses.
                dist.all_reduce(data_loss_to_log)
                dist.all_reduce(phys_loss_to_log)
                dist.all_reduce(op_loss_to_log)
                dist.all_reduce(spec_loss_to_log)
            
            if rank == 0:
                if is_distributed:
                    total_loss_to_log /= world_size    # Average allreduced rank-local mini-batch losses over all ranks.
                    data_loss_to_log /= world_size
                    phys_loss_to_log /= world_size
                    op_loss_to_log /= world_size
                    spec_loss_to_log /= world_size
                train_loss_history.append(total_loss_to_log.item()) # Append globally averaged loss of this epoch to history list.
                epoch_average_loss += total_loss_to_log.item()
                epoch_average_data_loss += data_loss_to_log.item()
                epoch_average_phys_loss += phys_loss_to_log.item()
                epoch_average_op_loss += op_loss_to_log.item()
                epoch_average_spec_loss += spec_loss_to_log.item()
            
                print(f'Epoch: {epoch+1:03d}/{int(start_epoch+num_epochs):03d} '
                    f'| Batch {i:04d}/{len(train_data_loader):04d} '
                    f'| Total Loss: {total_loss_to_log:.4f} '
                    f'| Data: {data_loss_to_log:.4f} '
                    f'| Phys: {phys_loss_to_log:.4f} '
                    f'| Op: {op_loss_to_log:.4f} '
                    f'| Spec: {spec_loss_to_log:.4f}')
        
        epoch_average_loss /= len(train_data_loader)
        epoch_average_data_loss /= len(train_data_loader)
        epoch_average_phys_loss /= len(train_data_loader)
        epoch_average_op_loss /= len(train_data_loader)
        epoch_average_spec_loss /= len(train_data_loader)
        
        end_epoch_time = time.perf_counter()

        if rank == 0:
            print(f'Epoch: {int(epoch+1):03d}/{int(start_epoch+num_epochs):03d} '
                f'Elapsed training time: {end_epoch_time - start_epoch_time:04f}')
        
        if params.get('skip_validation', False):
            if rank == 0:
                save_path = params['save_dir'][params['model']] + str(save_counter) + "_" + params['model'] + params['hash'] + '.pt'
                state = {
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'epoch': epoch,
                }
                torch.save(state, save_path)
                save_counter += 1
                lr = optimizer.param_groups[0]['lr']
                print(f'Epoch Average: {int(epoch)+1:03d}/{int(num_epochs):03d} ')
                print(f'| Mean L1 Training Loss: {epoch_average_loss :.5f} ')
                print(f'| Mean Data Loss: {epoch_average_data_loss :.5f} ')
                if plugin_manager.enabled["phys"]:
                    print(f'| Mean Physics Loss: {epoch_average_phys_loss :.5f} ')
                if plugin_manager.enabled["op"]:
                    print(f'| Mean Operator Loss: {epoch_average_op_loss :.5f} ')
                    # Thesis metric: momentum consistency proxy (sample mean of momentum-related residual terms).
                    print(f'| R_m: {epoch_average_op_loss :.5f} ')
                if plugin_manager.enabled["spec"]:
                    print(f'| Mean Spectral Loss: {epoch_average_spec_loss :.5f} ')
                    # Thesis metric: energy consistency proxy (sample mean of spectral consistency residual).
                    print(f'| R_e: {epoch_average_spec_loss :.5f} ')
                print('| Validation skipped by PANGU_SKIP_VALIDATION=1')
                print(f'| Saved checkpoint: {save_path}')
                print(f'| Learning Rate: {lr :.7f}')
        else:
            model.eval()
            with torch.no_grad():
                # Get rank-local numbers of correctly classified and overall samples in training and validation set.
                val_loss, mse, acc, total_samples, dt_validation = eval.get_loss(model, valid_data_loader, device, loss1, loss2, lat_crop=params['lat_crop'], lon_crop=params['lon_crop'], world_size=world_size)

                if rank == 0:
                    valid_loss_history.append(val_loss[0])
                    if (val_loss[0] < best_val_loss):
                        early_stopping = 0
                        best_val_loss = val_loss[0]
                        # save model to path
                        save_path = params['save_dir'][params['model']] + str(save_counter) + "_" + params['model'] + params['hash'] + '.pt'
                        state = {
                            'model_state': model.state_dict(),
                            'optimizer_state': optimizer.state_dict(),
                            'scheduler_state': scheduler.state_dict(),
                            'epoch': epoch
                        }
                        torch.save(state, save_path)
                        save_counter += 1
                    else:
                        early_stopping += 1
                    
                    lr = optimizer.param_groups[0]['lr'] # write to variable so that we can print

                    print(f'Epoch Average: {int(epoch)+1:03d}/{int(num_epochs):03d} ')
                    print(f'| Mean L1 Training Loss: {epoch_average_loss :.5f} ')
                    print(f'| Mean Data Loss: {epoch_average_data_loss :.5f} ')
                    if plugin_manager.enabled["phys"]:
                        print(f'| Mean Physics Loss: {epoch_average_phys_loss :.5f} ')
                    if plugin_manager.enabled["op"]:
                        print(f'| Mean Operator Loss: {epoch_average_op_loss :.5f} ')
                        print(f'| R_m: {epoch_average_op_loss :.5f} ')
                    if plugin_manager.enabled["spec"]:
                        print(f'| Mean Spectral Loss: {epoch_average_spec_loss :.5f} ')
                        print(f'| R_e: {epoch_average_spec_loss :.5f} ')
                    print(f'| Mean L1 Validation Loss: {val_loss[0] :.5f} ')
                    print(f'| MSE T850: {mse[0][0] :.3f} ')
                    print(f'| MSE Z500: {mse[1][0] :.3f} ')
                    print(f'| MSE U850: {mse[2][0] :.3f} ')
                    print(f'| MSE V850: {mse[3][0] :.3f} ')
                    print(f'| MSE Q850: {mse[4][0]*1000 :.3f} ')
                    print(f'| MSE T2M:  {mse[5][0] :.3f} ')
                    print(f'| MSE U10:  {mse[6][0] :.3f} ')
                    print(f'| MSE V10:  {mse[7][0] :.3f} ')
                    print(f'| MSE MSL:  {mse[8][0] :.3f} ')
                    print(f'| ACC T850: {acc[0][0] :.3f} ')
                    print(f'| ACC Z500: {acc[1][0] :.3f} ')
                    print(f'| ACC U850: {acc[2][0] :.3f} ')
                    print(f'| ACC V850: {acc[3][0] :.3f} ')
                    print(f'| ACC Q850: {acc[4][0] :.3f} ')
                    print(f'| ACC T2M:  {acc[5][0] :.3f} ')
                    print(f'| ACC U10:  {acc[6][0] :.3f} ')
                    print(f'| ACC V10:  {acc[7][0] :.3f} ')
                    print(f'| ACC MSL:  {acc[8][0] :.3f} ')
                    print(f'| Validation time: {dt_validation : .5f}')
                    print(f'| Total samples: {total_samples :.3f}')
                    print(f'| Learning Rate: {lr :.7f}')

            scheduler.step(epoch+1)

if __name__ == '__main__':
    repo_root = os.path.dirname(os.path.abspath(__file__))
    params = {}
    params['train_data_path'] = env_or_default('PANGU_TRAIN_DATA_PATH', os.path.join(repo_root, 'my_data', 'era_subset.zarr'))
    params['valid_data_path'] = env_or_default('PANGU_VALID_DATA_PATH', os.path.join(repo_root, 'my_data', 'era_subset.zarr'))
    params['pressure_static_data_path'] = env_or_default('PANGU_PRESSURE_STATIC_PATH', os.path.join(repo_root, 'constant_masks', 'pressure_zarr.npy'))
    params['surface_static_data_path'] = env_or_default('PANGU_SURFACE_STATIC_PATH', os.path.join(repo_root, 'constant_masks', 'surface_zarr.npy'))
    params['dt'] = 24
    params['data_distributed'] = True
    params['filetype'] = env_or_default('PANGU_FILETYPE', 'zarr') # hdf5, netcdf, or zarr
    params['num_epochs'] = int(env_or_default('PANGU_NUM_EPOCHS', '5'))
    params['C'] = int(env_or_default('PANGU_C', '192'))
    params['std_floor'] = float(env_or_default('PANGU_STD_FLOOR', '1e-5'))
    params['use_amp'] = env_or_default('PANGU_USE_AMP', '1').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['skip_validation'] = env_or_default('PANGU_SKIP_VALIDATION', '0').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['optimizer'] = env_or_default('PANGU_OPTIMIZER', 'adam')
    params['lr'] = float(env_or_default('PANGU_LR', '5e-4'))
    params['train_split_ratio'] = float(env_or_default('PANGU_TRAIN_SPLIT', '0.8'))
    params['grad_clip_norm'] = float(env_or_default('PANGU_GRAD_CLIP_NORM', '1.0'))
    params['warmup_t'] = int(env_or_default('PANGU_WARMUP_T', '5'))
    params['warmup_lr_init'] = float(env_or_default('PANGU_WARMUP_LR_INIT', str(params['lr'])))
    params['weight_decay'] = float(env_or_default('PANGU_WEIGHT_DECAY', '3e-6'))
    params['sgd_momentum'] = float(env_or_default('PANGU_SGD_MOMENTUM', '0.0'))
    params['num_workers'] = int(env_or_default('PANGU_NUM_WORKERS', '0'))
    params['pin_memory'] = env_or_default('PANGU_PIN_MEMORY', '0').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['persistent_workers'] = env_or_default('PANGU_PERSISTENT_WORKERS', '0').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['prefetch_factor'] = int(env_or_default('PANGU_PREFETCH_FACTOR', '2'))
    params['seed'] = int(env_or_default('PANGU_SEED', '1'))
    params['shuffle_seed'] = int(env_or_default('PANGU_SHUFFLE_SEED', str(params['seed'])))
    params['phys_enable'] = env_or_default('PANGU_PHYS_ENABLE', '0').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['phys_lambda'] = float(env_or_default('PANGU_PHYS_LAMBDA', '0.1'))
    params['phys_surface_weight'] = float(env_or_default('PANGU_PHYS_SURFACE_WEIGHT', '0.5'))
    params['phys_temperature_weight'] = float(env_or_default('PANGU_PHYS_TEMPERATURE_WEIGHT', '0.1'))
    params['phys_vorticity_weight'] = float(env_or_default('PANGU_PHYS_VORTICITY_WEIGHT', '0.1'))
    params['op_enable'] = env_or_default('PANGU_OP_ENABLE', '0').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['op_lambda'] = float(env_or_default('PANGU_OP_LAMBDA', '0.05'))
    params['op_include_advection'] = env_or_default('PANGU_OP_INCLUDE_ADVECTION', '1').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['spec_enable'] = env_or_default('PANGU_SPEC_ENABLE', '0').lower() in ('1', 'true', 'yes', 'y', 'on')
    params['spec_lambda'] = float(env_or_default('PANGU_SPEC_LAMBDA', '0.05'))
    params['spec_bins'] = int(env_or_default('PANGU_SPEC_BINS', '32'))
    subset_size_str = env_or_default('PANGU_SUBSET_SIZE', '16')
    valid_subset_size_str = env_or_default('PANGU_VALID_SUBSET_SIZE', '6')
    params['subset_size'] = None if subset_size_str.lower() == 'none' else int(subset_size_str)
    params['validation_subset_size'] = None if valid_subset_size_str.lower() == 'none' else int(valid_subset_size_str)
    params['restart'] = False
    params['hash'] = "20240522_295466069"
    params['Lite'] = True
    params['daily'] = False
    params['save_counter'] = 51 # 56# 61 #  100

    # Specify model
    params['model'] = env_or_default('PANGU_MODEL', '2D')
    # pangu        = full run
    # panguLite    = light model
    # relativeBias = relative bias
    # noBias       = no bias
    # 2D           = 2D transformer
    # threeLayer   = 1 more down/upsampling layer
    # positionEmbedding     = absolute position embedding

    # Save directory
    base_save_dir = os.path.join(repo_root, 'trained_models', 'my_runs') + os.sep
        
    
    # Set seeds for reproducibility
    set_all_seeds(params['seed'])
    
    device, slurm_localid, rank, world_size = init_distributed()
    is_distributed = dist.is_available() and dist.is_initialized() and world_size > 1

    hash_key = params['hash']
    group = None
    if is_distributed:
        group = dist.new_group(list(range(world_size)))

    if rank == 0:
        if not params['restart']: # If this is a new run
            dt = datetime.datetime.now()
            date_string = dt.strftime("%Y%m%d")
            hash_key = date_string + "_" + str(abs(hash(datetime.datetime.now())))[:-10]
            
        elif params['hash'] is None:
            raise ValueError("If reloading from checkpoint, must specify a hash key to read from")
        else:
            hash_key = params['hash']

    if is_distributed:
        if not params['restart']:
            hash_key_list = [hash_key]
            dist.broadcast_object_list(hash_key_list, src=0, group=group)
            hash_key = hash_key_list[0]
            params['hash'] = hash_key
        else:
            hash_key_list = [hash_key]
            dist.broadcast_object_list(hash_key_list, src=0, group=group)
    else:
        params['hash'] = hash_key
    

    params['save_dir'] = {
        'pangu':        base_save_dir + 'panguMoreData/' + hash_key + '/',
        'panguLite':    base_save_dir + 'panguLite/' + hash_key + '/',
        'relativeBias': base_save_dir + 'relativeBiasLite/' + hash_key + '/',
        'noBiasLite':   base_save_dir + 'noBiasLite/' + hash_key + '/',
        '2D':           base_save_dir + 'twoDimensionalLite/' + hash_key + '/',
        'threeLayer':   base_save_dir + 'threeLayerLite/' + hash_key + '/',
        'positionEmbedding':   base_save_dir + 'posEmbeddingLite/' + hash_key + '/',
        '2Dim192':           base_save_dir + 'twoDim192Lite/' + hash_key + '/',
        '2DPosEmb': base_save_dir + 'twoDimPosEmb/' + hash_key + '/',
        '2DPosEmbLite': base_save_dir + 'twoDimPosEmbLite/' + hash_key + '/',
    }
            
    if rank == 0:
        logging.info("Model will be saved in", params['save_dir'][params['model']])

        # If starting a new run
        if not params['restart']:
            os.makedirs(params['save_dir'][params['model']], exist_ok=True)
    
            # dump parameters into json directory
            with open(params['save_dir'][params['model']] + "params_" + hash_key + '.json', 'w') as params_file:
                json.dump(params, params_file)
        
    # initialize patch size: currently, patch size is only (2, 8, 8) for PanguLite.
    # patch size is (2, 4, 4) for all other sizes.
    batch_size_override = os.getenv('PANGU_BATCH_SIZE')
    if batch_size_override is not None and batch_size_override.strip() != '':
        batch_size_value = int(batch_size_override)
    else:
        batch_size_value = 1

    if params['Lite']:
        params['patch_size'] = (2, 8, 8)
        if params['model'] == '2D' or params['model'] == '2Dim192':
            params['batch_size'] = batch_size_value
        else:
            params['batch_size'] = batch_size_value
        params['lat_crop']   = (3, 4) # Do not change if input image size of (721, 1440)
        params['lon_crop']   = (0, 0) # Do not change if input image size of (721, 1440)
    else:
        params['patch_size'] = (2, 4, 4)
        params['batch_size'] = batch_size_value
        params['lat_crop']   = (1, 2) # Do not change if input image size of (721, 1440)
        params['lon_crop']   = (0, 0) # Do not change if input image size of (721, 1440)

    # CHANGE TO YOUR DATA DIRECTORIES
    delta_override = os.getenv('PANGU_DELTA_T_DIVISOR')
    if delta_override is not None and delta_override.strip() != '':
        params['delta_T_divisor'] = int(delta_override)
    elif params['filetype'] == 'netcdf':
        params['delta_T_divisor'] = 6
    elif params['train_data_path'] == '/lsdf/kit/imk-tro/projects/Gruppe_Quinting/ec.era5/1959-2023_01_10-wb13-6h-1440x721.zarr':
        params['delta_T_divisor'] = 6 # Required for WeatherBench2 download with 6-hourly time resolution
    elif params['train_data_path'] == '/lsdf/kit/imk-tro/projects/Gruppe_Quinting/ec.era5/era5.zarr':
        params['delta_T_divisor'] = 1 # Required for WeatherBench2 download with hourly time resolution
    else:
        params['delta_T_divisor'] = 6 # Baseline assumption is 6-hourly subsampled data. 

    ensure_required_files(params)
    training_loop(params, device, slurm_localid, rank, world_size)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    
