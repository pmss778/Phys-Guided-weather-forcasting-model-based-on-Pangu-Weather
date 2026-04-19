import sys
import os

sys.path.append("./networks/")
import torch
from Modules.Attention import EarthSpecificLayer2D
from Modules.Embedding import PatchEmbedding2D, PatchRecovery2D
from Modules.SpectralCorrection import SpectralCorrectionLayer2D
from Modules.Sampling import DownSample2D, UpSample2D
from torch import linspace, nn


class PanguModel(nn.Module):
  """Class defintiion of 2D Lite model."""

  def __init__(self, dim=int(192*1.5), patch_size=(8, 8), device='cpu'):
    """
    Initialize 2D Lite model.

    dim: int
    patch_size = Tuple(int, int)
            patch size in the height, lat, long directions
    device: String
            device that the code is offloaded onto.
    """
    super().__init__()
    # Drop path rate is linearly increased as the depth increases
    drop_list = linspace(0, 0.2, 8) # used to be drop_path_list
    
    self.dim = dim
    self.patch_size = patch_size

    # Patch embedding
    self._input_layer = PatchEmbedding2D(patch_size, dim=self.dim, device=device)

    # Four basic layers
    self.layer1 = EarthSpecificLayer2D(2, self.dim, drop_list[:2], 6,  input_shape=[8, 93], device=device, input_resolution=(93, 180), window_size=torch.tensor([6, 12]))
    self.layer2 = EarthSpecificLayer2D(6, 2*self.dim, drop_list[2:], 12, input_shape=[8, 46], device=device, input_resolution=(46, 90), window_size=torch.tensor([6, 12]))
    self.layer3 = EarthSpecificLayer2D(6, 2*self.dim, drop_list[2:], 12, input_shape=[8, 46], device=device, input_resolution=(46, 90), window_size=torch.tensor([6, 12]))
    self.layer4 = EarthSpecificLayer2D(2, self.dim, drop_list[:2], 6,  input_shape=[8, 93], device=device, input_resolution=(93, 180), window_size=torch.tensor([6, 12]))

    # Upsample and downsample
    self.upsample = UpSample2D(self.dim*2, self.dim, n_lat=46, n_lon=90, lat_crop=(0, 1), lon_crop=(0, 0))

    self.downsample = DownSample2D(self.dim, downsampling=(2,2))
    
    # Patch Recovery
    self._output_layer = PatchRecovery2D(self.patch_size, dim=2*self.dim) # added patch size

    self.use_spectral_correction = os.getenv("PANGU_SCL_ENABLE", "0").lower() in ("1", "true", "yes", "y", "on")
    if self.use_spectral_correction:
      keep_ratio = float(os.getenv("PANGU_SCL_KEEP_RATIO", "0.35"))
      init_strength = float(os.getenv("PANGU_SCL_STRENGTH", "0.4"))
      target_decay = float(os.getenv("PANGU_SCL_TARGET_DECAY", "1.67"))
      init_sharpness = float(os.getenv("PANGU_SCL_SHARPNESS", "18.0"))
      dynamic_gain = float(os.getenv("PANGU_SCL_DYNAMIC_GAIN", "2.0"))
      self.scl_pressure = SpectralCorrectionLayer2D(
        keep_ratio=keep_ratio,
        init_strength=init_strength,
        target_decay=target_decay,
        init_sharpness=init_sharpness,
        init_dynamic_gain=dynamic_gain,
      )
      self.scl_surface = SpectralCorrectionLayer2D(
        keep_ratio=keep_ratio,
        init_strength=init_strength,
        target_decay=target_decay,
        init_sharpness=init_sharpness,
        init_dynamic_gain=dynamic_gain,
      )
    
  def forward(self, input, input_surface):
    """
    Forward pass of 2D Pangu-Lite model with absolute position bias.
    
    input: Tensor
      of shape (n_batch,  n_fields*n_vert, n_lat, n_lon) 
    input_surface: Tensor
      of shape (n_batch, n_fields, n_lat, n_lon) 

    Returns
    -------
    output: Tensor
      of shape (n_batch,  n_fields*n_vert, n_lat, n_lon)
    output_surface: Tensor
      of shape (n_batch, n_fields, n_lat, n_lon) 
    """
    # Embed the input fields into patches

    x = self._input_layer(input, input_surface)
    n_patch_lat = input.shape[-2] // self.patch_size[0]
    n_patch_lon = input.shape[-1] // self.patch_size[1]

    # Encoder, composed of two layers
    # Layer 1, shape (8, 91, 180, C), C = 192 as in the original paper
    x = self.layer1(x, n_patch_lat, n_patch_lon) 
    
    # Store the tensor for skip-connection
    skip = x.clone()
    
    # Downsample from (8, 91, 180) to (8, 46, 90)
    x = self.downsample(x, n_patch_lat, n_patch_lon)
    n_patch_lat_ds = (n_patch_lat + (n_patch_lat % 2)) // 2
    n_patch_lon_ds = (n_patch_lon + (n_patch_lon % 2)) // 2

    # Layer 2, shape (8, 46, 90, 2C), C = 192 as in the original paper
    x = self.layer2(x, n_patch_lat_ds, n_patch_lon_ds) 

    # Decoder, composed of two layers
    # Layer 3, shape (8, 91, 180, 2C), C = 192 as in the original paper
    x = self.layer3(x, n_patch_lat_ds, n_patch_lon_ds) 

    # Upsample from (8, 46, 90) to (8, 91, 180)
    lat_crop = (0, n_patch_lat_ds * 2 - n_patch_lat)
    lon_crop = (0, n_patch_lon_ds * 2 - n_patch_lon)
    x = self.upsample(x, n_lat=n_patch_lat_ds, n_lon=n_patch_lon_ds, lat_crop=lat_crop, lon_crop=lon_crop)

    # Layer 4, shape (8, 91, 180, 2C), C = 192 as in the original paper
    x = self.layer4(x, n_patch_lat, n_patch_lon) 

    # Skip connect, in last dimension(C from 192 to 384)
    x = torch.cat((skip, x), dim=2)

    # Recover the output fields from patches
    output, output_surface = self._output_layer(x, n_patch_lat, n_patch_lon)

    if self.use_spectral_correction:
      output = self.scl_pressure(output)
      output_surface = self.scl_surface(output_surface)

    return output, output_surface
