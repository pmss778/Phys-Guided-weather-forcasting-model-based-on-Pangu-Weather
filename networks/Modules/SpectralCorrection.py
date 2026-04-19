import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralCorrectionLayer2D(nn.Module):
    """Spectral correction with radial energy monitoring and dynamic low-pass masking."""

    def __init__(self, keep_ratio=0.35, init_strength=0.4, target_decay=1.67, init_sharpness=18.0, init_dynamic_gain=2.0):
        super().__init__()
        self.eps = 1e-6

        keep_ratio = max(0.05, min(float(keep_ratio), 0.95))
        init_strength = max(self.eps, min(float(init_strength), 1.0 - self.eps))

        self.cutoff_logit = nn.Parameter(torch.logit(torch.tensor(keep_ratio, dtype=torch.float32), eps=self.eps))
        self.blend_logit = nn.Parameter(torch.logit(torch.tensor(init_strength, dtype=torch.float32), eps=self.eps))
        self.sharpness_raw = nn.Parameter(torch.tensor(float(init_sharpness), dtype=torch.float32))
        self.dynamic_gain_raw = nn.Parameter(torch.tensor(float(init_dynamic_gain), dtype=torch.float32))
        self.register_buffer("target_decay", torch.tensor(float(target_decay), dtype=torch.float32))

        self.last_monitor = {}

    def _radius_map(self, lat, lon, device, dtype):
        k_lat = torch.fft.fftfreq(lat, d=1.0, device=device)
        k_lon = torch.fft.rfftfreq(lon, d=1.0, device=device)
        radius = torch.sqrt(k_lat[:, None] ** 2 + k_lon[None, :] ** 2)
        radius = radius / (radius.max() + self.eps)
        return radius.to(dtype)

    def _radial_profile(self, power2d, radius):
        bins = int(max(8, min(power2d.shape[0], power2d.shape[1]) // 2))
        idx = torch.clamp((radius * (bins - 1)).long(), min=0, max=bins - 1)

        prof = torch.zeros(bins, device=power2d.device, dtype=power2d.dtype)
        cnt = torch.zeros(bins, device=power2d.device, dtype=power2d.dtype)

        prof.scatter_add_(0, idx.reshape(-1), power2d.reshape(-1))
        cnt.scatter_add_(0, idx.reshape(-1), torch.ones_like(power2d).reshape(-1))
        prof = prof / torch.clamp(cnt, min=1.0)

        freq = torch.linspace(0.0, 1.0, bins, device=power2d.device, dtype=power2d.dtype)
        return freq, prof

    def _estimate_decay(self, freq, profile):
        valid = (freq > 0) & (profile > 0)
        if valid.sum() < 3:
            return torch.tensor(0.0, device=profile.device, dtype=profile.dtype)

        x = torch.log(freq[valid] + self.eps)
        y = torch.log(profile[valid] + self.eps)
        x_mean = x.mean()
        y_mean = y.mean()
        var = torch.sum((x - x_mean) ** 2) + self.eps
        cov = torch.sum((x - x_mean) * (y - y_mean))
        slope = cov / var
        return -slope

    def _expected_profile(self, freq, profile):
        valid = (freq > 0) & (profile > 0)
        if valid.sum() < 2:
            return profile

        low_band = valid & (freq <= 0.2)
        if low_band.sum() < 1:
            low_band = valid

        ref_energy = profile[low_band].mean()
        ref_freq = torch.clamp(freq[low_band].mean(), min=self.eps)
        expected = ref_energy * torch.pow(torch.clamp(freq, min=self.eps) / ref_freq, -self.target_decay)
        expected = torch.clamp(expected, min=self.eps)
        expected[0] = profile[0]
        return expected

    def forward(self, x):
        """
        x: tensor with shape (..., lat, lon)
        returns tensor with same shape
        """
        if x.dim() < 2:
            return x

        original_dtype = x.dtype
        x_work = x.to(torch.float32)

        lat = x.shape[-2]
        lon = x.shape[-1]
        x_fft = torch.fft.rfft2(x_work, dim=(-2, -1), norm="ortho")

        power2d = (x_fft.real.square() + x_fft.imag.square()).mean(dim=tuple(range(x_fft.dim() - 2)))
        radius = self._radius_map(lat, lon, device=x.device, dtype=power2d.dtype)
        freq, radial_energy = self._radial_profile(power2d, radius)

        expected_energy = self._expected_profile(freq, radial_energy)
        excess = F.relu(radial_energy - expected_energy) / (expected_energy + self.eps)

        cutoff = torch.sigmoid(self.cutoff_logit)
        sharpness = F.softplus(self.sharpness_raw) + 1.0
        base_mask = torch.sigmoid((cutoff - radius) * sharpness)

        high_bins = freq >= cutoff.detach()
        if bool(high_bins.any()):
            hf_excess = excess[high_bins].mean().detach()
            hf_energy = radial_energy[high_bins].mean().detach()
        else:
            hf_excess = torch.tensor(0.0, device=x.device, dtype=power2d.dtype)
            hf_energy = torch.tensor(0.0, device=x.device, dtype=power2d.dtype)

        low_bins = freq < cutoff.detach()
        if bool(low_bins.any()):
            lf_energy = radial_energy[low_bins].mean().detach()
        else:
            lf_energy = torch.tensor(0.0, device=x.device, dtype=power2d.dtype)

        dynamic_gain = F.softplus(self.dynamic_gain_raw)
        attenuation = 0.95 * torch.sigmoid(dynamic_gain * (hf_excess - 0.05))
        dynamic_mask = 1.0 - attenuation * (1.0 - base_mask)

        mask = torch.clamp(dynamic_mask, min=0.0, max=1.0)
        while mask.dim() < x_fft.dim():
            mask = mask.unsqueeze(0)

        filtered_fft = x_fft * mask
        x_filtered = torch.fft.irfft2(filtered_fft, s=(lat, lon), dim=(-2, -1), norm="ortho")

        alpha = torch.sigmoid(self.blend_logit).to(x_work.dtype)
        corrected = (1.0 - alpha) * x_work + alpha * x_filtered

        self.last_monitor = {
            "cutoff": float(cutoff.detach().cpu().item()),
            "blend_alpha": float(alpha.detach().cpu().item()),
            "attenuation": float(attenuation.detach().cpu().item()),
            "observed_decay": float(self._estimate_decay(freq, radial_energy).detach().cpu().item()),
            "target_decay": float(self.target_decay.detach().cpu().item()),
            "hf_to_lf_energy_ratio": float((hf_energy / (lf_energy + self.eps)).cpu().item()),
        }

        return corrected.to(original_dtype)
