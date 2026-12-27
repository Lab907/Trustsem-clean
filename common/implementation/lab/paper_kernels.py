"""Upstream source excerpts. See upstream/ for the original notices and licenses."""
import math
import numpy as np
import torch
import torch as th
from torch import nn
from torch.nn.init import trunc_normal_


# From diffll/models/ddm.py

def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas

# From gesco/guided_diffusion/nn.py

def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = th.exp(
        -math.log(max_period) * th.arange(start=0, end=half, dtype=th.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

# From ibrff/backbones/Adaptive_Filter_Module.py

class SAF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.complex_weight_high = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        self.complex_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)

        trunc_normal_(self.complex_weight_high, std=.02)
        trunc_normal_(self.complex_weight, std=.02)
        self.threshold_param = nn.Parameter(torch.rand(1))

    def create_adaptive_high_freq_mask(self, x_fft):
        B, N = x_fft.shape
        x_fft = x_fft.unsqueeze(-1)
        energy = torch.abs(x_fft).pow(2).sum(dim=-1)

        flat_energy = energy.view(B, -1)
        median_energy = flat_energy.median(dim=1, keepdim=True)[0]
        median_energy = median_energy.view(B, 1)

        epsilon = 1e-6
        normalized_energy = energy / (median_energy + epsilon)

        adaptive_mask = ((normalized_energy > self.threshold_param).float() - self.threshold_param).detach() + self.threshold_param
        return adaptive_mask

    def forward(self, x_in):
        dtype = x_in.dtype
        x = x_in.to(torch.float32)

        x_complex = x[:, 0, :] + 1j*x[:, 1, :]
        x_fft = torch.fft.fft(x_complex)

        weight = torch.view_as_complex(self.complex_weight)
        x_weighted = x_fft * weight

        freq_mask = self.create_adaptive_high_freq_mask(x_fft)
        x_masked = (x_fft * freq_mask).to(x.device)
        weight_high = torch.view_as_complex(self.complex_weight_high)
        x_weighted2 = x_masked * weight_high

        x_weighted += x_weighted2

        x = torch.fft.ifft(x_weighted)

        x_real = torch.real(x).unsqueeze(1)
        x_imag = torch.imag(x).unsqueeze(1)
        x_comb = torch.cat((x_real, x_imag), dim=1).to(dtype)
        return x_comb

# From satiq/util/processing.py

def get_distances_numpy(embeddings):
    """
    Get the pairwise distances between the given embeddings, using angular distance.
    Uses numpy functions rather than tensorflow - should be faster outside training, but can be slightly less accurate.

    Args:
        embeddings (np.ndarray): Embeddings to get distances for.
    """
    feature = embeddings / np.linalg.norm(embeddings, axis=1)[:, np.newaxis]
    angular_distances = 1 - np.matmul(feature, feature.T)
    angular_distances = np.maximum(angular_distances, 0.0)
    return angular_distances
