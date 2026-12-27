from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LatentEncoder(nn.Module):
    """Joint RGB encoder; 16 real latent channels preserve the wire budget."""

    def __init__(self, in_ch: int = 3, hidden: int = 128, channel_ch: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.SiLU(),
            ResBlock(hidden),
            ResBlock(hidden),
            ResBlock(hidden),
            nn.Conv2d(hidden, channel_ch, 3, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


class LatentDecoder(nn.Module):
    def __init__(self, hidden: int = 256, channel_ch: int = 16, out_ch: int = 3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channel_ch * 2, hidden, 3, padding=1), nn.SiLU(),
            ResBlock(hidden), ResBlock(hidden), ResBlock(hidden), ResBlock(hidden),
            nn.Conv2d(hidden, out_ch, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, latent_with_csi: torch.Tensor) -> torch.Tensor:
        return self.body(latent_with_csi)


class RGBJSCC(nn.Module):
    """FINAL-compatible residual architecture, jointly trained RGB input/output."""
    def __init__(self):
        super().__init__()
        self.encoder = LatentEncoder()
        self.decoder = LatentDecoder()

    def normalized_encode(self, rgb):
        raw = self.encoder(rgb)
        return raw / raw.float().square().mean((1,2,3), keepdim=True).clamp_min(1e-6).sqrt()

    def forward(self, rgb, snr_db=20.0):
        latent = self.normalized_encode(rgb)
        if snr_db is not None:
            latent = latent + torch.randn_like(latent) * (10.0 ** (-snr_db / 20.0))
        return self.decoder(torch.cat([latent, torch.ones_like(latent)], dim=1))
