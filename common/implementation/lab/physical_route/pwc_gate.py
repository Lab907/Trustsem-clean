# BUPT-GAMMA/FoundWSR db821637f0926b16e6081ad283171cb2693734fe, Apache-2.0.
# Unmodified ChannelGatingNet excerpt; see LICENSE_PWCDiff.
import torch
from torch import nn

class ChannelGatingNet(nn.Module):
    def __init__(self, hidden_dim=64, n_channels=7):  # e.g., rician, cfo, sro
        super().__init__()
        self.time_conv = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        self.freq_conv = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=16, kernel_size=1),
            nn.GroupNorm(1, 16), nn.GELU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1, groups=16),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

        self.mlp = nn.Sequential(
            nn.Linear(32 * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_channels),
            nn.Softmax(dim=-1)
        )

    def forward(self, x, fx):
        time_feat = self.time_conv(x)
        freq_feat = self.freq_conv(fx)
        feat = torch.cat([time_feat, freq_feat], dim=-1)
        weights = self.mlp(feat)
        return weights
