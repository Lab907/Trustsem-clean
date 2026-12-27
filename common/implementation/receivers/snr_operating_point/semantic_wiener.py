"""Packet-gated Wiener estimation of the eight post-GDP semantic subbands."""
import torch

from projected_rf_diffusion.receiver import f


class SemanticWiener:
    def __init__(self, prior, gate_db):
        self.mean = prior["mean"]
        self.energy = prior["eigenvalues"]
        self.vectors = prior["eigenvectors"]
        self.gate_db = gate_db

    def apply(self, code, noise):
        active = -10 * noise.log10() <= self.gate_db
        if not active.any():
            return code, active
        bands = f.e.wave(code)
        centered = bands.flatten(2) - self.mean
        # The measured variance is complex power. Each real I/Q component gets half.
        gain = self.energy / (self.energy + noise[:, None, None] * .5).clamp_min(1e-10)
        coordinates = torch.einsum("nbc,bcd->nbd", centered, self.vectors)
        estimate = torch.einsum("nbd,bcd->nbc", coordinates * gain, self.vectors) + self.mean
        restored = f.e.inverse(estimate.reshape_as(bands))
        return torch.where(active[:, None], restored, code), active
