"""Receiver-side extensions of the three published single-task algorithms."""
import math
import sys
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from semantic import DEV, NoisePredictor, latent, pilot_sigma, sweep, waveform


def train_rf_prior():
    """Fit a waveform epsilon predictor to historical high-SNR received fingerprints."""
    sweep.e.seed(70121)
    link = sweep.f.common.get_link()
    rows = []
    with torch.no_grad():
        for batch in range(32):
            tx = torch.randint(32, (192,), device=DEV)
            rx = torch.randint(10, 16, (192,), device=DEV)
            obs, _ = link.acquire(link.pilot.expand(192, -1), tx, rx,
                                  torch.full((192,), 90., device=DEV), 324000 + batch)
            rows.append(latent(sweep.e.inverse(obs.bands[:, 1])))
    bank = torch.cat(rows)
    scale = bank.square().mean().sqrt()
    bank /= scale
    model = NoisePredictor(8).to(DEV)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for step in range(1600):
        clean = bank[torch.randint(len(bank), (48,), device=DEV)]
        level = torch.empty((48, 1, 1, 1), device=DEV).uniform_(math.log(.015), math.log(4.)).exp()
        noise = torch.randn_like(clean)
        loss = (model(clean + level * noise, level) - noise).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save(dict(state=model.state_dict(), scale=scale), OUT / "rf_prior.pt")
    print("trained RF prior", len(bank), float(scale), flush=True)


def restore_rf(method, obs, raw, net, prior, scale, strength, seed):
    # Both support and query go through the same restoration. No identity label is used.
    observed = latent(sweep.e.inverse(obs.bands[:, 1])) / scale
    sigma = pilot_sigma(raw) / (math.sqrt(2) * scale)
    state = observed
    if method == "cddm":
        sigma = sigma * strength
        for i in range(8, 0, -1):
            state = state - sigma / 8 * prior(state, sigma * (i / 8))
    else:
        generator = torch.Generator(device=DEV).manual_seed(seed)
        def random():
            return torch.randn(observed.shape, device=DEV, generator=generator)
        # Start near the observed preamble, then condition the posterior on both
        # the aligned observation and its embedding in the frozen fingerprint reader.
        sigma = .35 * sigma
        state = observed + sigma * random()
        observed_id = net.rf(obs.bands[:, 1]).detach()
        for i in range(8, 0, -1):
            level = sigma * (i / 8)
            next_level = sigma * ((i - 1) / 8)
            with torch.enable_grad():
                noisy = state.detach().requires_grad_(True)
                clean = noisy - level * prior(noisy, level)
                features = net.rf(sweep.e.wave(waveform(clean * scale)))
                data_loss = (clean - observed).square().mean((1, 2, 3))
                confirm_loss = 1 - torch.nn.functional.cosine_similarity(features, observed_id)
                gradient = torch.autograd.grad((data_loss + confirm_loss).sum(), noisy)[0]
            ratio = ((i - 1) / i) ** 2
            state = clean.detach() + ratio * (noisy.detach() - clean.detach())
            if i > 1:
                state = state + next_level * math.sqrt(1 - ratio) * random()
            magnitude = gradient.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-8)
            state = state - strength * (level / 8) * gradient / magnitude
    restored = sweep.e.wave(waveform(state * scale))
    return restored


def rank_restored(net, support, query, obs):
    anchors = net.rf(support).reshape(5, 5, -1)
    bands = obs.bands.clone()
    bands[:, 1] = query
    return sweep.f.common.scores(net.rf, bands, anchors)


class CSIPayload:
    """Use the same 52 reliable pilot tones for payload channel estimation and RF."""
    def __init__(self, link):
        self.pilot = link.pilot
        self.reference = torch.fft.fft(self.pilot)
        n = len(self.pilot)
        tones = torch.arange(1, n, device=DEV)
        self.k = torch.stack([g[self.reference[g].abs().argmax()] for g in tones.tensor_split(52)])
        taps = torch.arange(-8, 9, device=DEV)
        self.dictionary = torch.exp(-2j * torch.pi * torch.arange(n, device=DEV)[:, None] * taps / n)
        self.fit = torch.linalg.pinv(self.dictionary[self.k])

    def recover(self, obs, raw, mix):
        received = sweep.e.inverse(obs.bands[:, 1]) + self.pilot
        response = torch.fft.fft(received)[:, self.k] / self.reference[self.k]
        taps = response @ self.fit.T
        smooth = taps @ self.dictionary.T
        channel = 1 + mix * (smooth - 1)
        noise = pilot_sigma(raw).flatten()[:, None].square()
        equalizer = channel.conj() / (channel.abs().square() + noise).clamp_min(1e-6)
        return torch.fft.ifft(torch.fft.fft(obs.payload) * equalizer)


if __name__ == "__main__":
    train_rf_prior()
