"""CIFAR-100/256-symbol adaptations of CDDM and HiFi-DiffCom."""
import copy
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from snr_operating_point import search as sweep

DEV = sweep.e.DEV
WEIGHTS = HERE / "semantic_weights.pt"
TRAIN_SEED = 16419


class NoisePredictor(nn.Module):
    """Small two-scale epsilon predictor conditioned on continuous log noise level."""
    def __init__(self, channels):
        super().__init__()
        self.input = nn.Conv2d(channels + 1, 32, 3, padding=1)
        self.down = nn.Sequential(nn.GroupNorm(4,32), nn.SiLU(), nn.Conv2d(32,48,3,2,1))
        self.middle = nn.Sequential(nn.GroupNorm(6,48), nn.SiLU(), nn.Conv2d(48,48,3,padding=1),
                                    nn.GroupNorm(6,48), nn.SiLU(), nn.Conv2d(48,48,3,padding=1))
        self.up = nn.Conv2d(48,32,3,padding=1)
        self.output = nn.Sequential(nn.GroupNorm(4,32), nn.SiLU(), nn.Conv2d(32,channels,3,padding=1))

    def forward(self, state, sigma):
        level = sigma.log().expand(-1, 1, *state.shape[2:]) / 4
        local = self.input(torch.cat([state, level], dim=1))
        low = self.down(local)
        high = self.up(F.interpolate(low + self.middle(low), size=local.shape[2:], mode="nearest"))
        return self.output(local + high)


def latent(z):
    return torch.cat([z.real, z.imag], dim=1).reshape(-1,8,8,8) * math.sqrt(2)


def waveform(x):
    real, imag = (x.flatten(1) / math.sqrt(2)).chunk(2, dim=1)
    return torch.complex(real, imag)


def pilot_sigma(raw):
    first, second, _ = raw
    cross = (first.conj() * second).mean(1)
    second = second * (-1j * cross.angle())[:, None].exp()
    noise = (first - second).abs().square().mean(1) / 2
    return (noise / cross.abs().clamp_min(1e-6)).sqrt().clamp(.018,.85).reshape(-1,1,1,1)


@torch.no_grad()
def denoise_code(net, y, sigma):
    # CDDM deterministic reverse transitions in x_t/sqrt(alpha_bar_t) coordinates.
    state = latent(y)
    for i in range(8, 0, -1):
        eps = net(state, sigma * (i / 8))
        state = state - (sigma / 8) * eps
    return waveform(state)


def guided_image(net, codec, channel, y, taps, sigma, direct, generator, scale, strength):
    # HiFi initialization and both data consistency terms. sigma is in [0,1] RGB units.
    sigma = (sigma * scale).clamp(.018, .6)
    def random_like(x):
        return torch.randn(x.shape, device=x.device, generator=generator)
    state = direct + sigma * random_like(direct)
    for i in range(8, 0, -1):
        s = sigma * (i / 8)
        next_s = sigma * ((i-1) / 8)
        with torch.enable_grad():
            xt = state.detach().requires_grad_(True)
            x0 = xt - s * net(xt, s)
            predicted = channel(codec.encode(x0), taps)
            latent_error = (predicted - y).abs().square().mean(1)
            confirm = (codec.decode(predicted) - direct).square().mean((1,2,3))
            gradient = torch.autograd.grad((latent_error + confirm).sum(), xt)[0]
        # Gaussian ancestral transition in variance-exploding coordinates.
        ratio = (next_s / s).square()
        proposal = x0.detach() + ratio * (xt.detach() - x0.detach())
        if i > 1:
            proposal += next_s * (1-ratio).sqrt() * random_like(xt)
        state = proposal - strength * gradient
    return state.clamp(0,1)


def train():
    sweep.e.seed(TRAIN_SEED)
    codec = sweep.original.load_compact(1701).codec.eval().requires_grad_(False)
    bank, _ = sweep.e.images()
    train_images = bank[:4500]
    with torch.no_grad():
        codes = torch.cat([latent(codec.encode(x)) for x in train_images.split(256)])
    models = {}
    for name, clean in (("cddm",codes), ("prior",train_images)):
        model = NoisePredictor(clean.shape[1]).to(DEV)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
        for step in range(1600):
            x = clean[torch.randint(len(clean),(48,), device=DEV)]
            s = torch.empty((len(x),1,1,1),device=DEV).uniform_(math.log(.002),math.log(.85)).exp()
            eps = torch.randn_like(x)
            loss = F.mse_loss(model(x+s*eps,s),eps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        models[name] = model.eval().requires_grad_(False)
        print("trained",name,flush=True)
    # Stage 3 of CDDM: refit only its receiver-side decoder, retaining the common transmitter.
    decoder = copy.deepcopy(codec).eval()
    decoder.decoder.requires_grad_(True)
    optimizer = torch.optim.AdamW(decoder.decoder.parameters(),lr=.00035)
    link = sweep.f.common.get_link()
    for step in range(480):
        index = torch.randint(len(train_images),(48,), device=DEV)
        x = train_images[index]
        with torch.no_grad():
            tx = torch.randint(0,32,(len(x),),device=DEV)
            rx = torch.randint(10,16,(len(x),),device=DEV)
            snr = torch.empty(len(x),device=DEV).uniform_(5,25)
            obs, _ = link.acquire(waveform(codes[index]),tx,rx,snr,60000+step)
            z = denoise_code(models["cddm"],obs.payload,pilot_sigma(link.estimator.raw))
        loss = F.mse_loss(decoder.decode(z),x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save({**{k:v.state_dict() for k,v in models.items()}, "decoder":decoder.decoder.state_dict()},WEIGHTS)
    print("saved",WEIGHTS,flush=True)


if __name__ == "__main__":
    train()
