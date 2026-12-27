"""Train compact journal-method adaptations on historical data for the 8 dB release."""
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE / "equal_risk"), str(BASE.parent)]
from arms import ImageDecoder, PilotFrontend
from semantic import DEV, NoisePredictor, latent, sweep, waveform
from snr_operating_point.release_8db import load_selected

SNRS = (0, 2, 4, 5, 6.7, 7.9, 8, 8.5, 10, 12, 15, 20, 25)


class AdaptiveStep(nn.Module):
    """Local noise-adaptive feature mask and a single noise-matched diffusion update."""
    def __init__(self):
        super().__init__()
        self.mask = nn.Sequential(nn.Conv2d(9, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 8, 1), nn.Sigmoid())
        self.epsilon = NoisePredictor(8)

    def forward(self, x, level):
        level = level.clamp(.01, 4)
        mask = self.mask(torch.cat((x, level.log().expand(-1, 1, 8, 8)), dim=1))
        return x - level * self.epsilon(x * (1 + mask), level)


class EnvelopeDDPM(nn.Module):
    """MSCBAM-style feature DDPM on receiver-normalized, noninvertible log envelopes."""
    def __init__(self):
        super().__init__()
        width = 36
        self.scales = nn.ModuleList([nn.Conv1d(1, 12, k, padding=k//2) for k in (3, 5, 9)])
        self.time = nn.Embedding(32, width)
        self.channel = nn.Sequential(nn.Linear(width, 12), nn.SiLU(), nn.Linear(12, width))
        self.spatial = nn.Conv1d(2, 1, 7, padding=3)
        self.out = nn.Sequential(nn.Conv1d(width, width, 3, padding=1),
                                 nn.GroupNorm(6, width), nn.SiLU(), nn.Conv1d(width, 1, 1))
        cos2 = ((torch.linspace(0, 1, 33)+.008)/1.008 * math.pi/2).cos().square()
        self.register_buffer("alpha", (cos2[1:]/cos2[0]).clamp_min(.0001))

    def forward(self, x, t):
        h = F.silu(torch.cat([c(x[:, None]) for c in self.scales], 1) + self.time(t)[:, :, None])
        h = h * (self.channel(h.mean(-1)) + self.channel(h.amax(-1))).sigmoid()[:, :, None]
        h = h * self.spatial(torch.stack((h.mean(1), h.amax(1)), 1)).sigmoid()
        return self.out(h)[:, 0]

    @torch.no_grad()
    def draw(self, n, rng):
        x = torch.randn(n, 52, device=DEV, generator=rng)
        for t in reversed(range(32)):
            a, prev = self.alpha[t], self.alpha[t-1] if t else self.alpha.new_tensor(1.)
            eps = self(x, torch.full((n,), t, device=DEV, dtype=torch.long))
            clean = ((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-5, 5)
            x = prev.sqrt()*clean + (1-prev).sqrt()*eps
        return x


def envelope(front, pre):
    logamp = front.tones_of(pre).abs().clamp_min(1e-5).log()
    return logamp - logamp.mean(-1, keepdim=True)


def iq(pre, front):
    return latent(pre - front.pilot)


@torch.no_grad()
def training_bank(net):
    images = sweep.e.images()[0][:5000]
    z = torch.cat([net.codec.encode(x) for x in images.split(128)])
    link = sweep.f.common.get_link()
    front = PilotFrontend(link.pilot)
    parts = []
    for repeat in range(5):
        for i, code in enumerate(z.split(128)):
            n = len(code)
            tx = torch.randint(0, 32, (n,), device=DEV)
            rx = torch.randint(10, 16, (n,), device=DEV)
            snr = torch.empty(n, device=DEV).uniform_(0, 25)
            nonce = 830000 + repeat * 100 + i
            link.acquire(code, tx, rx, torch.full_like(snr, 50), nonce)
            high = front.observations(link.estimator.raw)[0]
            link.acquire(code, tx, rx, snr, nonce)
            pre, y, level = front.observations(link.estimator.raw)
            eq = front.equalize(y, front.channel(pre), level)
            parts.append((torch.arange(n,device=DEV)+128*i, eq, level, iq(pre,front),
                          iq(high,front), envelope(front,pre), tx, rx))
    return images, z, [torch.cat(items) for items in zip(*parts)]


def prior_loss(model, data):
    sigma = torch.empty(len(data),1,1,1, device=DEV).uniform_(math.log(.01),math.log(5.)).exp()
    noise = torch.randn_like(data)
    return F.mse_loss(model(data+sigma*noise,sigma), noise)


def train():
    sweep.e.seed(40817)
    torch.set_num_threads(2)
    net = load_selected(1701)
    images, codes, (idx, eq, level, pilot, clean_pilot, env, tx, rx) = training_bank(net)
    tr = torch.where(idx < 4500)[0]
    val = torch.where(idx >= 4500)[0][::5]
    pscale = clean_pilot[tr].square().mean().sqrt()
    groups = (rx-10)*32+tx
    mu = torch.stack([env[tr[groups[tr]==k]].mean(0) for k in range(192)])
    centered = env - mu[groups]
    scale = centered[tr].std(0).clamp_min(.01)
    variations = centered / scale
    models = nn.ModuleDict(dict(decoder=ImageDecoder(), cad=AdaptiveStep(), cad_rf=AdaptiveStep(),
                                rgb_prior=NoisePredictor(3), rf_prior=NoisePredictor(8),
                                aug=EnvelopeDDPM())).to(DEV)
    opt = torch.optim.AdamW(models.parameters(),lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3800, eta_min=.00008)
    trace=[]
    for step in range(1,3801):
        j = tr[torch.randint(len(tr),(48,),device=DEV)]
        target = images[idx[j]]
        z = latent(eq[j])
        den = models["cad"](z, level[j])
        signal = models["cad_rf"](pilot[j]/pscale,level[j]/pscale)
        # Give both the plain full-payload decoder and one-step arm direct supervision.
        predicted = models["decoder"](torch.cat((eq[j],waveform(den))))
        rgb_loss = F.mse_loss(predicted,torch.cat((target,target)))
        ddpm = models["aug"]
        t = torch.randint(32,(len(j),),device=DEV)
        eps = torch.randn_like(env[j])
        a = ddpm.alpha[t,None]
        pred = ddpm(a.sqrt()*variations[j] + (1-a).sqrt()*eps,t)
        aug_loss = F.mse_loss(pred,eps)
        if step>1900:
            aug_loss += .05*F.l1_loss(torch.fft.rfft(pred,norm="ortho").abs(),torch.fft.rfft(eps,norm="ortho").abs())
        loss = (rgb_loss*10 + F.mse_loss(den,latent(codes[idx[j]])) +
                F.mse_loss(signal, clean_pilot[j]/pscale) + aug_loss +
                prior_loss(models["rgb_prior"],target*2-1) +
                prior_loss(models["rf_prior"],clean_pilot[j]/pscale))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step%500==0 or step==3800:
            with torch.no_grad():
                err = torch.cat([(models["decoder"](eq[k])-images[idx[k]]).square().mean((1,2,3))
                                 for k in val.split(64)]).mean()
            trace.append(dict(step=step, validation_mse=float(err),loss=float(loss.detach())))
            print(trace[-1],flush=True)
    torch.save(dict(weights=models.state_dict(), scale=scale, pilot_scale=pscale), HERE/"weights.pt")
    (HERE/"fit.json").write_text(json.dumps(dict(steps=3800,seed=40817,train_images=4500,
                                                validation_images=500,trace=trace),indent=2))


if __name__ == "__main__":
    train()
