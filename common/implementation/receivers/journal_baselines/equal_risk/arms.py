"""Independent baseline receivers. Inputs are raw I/Q, public TX encoder and enrollment."""
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "rf_baseline"))
sys.path.insert(0, str(BASE))
from deepcrf import DeepCRF, score_fused
from semantic import NoisePredictor, denoise_code, guided_image, latent, pilot_sigma, waveform


class ImageDecoder(nn.Module):
    """Common independent baseline decoder, trained from random initialization."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(8,64,3,padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(64,48,3,padding=1),nn.GELU(),
            nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(48,32,3,padding=1),nn.GELU(),
            nn.Conv2d(32,3,5,padding=2),nn.Sigmoid())

    def forward(self, code):
        return self.body(latent(code))


class PilotFrontend:
    def __init__(self, pilot):
        self.pilot = pilot
        self.reference = torch.fft.fft(pilot)
        indices = torch.arange(1,len(pilot),device=pilot.device)
        tones = torch.stack([g[self.reference[g].abs().argmax()] for g in indices.tensor_split(52)])
        self.tones = tones[torch.argsort((tones + 128) % 256)]
        lags = torch.arange(-8,9,device=pilot.device)
        self.basis = torch.exp(-2j * torch.pi * torch.arange(256,device=pilot.device)[:,None]*lags/256)
        self.fit = torch.linalg.pinv(self.basis[self.tones])

    def observations(self, raw):
        first,second,payload = raw
        a,b = ((v*self.pilot.conj()).mean(1) for v in (first,second))
        angle = (b*a.conj()).angle()
        gain = torch.polar((a.abs()+b.abs()).clamp_min(.1)/2,a.angle())
        pre = (first + second*torch.exp(-1j*angle)[:,None])/(2*gain[:,None])
        y = payload/(gain*torch.exp(2j*angle))[:,None]
        return pre, y, pilot_sigma(raw)

    def tones_of(self, pre):
        return torch.fft.fft(pre)[:,self.tones]/self.reference[self.tones]

    def channel(self, pre):
        return (self.tones_of(pre) @ self.fit.T) @ self.basis.T

    def equalize(self, y, channel, sigma):
        equalizer = channel.conj()/(channel.abs().square()+sigma.flatten()[:,None].square()).clamp_min(1e-6)
        return torch.fft.ifft(torch.fft.fft(y)*equalizer)


def propagate(code, channel):
    return torch.fft.ifft(torch.fft.fft(code)*channel)


class IndependentArms:
    def __init__(self, pilot, tx_encode):
        device = pilot.device
        self.front = PilotFrontend(pilot)
        self.encode = tx_encode
        self.decode = ImageDecoder().to(device)
        self.decode.load_state_dict(torch.load(HERE/"decoder.pt",map_location=device,weights_only=True))
        prior = torch.load(BASE/"semantic_weights.pt",map_location=device,weights_only=True)
        self.cddm,self.hifi,self.rf_prior = [NoisePredictor(c).to(device) for c in (8,3,8)]
        self.cddm.load_state_dict(prior["cddm"])
        self.hifi.load_state_dict(prior["prior"])
        rf = torch.load(BASE/"dual_active/rf_prior.pt",map_location=device,weights_only=True)
        self.rf_prior.load_state_dict(rf["state"])
        self.rf_scale = rf["scale"]
        self.reader = DeepCRF().to(device)
        self.reader.load_state_dict(torch.load(BASE/"rf_baseline/deepcrf.pt",map_location=device,weights_only=True))
        for module in (self.decode,self.cddm,self.hifi,self.rf_prior,self.reader):
            module.eval().requires_grad_(False)

    def images(self, received, seed):
        pre,y,sigma = received
        channel = self.front.channel(pre)
        basic = self.decode(self.front.equalize(y,channel,sigma))
        generator = torch.Generator(device=y.device).manual_seed(seed)
        return dict(deep=basic,cddm=self.decode(denoise_code(self.cddm,y,sigma)),
                    hifi=guided_image(self.hifi,self,propagate,y,channel,sigma,basic,generator,.20,1.))

    def rf_tones(self, pre, sigma, method, seed):
        front = self.front
        if method == "deep":
            return front.tones_of(pre)
        state = latent(pre-front.pilot)/self.rf_scale
        level = sigma/(math.sqrt(2)*self.rf_scale)
        if method == "cddm":
            residual = denoise_code(self.rf_prior,(pre-front.pilot)/self.rf_scale,level)
            return front.tones_of(front.pilot + residual*self.rf_scale)
        generator = torch.Generator(device=pre.device).manual_seed(seed)
        def noise():
            return torch.randn(state.shape,device=state.device,generator=generator)
        observed = state
        level = .35*level
        state = observed + level*noise()
        anchor = self.reader(front.tones_of(pre)).detach()
        for i in range(8,0,-1):
            s = level*i/8
            with torch.enable_grad():
                noisy = state.detach().requires_grad_(True)
                clean = noisy - s*self.rf_prior(noisy,s)
                features = self.reader(front.tones_of(front.pilot+waveform(clean*self.rf_scale)))
                loss = (clean-observed).square().mean((1,2,3)) + 1-F.cosine_similarity(features,anchor)
                grad = torch.autograd.grad(loss.sum(),noisy)[0]
            ratio = ((i-1)/i)**2
            state = clean.detach()+ratio*(noisy.detach()-clean.detach())
            if i>1:
                state = state + level*((i-1)/8)*math.sqrt(1-ratio)*noise()
            norm = grad.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-8)
            state = state - (s/8)*grad/norm
        return front.tones_of(front.pilot + waveform(state*self.rf_scale))

    def scores(self, support, query, seed):
        result = {}
        for method in ("deep","cddm","hifi"):
            bank = self.rf_tones(support[0],support[2],method,seed)
            q = self.rf_tones(query[0],query[2],method,seed+1)
            result[method] = score_fused(self.reader,bank.reshape(5,5,52),q[:,None,:])
        return result
