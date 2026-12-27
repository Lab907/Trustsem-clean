"""Diffusion-based RF matching and the DeepCRF image-quality predictor."""
import math
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/"equal_risk"))
from arms import ImageDecoder, PilotFrontend
from deepcrf import DeepCRF
from semantic import NoisePredictor, denoise_code, latent, waveform


class DirectDiffusionRF:
    """The diffusion output is scored in complex sample space; there is no ID encoder."""
    def __init__(self,pilot):
        self.pilot = pilot
        artifact = torch.load(BASE/"dual_active/rf_prior.pt",map_location=pilot.device,weights_only=True)
        self.scale = artifact["scale"]
        self.prior = NoisePredictor(8).to(pilot.device).eval().requires_grad_(False)
        self.prior.load_state_dict(artifact["state"])

    def restore(self,method,pre,sigma,seed):
        received = (pre-self.pilot)/self.scale
        sigma = sigma/(math.sqrt(2)*self.scale)
        if method=="cddm":
            return denoise_code(self.prior,received,sigma)*self.scale
        if method!="hifi":
            raise ValueError(method)
        observed = latent(received)
        level = .35*sigma
        rng = torch.Generator(device=pre.device).manual_seed(seed)
        def random():
            return torch.randn(observed.shape,device=pre.device,generator=rng)
        # Observation agreement and confirmation in the method's own denoised coordinates.
        def confirmation(x):
            return x-level*self.prior(x,level)
        observed_clean = confirmation(observed).detach()
        state = observed + level*random()
        for i in range(8,0,-1):
            s = level*i/8
            with torch.enable_grad():
                noisy = state.detach().requires_grad_(True)
                clean = noisy-s*self.prior(noisy,s)
                data_error = (clean-observed).square().mean((1,2,3))
                confirmation_error = (confirmation(clean)-observed_clean).square().mean((1,2,3))
                grad = torch.autograd.grad((data_error+confirmation_error).sum(),noisy)[0]
            ratio = ((i-1)/i)**2
            state = clean.detach()+ratio*(noisy.detach()-clean.detach())
            if i>1:
                state = state + (level*(i-1)/8)*math.sqrt(1-ratio)*random()
            state = state - (s/8)*grad/grad.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-8)
        return waveform(state)*self.scale

    def scores(self,method,support,query,seed):
        support_wave = self.restore(method,support[0],support[2],seed)
        query_wave = self.restore(method,query[0],query[2],seed+1)
        def unit(wave):
            return F.normalize(torch.view_as_real(wave).flatten(1),dim=1)
        return (unit(query_wave) @ unit(support_wave).T).reshape(len(query_wave),5,5).mean(2)


def quality_input(front,pre,y):
    # Six views of ONE received frame. The payload is padded cyclically by four samples.
    iq = y / y.abs().square().mean(1,keepdim=True).sqrt().clamp_min(1e-6)
    windows = torch.cat((iq,iq[:,:4]),1).reshape(-1,5,52)
    # A constant real offset stabilizes the native DeepCRF mean normalization on zero-mean data.
    return torch.cat((front.tones_of(pre)[:,None],2+windows),1)


class QualityDeepCRF(nn.Module):
    def __init__(self,device):
        super().__init__()
        self.backbone = DeepCRF()
        self.backbone.load_state_dict(torch.load(BASE/"rf_baseline/deepcrf.pt",map_location="cpu",weights_only=True))
        self.backbone.project = nn.Identity()
        self.quality = nn.Linear(6*52,1)
        self.to(device)

    def forward(self,received):
        encoded = self.backbone(received.reshape(-1,52)).reshape(len(received),-1)
        return self.quality(encoded).flatten()
