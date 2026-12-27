"""Local 256-complex-sample adaptation of Yin et al., IEEE WCNC 2025."""
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/"equal_risk"))
from arms import PilotFrontend
from semantic import DEV, sweep


def pack(z):
    return torch.view_as_real(z.contiguous()).reshape(len(z),32,16)


def unpack(x):
    return torch.view_as_complex(x.contiguous().reshape(len(x),256,2))


def transformer(width):
    return nn.TransformerEncoderLayer(width,4,2*width,dropout=0.,activation="gelu",batch_first=True)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(16,48)
        self.position = nn.Parameter(torch.randn(32,48)*.03)
        self.time = nn.Sequential(nn.Linear(32,96),nn.SiLU(),nn.Linear(96,2*48))
        self.mix = nn.ModuleList([transformer(48),transformer(48)])
        self.cross = nn.MultiheadAttention(48,4,batch_first=True)
        self.output = nn.Linear(48,16)
        self.register_buffer("freq",torch.exp(torch.linspace(0,-math.log(10000),16)))
        self.register_buffer("abar",torch.cumprod(1-torch.linspace(.00001,.0015,1000),dim=0))

    def forward(self,z,t):
        phase = t[:,None] * self.freq
        cond = self.time(torch.cat([phase.sin(),phase.cos()],1)).reshape(-1,2,48)
        x = self.mix[0](self.input(pack(z)) + self.position)
        x = x + self.cross(x,cond,cond,need_weights=False)[0]
        return unpack(self.output(self.mix[1](x)))

    def loss(self,clean):
        t = torch.randint(len(self.abar),(len(clean),),device=clean.device)
        a = self.abar[t,None]
        eps = torch.randn_like(clean)
        noisy = a.sqrt()*clean + (1-a).sqrt()*eps
        return (self(noisy,t)-eps).abs().square().mean()

    @torch.no_grad()
    def restore(self,z,relative_noise):
        # Standardize the per-frame power to the diffusion convention (complex noise has unit power).
        rms = z.abs().square().mean(1,keepdim=True).clamp_min(1e-8).sqrt()
        ratio = relative_noise.flatten().clamp_min(.0001)
        snr_db = -20*ratio.log10()
        grid_db = 10*torch.log10(self.abar/(1-self.abar))
        start = (snr_db[:,None]-grid_db).abs().argmin(1)
        current = z/rms
        for i in range(8,0,-1):
            t = (start*i/8).round().long()
            a = self.abar[t,None]
            eps = self(current,t)
            clean = (current-(1-a).sqrt()*eps)/a.sqrt()
            if i>1:
                prev = self.abar[(start*(i-1)/8).round().long(),None]
                current = prev.sqrt()*clean+(1-prev).sqrt()*eps
        return clean * rms/(1+ratio.square()).sqrt()[:,None]


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(16,32)
        self.pos = nn.Parameter(torch.randn(32,32)*.02)
        self.tokens = nn.Parameter(torch.randn(32,32)*.02)
        self.temporal = transformer(32)
        self.classes = transformer(64)
        self.embedding = nn.Sequential(nn.Flatten(),nn.Linear(2048,64),nn.LayerNorm(64),nn.SiLU())
        self.logits = nn.Linear(64,32)

    def forward(self,z):
        x = self.input(pack(z)) + self.pos
        x = self.temporal(torch.cat([self.tokens.expand(len(z),-1,-1),x],dim=1))
        return self.embedding(self.classes(x.transpose(1,2)))


class RGB(nn.Module):
    def __init__(self,from_fingerprint=False):
        super().__init__()
        self.expand = (nn.Sequential(nn.Linear(64,512),nn.SiLU(),nn.Linear(512,512))
                       if from_fingerprint else nn.Identity())
        self.read = nn.Sequential(nn.Conv2d(8,64,3,padding=1),nn.SiLU(),nn.Upsample(scale_factor=2),
                                  nn.Conv2d(64,48,3,padding=1),nn.SiLU(),nn.Upsample(scale_factor=2),
                                  nn.Conv2d(48,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,5,padding=2),nn.Sigmoid())

    def forward(self,x):
        if x.is_complex():
            x = torch.cat([x.real,x.imag],dim=1)
        return self.read(self.expand(x).reshape(-1,8,8,8))


def match(query,support,metric):
    q = F.normalize(query)
    centers = F.normalize(F.normalize(support).reshape(5,5,-1).mean(1))
    sim = q @ centers.T
    if metric=="cosine":
        return sim
    dist = (1-sim).clamp_min(1e-7)
    return -dist/dist.kthvalue(2,dim=1).values[:,None]
