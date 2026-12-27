"""One simulated transmission: repeated public preamble followed by a learned image payload."""
import hashlib
import json
import os
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
P = json.loads((ROOT / "protocol.json").read_text())
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed(value):
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.set_num_threads(3)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def images():
    archive = Path(os.environ.get("CIFAR100_TAR", Path.home() / "Downloads/cifar-100-python.tar.gz"))
    checksum = hashlib.md5()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != "eb9058c3a382ffc7106e4002c42a8d85":
        raise ValueError("Expected official CIFAR-100 Python archive")
    with tarfile.open(archive) as file:
        def subset(split, n):
            with file.extractfile("cifar-100-python/" + split) as f:
                buf = pickle.load(f, encoding="bytes")[b"data"][:n].copy()
            return torch.from_numpy(buf).reshape(-1,3,32,32).to(DEV).float()/255
        train = subset("train", 6400)
        test = subset("test", 256)
    return train, test


def wave(z, levels=3):
    v = z[:,None,:]
    for _ in range(levels):
        a,b = v[...,::2],v[...,1::2]
        v = torch.stack(((a+b)*2**-.5,(a-b)*2**-.5),2).flatten(1,2)
    return torch.stack((v.real,v.imag),2)


def inverse(c):
    v = torch.complex(c[:,:,0],c[:,:,1])
    while v.shape[1] > 1:
        low,high = v[:,::2],v[:,1::2]
        v = torch.stack(((low+high)*2**-.5,(low-high)*2**-.5),-1).flatten(-2)
    return v[:,0]


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.SiLU(),nn.Conv2d(32,48,3,2,1),
                                     nn.SiLU(),nn.Conv2d(48,8,3,1,1))
        self.decoder = nn.Sequential(nn.Conv2d(8,48,3,1,1),nn.SiLU(),nn.Upsample(scale_factor=2,mode="nearest"),
                                     nn.Conv2d(48,32,3,1,1),nn.SiLU(),nn.Upsample(scale_factor=2,mode="nearest"),
                                     nn.Conv2d(32,3,5,1,2),nn.Sigmoid())

    def encode(self,x):
        v = self.encoder(x).flatten(1)
        z = torch.complex(v[:,:256],v[:,256:])
        return z / z.abs().square().mean(1,keepdim=True).clamp_min(1e-8).sqrt()

    def decode(self,z):
        return self.decoder(torch.cat((z.real,z.imag),1).reshape(-1,8,8,8))


class Link:
    def __init__(self):
        rng = np.random.default_rng(P["base_seed"])
        pilot = np.exp(1j*np.pi/2*rng.integers(0,4,256))
        self.pilot = torch.as_tensor(pilot,device=DEV,dtype=torch.complex64)
        # Fixed population of devices: smooth complex hardware responses, image leakage, PA.
        self.tx = torch.as_tensor(rng.normal(size=(400,12)),device=DEV,dtype=torch.float)
        self.rx = torch.as_tensor(rng.normal(size=(80,12)),device=DEV,dtype=torch.float)
        f = 2*torch.pi*torch.fft.fftfreq(256,device=DEV)
        self.basis = torch.stack([f.cos(),f.sin(),(2*f).cos(),(2*f).sin()],0)
        self.payload_time = 2.

    def hardware(self,z,params,strength):
        mag = .12*strength*(params[:,:4]@self.basis)
        angle = .12*strength*(params[:,4:8]@self.basis)
        resp = torch.polar(mag.clamp(-.8,.8).exp(),angle)
        clean = torch.fft.ifft(torch.fft.fft(z)*resp)
        leak = .075*strength*torch.complex(params[:,8],params[:,9])
        cubic = .035*strength*params[:,10].tanh()
        return clean+leak[:,None]*clean.conj()+cubic[:,None]*clean*clean.abs().square()

    def packet(self,z,tx,rx,snr,nonce):
        rng = torch.Generator(device=DEV).manual_seed(int(nonce))
        def rand(*shape):
            return torch.randn(*shape,device=DEV,generator=rng)
        b=len(z)
        sample = self.hardware(z,self.tx[tx],1.)
        pilot = self.pilot.expand(b,-1)
        sent = self.hardware(pilot,self.tx[tx],1.)
        rxparams=self.rx[rx]
        gain=torch.polar((.10*rand(b)).exp(),.35*rand(b))
        tap=.075*torch.complex(rand(b),rand(b))
        slope=.015*rxparams[:,11]+.018*rand(b)
        def receive(x,t):
            channel=gain[:,None]*(x+tap[:,None]*x.roll(2,dims=-1))
            front=self.hardware(channel,rxparams,.60)*torch.exp(1j*(t*slope))[:,None]
            noise=torch.complex(rand(b,256),rand(b,256))*2**-.5
            std=front.abs().square().mean(1).sqrt()*torch.pow(10.,-snr/20)
            return front+std[:,None]*noise
        p1,p2,y=receive(sent,0),receive(sent,1),receive(sample,self.payload_time)
        def gain_of(p): return (p*pilot.conj()).mean(1)
        first,second=gain_of(p1),gain_of(p2)
        phase=(second*first.conj()).angle()
        amp=(second.abs().clamp_min(.01)/first.abs().clamp_min(.01)).log()
        scale=torch.polar((first.abs()+second.abs()).clamp_min(.1)/2,first.angle())
        aligned=p2*torch.exp(-1j*phase)[:,None]
        rf=(p1+aligned)/(2*scale[:,None])-pilot
        carrier=scale*torch.exp(1j*(self.payload_time*phase))
        sem=y/carrier[:,None]
        noise=(p1-aligned).abs().square().mean(1).clamp_min(1e-8)/2
        signal=((p1+aligned)/2).abs().square().mean(1).clamp_min(1e-8)
        effective=(10*(signal/noise).log10()).clamp(-5,40)/25
        # RF reference keeps transmitter hardware; only historical paired supervision uses it.
        rf_ref=sent/gain_of(sent)[:,None]-pilot
        obs=torch.stack((wave(sem),wave(rf)),1)
        target=torch.stack((wave(z),wave(rf_ref)),1)
        return obs,target,torch.stack((effective,amp,phase),1)

