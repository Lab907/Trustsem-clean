"""Pilot-only effective channel and noise estimation, and the paired simulation adapter."""
from dataclasses import dataclass
import numpy as np
import torch
from radio import DEV, Link, wave


@dataclass
class Received:
    bands: torch.Tensor
    taps: torch.Tensor
    noise: torch.Tensor
    payload: torch.Tensor
    normalized_noise: torch.Tensor = None

    def batch(self,start,end):
        normalized = None if self.normalized_noise is None else self.normalized_noise[start:end]
        return Received(self.bands[start:end], self.taps[start:end], self.noise[start:end], self.payload[start:end], normalized)


class PilotEstimator:
    def __init__(self,pilot,delays):
        self.pilot=pilot
        self.delays=tuple(delays)
        basis=torch.stack([pilot.roll(delay) for delay in delays],dim=1)
        self.inverse_design=torch.linalg.pinv(basis)

    def observe(self,first,second,payload):
        # All three arguments are acquired complex samples from the same transmission.
        gains=[(v*self.pilot.conj()).mean(1) for v in (first,second)]
        angle=(gains[1]*gains[0].conj()).angle()
        gain_abs=(gains[0].abs()+gains[1].abs()).clamp_min(.1)/2
        scale=torch.polar(gain_abs,gains[0].angle())
        aligned=second*torch.exp(-1j*angle)[:,None]
        pilot_mean=(first+aligned)/(2*scale[:,None])
        eq=payload/(scale*torch.exp(2j*angle))[:,None]
        noise=(first-aligned).abs().square().mean(1)/2
        taps=pilot_mean@self.inverse_design.T
        bands=torch.stack((wave(eq),wave(pilot_mean-self.pilot)),dim=1)
        return Received(bands,taps,noise,eq,(noise/gain_abs.square()).clamp_min(1e-8))

    def forward_channel(self,signal,taps):
        return sum(taps[:,i,None]*signal.roll(delay,dims=-1) for i,delay in enumerate(self.delays))


class PhysicalLink(Link):
    """Same underlying legacy channel law, also expose the raw observations to the receiver."""
    def __init__(self,delays):
        super().__init__()
        self.estimator=PilotEstimator(self.pilot,delays)
        rng=np.random.default_rng(126080)
        self.tx=torch.cat((self.tx,self.tx.new_tensor(rng.normal(size=(64,12)))))
        self.rx=torch.cat((self.rx,self.rx.new_tensor(rng.normal(size=(16,12)))))

    def acquire(self,z,tx,rx,snr,nonce):
        rng=torch.Generator(device=DEV).manual_seed(int(nonce))
        b=len(z)
        def rand(*shape):
            return torch.randn(*shape,device=DEV,generator=rng)
        sample=self.hardware(z,self.tx[tx],1.)
        sent=self.hardware(self.pilot.expand(b,-1),self.tx[tx],1.)
        params=self.rx[rx]
        gain=torch.polar((.10*rand(b)).exp(),.35*rand(b))
        tap=.075*torch.complex(rand(b),rand(b))
        slope=.015*params[:,11]+.018*rand(b)
        def receive(x,t):
            channel=gain[:,None]*(x+tap[:,None]*x.roll(2,dims=-1))
            front=self.hardware(channel,params,.60)*torch.exp(1j*(t*slope))[:,None]
            noise=torch.complex(rand(b,256),rand(b,256))*2**-.5
            std=front.abs().square().mean(1).sqrt()*torch.pow(10.,-snr/20)
            return front+std[:,None]*noise
        obs=self.estimator.observe(receive(sent,0),receive(sent,1),receive(sample,self.payload_time))
        # Only the historical supervisor uses the ideal transmitter-specific RF reference.
        reference=sent/(sent*self.pilot.conj()).mean(1)[:,None]-self.pilot
        return obs,torch.stack((wave(z),wave(reference)),dim=1)

