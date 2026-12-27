"""Conditional diffusion on the historical target bands, with a matched Gaussian comparator."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from generators import Bands,Generator
from radio import inverse
from .pwc_gate import ChannelGatingNet

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'route.json').read_text(encoding='utf8'))
OUT=HERE/'results'


class RouteBands(Bands):
    def __init__(self,study):
        self.pick=[b['target'] for b in study]
        self.stable=[b['reference'] for b in study]

    def references(self,c):
        parts=[]
        for branch,ids in enumerate(self.stable):
            block=c.new_zeros(len(c),4,c.shape[-1])
            if ids:
                obs=c[:,branch,ids].flatten(1,2)
                block[:,:obs.shape[1]]=obs
            parts.append(block)
        return torch.cat(parts,dim=1)


@torch.no_grad()
def features(obs,real_support,bands,codec):
    c=obs.bands
    received=bands.gather(c,bands.pick)
    coarse=codec.decode(inverse(c[:,0]))
    # Preserve coarse spatial structure of THIS packet without using the target image.
    rgb=F.adaptive_avg_pool2d(coarse,(4,8)).flatten(2)*2-1
    support=real_support[:,1,bands.pick[1]].flatten(1,2).mean(0,keepdim=True).expand(len(c),-1,-1)
    return received, bands.references(c), support, rgb, obs.taps, obs.noise


class ConditionalReceiver(Generator):
    def __init__(self,family):
        super().__init__(family)
        self.channel_gate=ChannelGatingNet(n_channels=2)
        # Local 12, references 8, support 6, coarse image 3, complex FIR 14,
        # learned flat/selective mixture 2, measured log noise power 1.
        self.project=nn.Conv1d(12+12+8+6+3+14+2+1,64,3,padding=1)

    def context(self,inputs,mode):
        if mode not in CFG['modes']:
            raise ValueError('Unknown condition '+mode)
        local,stable,support,rgb,taps,noise=inputs
        n,_,length=local.shape
        use_context=mode in ('context','full')
        channel=local.new_zeros(n,16,length)
        if mode in ('channel','full'):
            # Sparse time response and its FFT feed the released time/frequency gate.
            impulse=taps.new_zeros(n,length)
            impulse[:,[v%length for v in CFG['taps']]]=taps
            freq=torch.fft.fft(impulse)
            iq=lambda x:torch.stack((x.real,x.imag),dim=1)
            w=self.channel_gate(iq(impulse),iq(freq))
            flat=taps[:,CFG['taps'].index(0),None]
            mixture=w[:,0,None]*flat+w[:,1,None]*freq
            channel=torch.cat((torch.view_as_real(taps).flatten(1)[:,:,None].expand(-1,-1,length),iq(mixture)),dim=1)
        noise_condition=local.new_zeros(n,1,length)
        if mode in ('noise','full'):
            noise_condition=noise.clamp_min(1e-12).log10()[:,None,None].expand(-1,-1,length)
        def active(x,flag):return x if flag else torch.zeros_like(x)
        return torch.cat((local,active(stable,use_context or mode=='stable'),
                          active(support,use_context or mode=='support'),active(rgb,use_context or mode=='content'),
                          channel,noise_condition),dim=1)


def observation_guide(candidate,obs,estimator,bands,codec):
    # The comparison target is always the measured equalized payload.
    original=bands.gather(candidate-obs.bands,bands.pick).detach()
    with torch.enable_grad():
        x=original[:,:6].clone().requires_grad_(True)
        def error(v):
            c=bands.put(obs.bands,torch.cat((v,original[:,6:]),1))
            predicted=codec.encode(codec.decode(inverse(c[:,0])))
            return (estimator.forward_channel(predicted,obs.taps)-obs.payload).abs().square().mean(1)
        before=error(x)
        grad=torch.autograd.grad(before.sum(),x)[0]
    with torch.no_grad():
        size=bands.gather(obs.bands,bands.pick)[:,:6].square().mean((1,2),keepdim=True).sqrt()
        direction=grad/grad.square().mean((1,2),keepdim=True).clamp_min(1e-12).sqrt()
        trial=bands.cap(obs.bands,torch.cat((x-.05*size*direction,original[:,6:]),1))[:,:6]
        after=error(trial)
        accept=after<before
        kept=torch.where(accept[:,None,None],trial,x)
        c=candidate.clone()
        c[:,0]=bands.put(obs.bands,torch.cat((kept,original[:,6:]),1))[:,0]
        return c,accept

