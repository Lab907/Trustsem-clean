"""Shared denoiser with separate semantic and RF outputs on selected complex bands."""
import json
import torch
from torch import nn
import torch.nn.functional as F
from radio import DEV,P,OUT,inverse
from paper_kernels import get_beta_schedule,timestep_embedding


class Bands:
    def __init__(self):
        study=json.loads((OUT/'band_study.json').read_text())
        self.pick=[r['selected'] for r in study['discovery']]
        self.stable=[r['stable'] for r in study['discovery']]

    def gather(self,c,groups):
        return torch.cat([c[:,b,ids].flatten(1,2) for b,ids in enumerate(groups)],1)

    def put(self,c,residual):
        out=c.clone()
        for b,ids in enumerate(self.pick):
            out[:,b,ids]=c[:,b,ids]+residual[:,6*b:6*b+6].reshape(-1,3,2,32)
        return out

    def cap(self,c,delta):
        bands=self.gather(c,self.pick).reshape(-1,6,2,32)
        residual=delta.reshape_as(bands)
        norm=lambda x:x.square().mean((2,3),keepdim=True).clamp_min(1e-12).sqrt()
        return (residual*(P['cap_relative_rms']*norm(bands)/norm(residual)).clamp(max=1)).reshape_as(delta)


def features(bands,codec,c,env,support):
    target=bands.gather(c,bands.pick)
    stable=bands.gather(c,bands.stable)
    coarse=F.adaptive_avg_pool2d(codec.decode(inverse(c[:,0])),(4,8)).flatten(2)*2-1
    context=bands.gather(support,bands.pick).mean(0,keepdim=True).expand_as(target)
    return target,stable,coarse,context,env[:,:,None].expand(-1,-1,32)


def condition(f,mode):
    target,stable,coarse,context,env=f
    def use(x,active):return x if active else torch.zeros_like(x)
    return torch.cat((target,use(stable,mode in ('stable','full')),use(coarse,mode in ('semantic','full')),
                      use(context,mode in ('support','full')),use(env[:,:1],mode in ('snr','full')),
                      use(env[:,1:],mode in ('drift','full'))),1)


class Generator(nn.Module):
    def __init__(self,family):
        super().__init__()
        self.family=family
        self.project=nn.Conv1d(12+38,64,3,padding=1)
        self.time=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,64))
        self.blocks=nn.ModuleList(nn.Sequential(nn.GroupNorm(8,64),nn.SiLU(),nn.Conv1d(64,64,3,padding=d,dilation=d),
                                   nn.GroupNorm(8,64),nn.SiLU(),nn.Conv1d(64,64,1)) for d in (1,2))
        self.heads=nn.ModuleList(nn.Conv1d(64,12 if family=='gaussian' else 6,1) for _ in range(2))
        # A short schedule must still approach unit noise at its terminal time.
        beta=get_beta_schedule('linear',beta_start=.0005,beta_end=.18,num_diffusion_timesteps=P['diffusion_T'])
        self.register_buffer('alpha',torch.tensor((1-beta).cumprod(),dtype=torch.float32))
        self.register_buffer('scale',torch.ones(1,12,1))

    def forward(self,state,t,cond):
        h=self.project(torch.cat((state,cond),1))+self.time(timestep_embedding(t,24))[:,:,None]
        for layer in self.blocks:
            h=h+layer(h)
        a,b=(head(h) for head in self.heads)
        if self.family=='gaussian':
            return torch.cat((a[:,:6],b[:,:6]),1),torch.cat((a[:,6:],b[:,6:]),1).clamp(-4,2)
        return torch.cat((a,b),1)

    def predict_training(self,truth,cond,t,noise):
        if self.family=='diffusion':
            a=self.alpha[t,None,None]
            state=a.sqrt()*truth+(1-a).sqrt()*noise
            velocity=self(state,t,cond)
            target=a.sqrt()*noise-(1-a).sqrt()*truth
            return F.mse_loss(velocity,target),a.sqrt()*state-(1-a).sqrt()*velocity
        result=self(torch.zeros_like(noise),torch.zeros_like(t),cond)
        if self.family=='gaussian':
            mean,ls=result
            return (.5*((truth-mean)*(-ls).exp()).square()+ls).mean(),mean
        return F.mse_loss(result,truth),result

    def read(self,cond,initial):
        t=torch.zeros(len(initial),device=DEV,dtype=torch.long)
        if self.family=='gaussian':
            mean,ls=self(torch.zeros_like(initial),t,cond)
            return (mean+initial*ls.exp())*self.scale
        if self.family=='mean':
            return self(torch.zeros_like(initial),t,cond)*self.scale
        state=initial
        schedule=torch.linspace(len(self.alpha)-1,0,P['reverse_steps']).round().long().tolist()
        for i,step in enumerate(schedule):
            a=self.alpha[step]
            v=self(state,t+step,cond)
            clean=a.sqrt()*state-(1-a).sqrt()*v
            if i+1<len(schedule):
                eps=(1-a).sqrt()*state+a.sqrt()*v
                nxt=self.alpha[schedule[i+1]]
                state=nxt.sqrt()*clean+(1-nxt).sqrt()*eps
        return clean*self.scale


def guided(bands,codec,c,candidate):
    # GDP gradient of negative measurement MSE, adapted to equalized image payload.
    # The observable measurement is fixed; only the selected semantic bands can move.
    with torch.enable_grad():
        prior=bands.gather(candidate-c,bands.pick).detach()
        x=prior[:,:6].requires_grad_(True)
        def error(v):
            trial=bands.put(c,torch.cat((v,prior[:,6:]),1))
            signal=codec.encode(codec.decode(inverse(trial[:,0])))
            return (signal-inverse(c[:,0])).abs().square().mean(1)
        start=error(x)
        grad=torch.autograd.grad(start.sum(),x)[0]
    with torch.no_grad():
        scale=bands.gather(c,bands.pick)[:,:6].square().mean((1,2),keepdim=True).sqrt()
        unit=grad/grad.square().mean((1,2),keepdim=True).clamp_min(1e-12).sqrt()
        upd=bands.cap(c,torch.cat((x-.05*scale*unit,prior[:,6:]),1))[:,:6]
        kept=torch.where((error(upd)<start)[:,None,None],upd,x)
        out=candidate.clone()
        out[:,0]=bands.put(c,torch.cat((kept,prior[:,6:]),1))[:,0]
        return out

