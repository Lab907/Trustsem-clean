"""Local receiver adapters of Guo et al. and Zhang et al. for the fixed single-frame comparison."""
import argparse
import math

import torch
from torch import nn
from torch.nn import functional as F

from semantic_2025 import decode_model, evaluate, gaussian, paired, simulator_transmitter
from train import DEV, HERE, NoisePredictor, PilotFrontend, iq, latent, sweep, training_bank, waveform


OUT = HERE/"semantic_guidance"
NAMES = ("Guo", "SGD-JSCC")
DOMAINS = ("payload", "preamble")
OPTIONS = {"Guo": ("4x1","8x1","16x1","8x2"),
           "SGD-JSCC": ("4-edge","8-edge","16-edge","4-plain","8-plain","16-plain")}
FREQ = (-3.,3.)


def variance(t):
    lo,hi = FREQ
    low,high = (1/(1+math.exp(-v)) for v in FREQ)
    return (((lo+(hi-lo)*t).sigmoid()-low)/(high-low)).clamp(0,1)


def inverse_variance(b):
    lo,hi = FREQ
    low,high = (1/(1+math.exp(-v)) for v in FREQ)
    return (torch.logit(low+b*(high-low))-lo)/(hi-lo)


class DiTBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width,elementwise_affine=False)
        self.attention=nn.MultiheadAttention(width,4,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.condition=nn.Linear(width,width*4)

    def forward(self,x,time):
        sa,ba,sb,bb=self.condition(time).chunk(4,dim=-1)
        h=self.norm(x)*(1+sa)+ba
        x=x+self.attention(h,h,h,need_weights=False)[0]
        return x+self.mlp(self.norm(x)*(1+sb)+bb)


class GuidedDiT(nn.Module):
    def __init__(self):
        super().__init__()
        width=64
        self.patch=nn.Conv2d(8,width,2,stride=2)
        self.pos=nn.Parameter(torch.randn(1,16,width)*.015)
        self.guide=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,width,2,stride=2))
        self.level=nn.Sequential(nn.Linear(1,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList([DiTBlock(width) for _ in range(3)])
        self.out=nn.ConvTranspose2d(width,8,2,stride=2)

    def forward(self,x,b,guide):
        h=(self.patch(x)+self.guide(guide)).flatten(2).transpose(1,2)+self.pos
        time=self.level(b.reshape(-1,1,1))
        for block in self.blocks:
            h=block(h,time)
        correction=self.out(h.transpose(1,2).reshape(len(x),-1,4,4))
        # Parameterize a clean-latent predictor with a finite identity limit at zero noise.
        return x*(1-b).sqrt()+b.sqrt()*correction


class GaussianAdapter(nn.Module):
    def __init__(self,output_channels):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(9,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),
                               nn.SiLU(),nn.Conv2d(64,2*output_channels,3,padding=1))

    def forward(self,x,level,base):
        mean,log_scale=self.net(torch.cat((x,level.log().expand(-1,1,8,8)),1)).chunk(2,1)
        return base+mean, level*log_scale.clamp(-3,2).exp()


class Models(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder=decode_model()
        self.transform=nn.ModuleDict({d:GuidedDiT() for d in DOMAINS})
        self.gaussian=nn.ModuleDict({d:GaussianAdapter(c) for d,c in zip(DOMAINS,(64,8))})
        self.prior=nn.ModuleDict({d:NoisePredictor(c) for d,c in zip(DOMAINS,(64,8))})
        self.register_buffer("center",torch.zeros(1,64,1,1))
        self.register_buffer("scale",torch.ones(1,64,1,1))
        self.register_buffer("rf_scale",torch.tensor(1.))

    def expanded(self,d,x):
        if d=="preamble":
            return x
        return (self.decoder.body[:2](x)-self.center)/self.scale

    def edge(self,d,x):
        if d=="payload":
            y=self.decoder(waveform(x)).mean(1,keepdim=True)
            dx=F.pad(y[:,:,:,1:]-y[:,:,:,:-1],(0,1,0,0))
            dy=F.pad(y[:,:,1:,:]-y[:,:,:-1,:],(0,0,0,1))
            edge=F.avg_pool2d((dx.square()+dy.square()+1e-10).sqrt(),4)
        else:
            z=waveform(x)
            edge=(z-z.roll(1,dims=1)).abs().reshape(-1,4,8,8).mean(1,keepdim=True)
        return edge/edge.square().mean((2,3),keepdim=True).sqrt().clamp_min(1e-5)


def fit(tx):
    _,codes,(idx,eq,level,pre,high,*_)=training_bank(tx)
    model=Models().to(DEV)
    tr=torch.where(idx<4500)[0]
    with torch.no_grad():
        model.rf_scale.copy_(high[tr].square().mean().sqrt())
        ref=model.decoder.body[:2](latent(codes[:4500]))
        model.center.copy_(ref.mean((0,2,3),keepdim=True))
        model.scale.copy_(ref.std((0,2,3),keepdim=True).clamp_min(.02))
        z=latent(codes)
        eq=latent(eq)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0008)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3800,eta_min=.00005)
    for step in range(1,3801):
        j=tr[torch.randint(len(tr),(40,),device=DEV)]
        batch=dict(payload=(z[idx[j]],eq[j],level[j]),
                   preamble=(high[j]/model.rf_scale,pre[j]/model.rf_scale,level[j]/(math.sqrt(2)*model.rf_scale)))
        loss=0.
        for d,(clean,measured,s) in batch.items():
            s=s.clamp(.012,6)
            target=model.expanded(d,clean)
            base=model.expanded(d,measured)
            mu,sd=model.gaussian[d](measured,s,base)
            sample=mu+sd*torch.randn_like(sd)
            reference=target+s*torch.randn_like(target)
            kl=((sd.log()-s.log())+(s.square()+(mu-target).square())/(2*sd.square())-.5).mean()
            standard=.5*(mu.square()+sd.square()-1-2*sd.log()).mean()
            loss=loss+F.mse_loss(sample,reference)+.1*kl+.001*standard
            noise=torch.randn_like(target)
            sig=torch.empty_like(s).uniform_(math.log(.01),math.log(8)).exp()
            loss=loss+F.mse_loss(model.prior[d](target+sig*noise,sig),noise)
            b=variance(torch.rand_like(s)).clamp(.0001,.998)
            state=(1-b).sqrt()*clean+b.sqrt()*torch.randn_like(clean)
            guidance=model.edge(d,measured)
            keep=(torch.rand_like(s)>.2)
            loss=loss+F.mse_loss(model.transform[d](state,b,guidance*keep),clean)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        sched.step()
        if step%950==0:
            print("Fit",step,round(loss.item(),5),flush=True)
    torch.save(model.state_dict(),OUT/"weights.pt")


def guo(model,d,x,s,steps,draws,seed):
    mu,sd=model.gaussian[d](x,s,model.expanded(d,x))
    t=sd.square().mean((1,2,3),keepdim=True).sqrt().clamp(.012,8)
    answers=[]
    for draw in range(draws):
        rng=torch.Generator(device=DEV).manual_seed(seed+65537*draw)
        state=mu+sd*gaussian(mu,rng)
        for i in range(steps,0,-1):
            noise=model.prior[d](state,t*(i/steps))
            state=state-t/steps*noise
        answers.append(state)
    expanded=torch.stack(answers).mean(0)
    if d=="payload":
        return model.decoder.body[2:](expanded*model.scale+model.center)
    return expanded


def zhang(model,d,x,s,steps,with_edge):
    b0=s.square()/(1+s.square())
    start=inverse_variance(b0)
    state=x*(1-b0).sqrt()
    edge=model.edge(d,x)
    if not with_edge:
        edge=torch.zeros_like(edge)
    for i in range(steps,0,-1):
        b=variance(start*(i/steps)).clamp_min(1e-9)
        u=variance(start*((i-1)/steps)) if i>1 else torch.zeros_like(b)
        clean=model.transform[d](state,b,edge)
        ratio=(u/b).sqrt()
        state=ratio*state+((1-u).sqrt()-ratio*(1-b).sqrt())*clean
    return model.decoder(waveform(state)) if d=="payload" else state


class Receivers:
    def __init__(self,pilot):
        self.front=PilotFrontend(pilot)
        self.model=Models().to(DEV)
        self.model.load_state_dict(torch.load(OUT/"weights.pt",map_location=DEV,weights_only=True))
        self.model.eval().requires_grad_(False)

    def run(self,enrollment,observation,seed,choices):
        pre,y,level=observation
        eq=self.front.equalize(y[:160],self.front.channel(pre[:160]),level[:160])
        samples=dict(payload=latent(eq),preamble=iq(torch.cat((enrollment[0],pre)),self.front)/self.model.rf_scale)
        levels=dict(payload=level[:160],preamble=torch.cat((enrollment[2],level))/(math.sqrt(2)*self.model.rf_scale))
        images,ranks={},{}
        for name in NAMES:
            for d in DOMAINS:
                options=OPTIONS[name] if choices is None else (choices[name][d],)
                for option in options:
                    s=levels[d].clamp(.012,6)
                    if name=="Guo":
                        steps,draws=map(int,option.split("x"))
                        result=guo(self.model,d,samples[d],s,steps,draws,seed+int(d=="preamble"))
                    else:
                        steps,guide=option.split("-")
                        result=zhang(self.model,d,samples[d],s,int(steps),guide=="edge")
                    if d=="payload":
                        images[name,option]=result
                    else:
                        feat=result.flatten(1)
                        for metric,matrix in paired.match(feat[:25],feat[25:]).items():
                            ranks[name,option,metric]=matrix
        return images,ranks


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-only",action="store_true")
    args=parser.parse_args()
    sweep.e.seed(41219)
    OUT.mkdir(exist_ok=True)
    tx=simulator_transmitter()
    if not args.evaluate_only:
        fit(tx)
    evaluate(tx,Receivers,NAMES,OUT)
