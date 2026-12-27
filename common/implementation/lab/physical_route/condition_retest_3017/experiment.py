"""Paired one-condition training on the frozen 3017 selection. Run from any directory."""
import hashlib
import itertools
import json
import os
import pickle
import sys
import tarfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / 'plan.json').read_text())
roots = [p / 'dual_wavelet_lab' for p in HERE.parents] + list(HERE.parents)
ROOT = next(p for p in roots if (p/'physical_route/band_rule_lock_20261207/results/winning_profile.json').is_file())
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from radio import DEV, P, images, inverse, wave, seed, sha, save_json
from foundation import load_backbones
from physical_route.receiver import PhysicalLink, PilotEstimator
from physical_route.model import CFG, RouteBands, ConditionalReceiver, features, observation_guide
from scoring import lpips_model, quality, identity_scores
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

FULL = os.environ.get('WAVELET_3017_ABLATION_CONTEXT','local') == 'full'
OUT = HERE / ('full_context_results' if FULL else 'results')
LOCK = ROOT / 'physical_route/band_rule_lock_20261207'
PROFILE = json.loads((LOCK/'results/winning_profile.json').read_text())
assert PROFILE['rule'] == PLAN['profile'] and PROFILE['targets'] == [[1,2,4],[1,2,7]]
SUITE = LOCK/'fixed_suite'/PROFILE['selection_sha256'][:12]
POLICY = json.loads((SUITE/'policy.json').read_text())
BANDS = RouteBands([dict(target=t,reference=r) for t,r in zip(PROFILE['targets'],PROFILE['observed_references'])])
ARMS = PLAN['arms'] + (['no_noise','no_stable','no_support','no_rgb'] if FULL else [])
FAMILIES = ['diffusion','gaussian']

class Capture(PilotEstimator):
    def observe(self, first, second, payload):
        self.raw = first,second,payload
        return super().observe(first,second,payload)

def get_link():
    link = PhysicalLink(CFG['taps'])
    link.estimator = Capture(link.pilot, CFG['taps'])
    rng = np.random.default_rng(PLAN['hardware_seed'])
    for name,n in [('tx',740),('rx',168)]:
        arr=getattr(link,name)
        setattr(link,name,torch.cat([arr,arr.new_tensor(rng.normal(size=(n-len(arr),12)))]))
    return link

def segmentation():
    weights=ROOT/'condition_sources_20261206/lraspp_mobilenet_v3_large-d234d4ea.pth'
    if sha(weights)!='d234d4eae9d55d5f76de18b77cf0dc62c66fe5c5482758209d00f950c92bb280':
        raise ValueError('Segmentation weights differ')
    net=lraspp_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=21)
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    return net.to(DEV).eval().requires_grad_(False)

def layout(seg,image):
    result=[]
    for x in image.split(64):
        rgb=F.interpolate(x,(128,128),mode='bilinear',align_corners=False)
        def vec(v): return rgb.new_tensor(v)[None,:,None,None]
        cls=seg((rgb-vec([.485,.456,.406]))/vec([.229,.224,.225]))['out'].argmax(1)
        result.append(F.adaptive_avg_pool2d(F.one_hot(cls,21).permute(0,3,1,2).float(),(4,8)).flatten(2))
    return torch.cat(result)

def transmit_map(link, segmap, tx, rx, snr, nonce):
    # 32 tile labels x five BPSK bits; pad to the normal 256-symbol physical payload.
    shifts=torch.arange(5,device=DEV)
    bits=((segmap[:,:,None]>>shifts)&1).flatten(1)
    frame=F.pad(2*bits.float()-1,(0,96),value=1).to(torch.complex64)
    received=acquire(link,frame,tx,rx,snr,nonce)[0].payload
    decoded=((received[:,:160].real>0).long().view(-1,32,5)<<shifts).sum(2)
    valid=decoded<21
    return (F.one_hot(decoded.clamp_max(20),21)*valid[:,:,None]).permute(0,2,1).float()

def acquire(link,z,tx,rx,snr,nonce):
    return link.acquire(z,tx,torch.full_like(tx,rx),torch.full_like(tx,snr,dtype=torch.float),nonce)

def descriptors(obs,raw,pilot):
    def split(x): return torch.stack([wave(a,4) for a in x],1)
    proc=split([inverse(obs.bands[:,i]) for i in (0,1)])
    before=split([raw[2],(raw[0]+raw[1])/2-pilot])
    z=torch.complex(proc[:,:,:,0],proc[:,:,:,1])
    power=z.abs().square().mean(-1).clamp_min(1e-12)
    pseudo=(z*z).mean(-1)/power
    lag=(z[...,1:]*z[...,:-1].conj()).mean(-1)/power
    rms=lambda a:a.square().sum(-2).mean(-1).sqrt()
    rel=rms(proc-before)/(rms(before)+1e-8)
    return torch.stack((power.log(),z.real.mean(-1)/power.sqrt(),z.imag.mean(-1)/power.sqrt(),
                        pseudo.real,pseudo.imag,lag.real,lag.imag,rel),-1)

@torch.no_grad()
def history(bank,link,codec,rf):
    # Current waveform coordinates; historical receiver sensitivity and task interventions at level four.
    values=[]; repeated=[]; changes=[]
    q=torch.arange(8,device=DEV).repeat_interleave(16)
    tx=q+60
    pic=bank[4500:4516].repeat(8,1,1,1)
    for snr in PLAN['snr']:
        reps=[]; harm=[]
        for rx in P['discovery_rx']:
            a,b=[acquire(link,codec.encode(pic),tx,rx,snr,rx*100+rep)[0] for rep in (1,2)]
            ref=acquire(link,link.pilot.expand(40,-1),torch.arange(60,68,device=DEV).repeat_interleave(5),rx,snr,400000+rx)[0]
            prot=F.normalize(rf(ref.bands[:,1]).view(8,5,-1).mean(1),dim=1)
            def task(c):
                return torch.stack([F.mse_loss(codec.decode(inverse(c[:,0])),pic),F.cross_entropy(16*rf(wave(inverse(c[:,1])))@prot.T,q)])
            def level4(o):return torch.stack([wave(inverse(o.bands[:,i]),4) for i in (0,1)],1)
            u,v=level4(a),level4(b)
            baseline=task(u); loss=[]
            for i in range(16):
                cut=u.clone();cut[:,:,i]*=.25
                loss.append(task(cut)-baseline)
            harm.append(torch.stack(loss,-1));reps.append((u,v))
            # Capture a fresh matched historical packet for per-field training scales.
            sampled=acquire(link,codec.encode(pic),tx,rx,snr,91000+rx)[0]
            values.append(descriptors(sampled,link.estimator.raw,link.pilot))
        power=lambda x:x.square().mean((0,3,4))
        within=torch.stack([power(a-b) for a,b in reps]).mean(0)
        between=torch.stack([power(a[0]-b[1]) for a,b in itertools.combinations(reps,2)]).mean(0)
        repeated.append((between-within)/within.clamp_min(1e-8));changes.extend(harm)
    data=torch.cat(values); sens=torch.stack(repeated).mean(0);imp=torch.stack(changes).mean(0).clamp_min(0)
    prior=torch.stack((sens[0],imp[0],sens[1],imp[1]))
    prior=(prior-prior.mean(-1,keepdim=True))/prior.std(-1,keepdim=True,unbiased=False).clamp_min(1e-8)
    return data.mean(0),data.std(0,unbiased=False).clamp_min(1e-6),prior.flatten()

def make_features(codec,rf,seg,link,stat,obs,raw,support,sraw,pic,tx,roster,rx,snr,nonce,extra_refs):
    inp=features(obs,support.bands,BANDS,codec)
    coarse=codec.decode(obs.payload); n=len(pic)
    aligned=raw[1]*torch.exp(-1j*((raw[1]*link.pilot.conj()).mean(1)*(raw[0]*link.pilot.conj()).mean(1).conj()).angle())[:,None]
    g=[(p*link.pilot.conj()).mean(1) for p in raw[:2]]
    drift=torch.stack([(g[1].abs().clamp_min(.01)/g[0].abs().clamp_min(.01)).log(),(g[1]*g[0].conj()).angle()],1)
    measured=10*((raw[0]+aligned).abs().square().mean(1)/4/obs.noise.clamp_min(1e-8)).log10()
    def norm(o,r):return ((descriptors(o,r,link.pilot)-stat[0])/stat[1]).clamp(-8,8)
    donor=norm(obs,raw).flatten(1);sup=norm(support,sraw).reshape(5,5,2,128)
    bg=torch.stack((sup.mean((0,1)),sup.var(1,unbiased=True).mean(0).sqrt()),dim=1).flatten()
    bg=torch.cat((bg,bg.new_tensor([np.log1p(25),np.log1p(5),1])))
    emb=rf(support.bands[:,1]).reshape(5,5,-1)
    prot=emb.mean(1);h=rf(obs.bands[:,1])
    id_guess=(h@F.normalize(prot,dim=1).T).argmax(1)
    all_roster,all_prot=(roster,prot) if extra_refs is None else (torch.cat((roster,extra_refs[0])),torch.cat((prot,extra_refs[1])))
    oracle_idx=(tx[:,None]==all_roster).long().argmax(1)
    if not (tx[:,None]==all_roster).any(1).all():raise ValueError('Missing simulator reference for oracle')
    flat_iq=lambda z:torch.view_as_real(z).flatten(1)
    signal=torch.stack((raw[2],raw[0]),1)
    sem=codec.encoder(coarse).flatten(1)
    tx_code=F.one_hot(tx.clamp_max(32),33)[:,:32].float()
    # A clock label independent of electronic state, applied identically to both sets of devices.
    rng=torch.Generator(device=DEV).manual_seed(nonce+122393)
    index=torch.randint(32,(n,1),device=DEV,generator=rng).float()/31
    tile=layout(seg,pic).argmax(1)
    air=transmit_map(link,tile,tx,rx,snr,nonce+791231)
    x={'ll2':4*F.avg_pool2d(2*coarse-1,4),'layout_rx':layout(seg,coarse),'layout_air':air,
       'time_iq':flat_iq(signal),'spectrum':flat_iq(torch.fft.fft(signal,norm='ortho')),
       'symbol_rx':flat_iq(codec.encode(coarse)),'symbol_oracle':flat_iq(codec.encode(pic)),
       'tx_id_oov':tx_code,'snr_rx':measured.clamp(-5,40)[:,None]/25,'snr_oracle':coarse.new_full((n,1),snr/25),
       'index':index,'drift_rx':drift,'stats256':donor,'semantic512':sem,'donor768':torch.cat((donor,sem),1),
       'background515':bg[None].expand(n,-1),'prior64':stat[2].expand(n,-1),
       'prior_permuted':stat[2].reshape(4,16).flip([1]).flatten().expand(n,-1),
       'proto_rx':prot[id_guess],'proto_oracle':all_prot[oracle_idx]}
    return inp,x,emb

def context(model,inp,x,arm):
    if arm=='full':return model.context(inp,'full')
    ctx=model.context(inp, 'full' if FULL else 'channel' if arm=='channel' else 'local')
    if FULL:
        cuts={'channel':(29,45),'no_noise':(45,46),'no_stable':(12,20),'no_support':(20,26),'no_rgb':(26,29)}
        if arm in cuts:
            start,end=cuts[arm]
            ctx=ctx.clone();ctx[:,start:end]=0
        ctx=torch.cat([ctx,ctx.new_zeros(len(ctx),34,32)],1)
    start=46 if FULL else 12
    if arm in x:
        v=x[arm].reshape(len(ctx),-1)
        if v.shape[1]<=32:
            ctx[:,start:start+v.shape[1]]=v[:,:,None]
        else:
            ctx[:,start:]=F.pad(v,(0,34*32-v.shape[1])).reshape(-1,34,32)
    return ctx

class TrialModel(ConditionalReceiver):
    def forward(self,state,t,cond):
        return super().forward(state,torch.zeros_like(t) if self.hide_time else t,cond)

def load_models(sd):
    path=SUITE/f'models_{sd}.pt'
    if sha(path)!=POLICY['weights'][str(sd)]:raise ValueError('Baseline weights changed')
    state=torch.load(path,map_location=DEV,weights_only=True)
    models={}
    for family in FAMILIES:
        for arm in ARMS+['full']:
            if (family,arm)==('gaussian','no_t'):continue
            model=TrialModel(family).to(DEV);model.hide_time=arm=='no_t'
            model.load_state_dict(state[family,'full' if FULL or arm=='full' else 'local'])
            if FULL and arm!='full':
                old=model.project
                model.project=torch.nn.Conv1d(old.in_channels+34,64,3,padding=1).to(DEV)
                with torch.no_grad():
                    model.project.weight.zero_()
                    model.project.weight[:,:old.in_channels]=old.weight
                    model.project.bias.copy_(old.bias)
            models[family,arm]=model
    return models

@torch.no_grad()
def training_batch(step,bank,link,codec,rf,seg,stat):
    roster=torch.randperm(32,device=DEV)[:5]; y=torch.randint(5,(64,),device=DEV)
    ids=torch.randperm(4500,device=DEV)[:69]
    rx=P['train_rx'][step%6];snr=PLAN['snr'][(step//6)%3];nonce=4810000+step*2
    s=acquire(link,codec.encode(bank[ids[:5]].repeat(5,1,1,1)),roster.repeat_interleave(5),rx,snr,nonce)[0]
    sraw=link.estimator.raw;pic=bank[ids[5:]]
    obs,reference=acquire(link,codec.encode(pic),roster[y],rx,snr,nonce+1)
    inp,x,anchors=make_features(codec,rf,seg,link,stat,obs,link.estimator.raw,s,sraw,pic,roster[y],roster,rx,snr,nonce+1,None)
    target=BANDS.cap(obs.bands,BANDS.gather(reference-obs.bands,BANDS.pick))
    return inp,x,anchors,obs.bands,target,pic,y

def train():
    OUT.mkdir(parents=True,exist_ok=True)
    bank,_=images();link=get_link();codec,rf=load_backbones();seg=segmentation()
    stat=history(bank,link,codec,rf)
    torch.save([s.cpu() for s in stat],OUT/'historical_features.pt')
    for sd in PLAN['seeds']:
        models=load_models(sd)
        models={k:m for k,m in models.items() if k[1]!='full'}
        opts={k:torch.optim.AdamW(m.parameters(),lr=PLAN['learning_rate'],fused=DEV.type=='cuda') for k,m in models.items()}
        seed(sd+3107)
        for step in range(PLAN['updates']):
            inp,x,anchors,c,target,pic,y=training_batch(step,bank,link,codec,rf,seg,stat)
            eps=torch.randn_like(target);t=torch.randint(P['diffusion_T'],(len(y),),device=DEV)
            for (f,arm),net in models.items():
                objective,est=net.predict_training(target/net.scale,context(net,inp,x,arm),t,eps)
                adjusted=BANDS.put(c,BANDS.cap(c,est*net.scale))
                logits=torch.einsum('bd,knd->bkn',rf(adjusted[:,1]),anchors).mean(2)
                loss=objective+2*F.mse_loss(codec.decode(inverse(adjusted[:,0])),pic)+.12*F.cross_entropy(14*logits,y)
                opt=opts[f,arm];opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True); opt.step()
            if (step+1)%18==0: print('train',sd,step+1,flush=True)
        path=OUT/f'weights_{sd}.pt'
        torch.save({k:m.state_dict() for k,m in models.items()},path)
        save_json(path.with_suffix('.json'),dict(sha256=sha(path),plan=sha(HERE/'plan.json'),seed=sd,updates=step+1))

if __name__=='__main__':
    train()
