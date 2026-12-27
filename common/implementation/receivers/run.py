"""Train the fixed menu, lock the screen winner, then evaluate the untouched cohort."""
import csv
import hashlib
import json
import os
import pickle
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from design import PLAN

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
ROOT = next(p / 'dual_wavelet_lab' for p in HERE.parents
            if (p/'dual_wavelet_lab/physical_route/condition_retest_3017/experiment.py').is_file())
PREV = ROOT/'physical_route/condition_retest_3017'
sys.path.insert(0, str(PREV))
import experiment as e

WIDTH = dict(projection=192, time_iq=1024, spectrum=1024, ll2=192, layout_rx=672,
             layout_air=672, symbol_rx=512, snr_rx=1, drift_rx=2, stats256=256,
             semantic512=512, background515=515, prior64=64, proto_rx=48,
             symbol_oracle=512, snr_oracle=1, tx_id_oov=32, index=1)
ARMS = PLAN['arms']
FAMILIES = e.FAMILIES
SEEDS = PLAN['seeds']
GUIDES = (0, 1)


def freeze(path, data):
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) != data:
            raise RuntimeError(f'Frozen input changed: {path}')
    else:
        e.save_json(path, data)


def init_files():
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/'plan.json', PLAN)
    sources=[HERE/'design.py',HERE/'run.py',PREV/'experiment.py',PREV/'full_context_results/historical_features.pt',
             ROOT/'physical_route/model.py',ROOT/'physical_route/receiver.py',ROOT/'generators.py',
             ROOT/'radio.py',ROOT/'scoring.py',ROOT/'results/receivers.pt',e.SUITE/'policy.json',
             e.LOCK/'results/winning_profile.json']
    freeze(OUT/'sources.json', {str(p):e.sha(p) for p in sources})


def locked_images(bank):
    source=Path(os.environ.get('CIFAR100_TAR',Path.home()/'Downloads/cifar-100-python.tar.gz'))
    with tarfile.open(source) as archive:
        data=pickle.load(archive.extractfile('cifar-100-python/test'),encoding='bytes')[b'data'].reshape(-1,3,32,32)
    target=OUT/'images.json'
    if target.exists():
        manifest=json.loads(target.read_text())
    else:
        used={hashlib.sha256(x.tobytes()).hexdigest() for x in (bank.cpu().numpy()*255).round().astype(np.uint8)}
        for p in ROOT.rglob('*.json'):
            if p.stat().st_size < 8_000_000 and any(s in p.stem.lower() for s in ('image','cohort','content','manifest')):
                used.update(re.findall(r'"([a-f0-9]{64})"',p.read_text(encoding='utf8',errors='ignore')))
        manifest=[]
        for i in np.random.default_rng(PLAN['image_seed']).permutation(len(data)):
            h=hashlib.sha256(data[i].tobytes()).hexdigest()
            if i>=256 and h not in used:
                manifest.append(dict(id=int(i),sha256=h));used.add(h)
            if len(manifest)==16*37:
                break
        freeze(target,manifest)
    assert len(manifest)==len({r['sha256'] for r in manifest})==16*37
    assert all(hashlib.sha256(data[r['id']].tobytes()).hexdigest()==r['sha256'] for r in manifest)
    return torch.as_tensor(data[[r['id'] for r in manifest]],device=e.DEV).float()/255


def get_link():
    link=e.get_link()
    rng=np.random.default_rng(PLAN['hardware_seed'])
    for name, size in [('tx',7300),('rx',630)]:
        arr=getattr(link,name)
        setattr(link,name,torch.cat([arr,arr.new_tensor(rng.normal(size=(size-len(arr),12)))]))
    cols=torch.stack([p.roll(d) for p in (link.pilot,link.pilot.conj()) for d in range(-3,4)],1)
    link.projection_basis=torch.linalg.qr(cols).Q
    return link


def add_projection(x,c,link,*,bands=None):
    z=e.inverse(c[:,1])
    basis=link.projection_basis
    proj=(z@basis.conj())@basis.T
    indices=(e.BANDS if bands is None else bands).pick[1]
    x['projection']=(e.wave(proj)[:,indices]-c[:,1,indices]).flatten(1)


def new_models(sd):
    path=e.SUITE/f'models_{sd}.pt'
    assert e.sha(path)==e.POLICY['weights'][str(sd)]
    archived=torch.load(path,map_location=e.DEV,weights_only=True)
    nets={}
    for arm, spec in ARMS.items():
        keys=[k for k in spec['factors'] if k in WIDTH]
        for family in FAMILIES:
            net=e.TrialModel(family).to(e.DEV)
            net.hide_time='t' not in spec['factors']
            net.load_state_dict(archived[family,spec['start']])
            net.extra_keys=keys
            net.start=spec['start']
            net.use_channel='channel' in spec['factors']
            count=sum((WIDTH[k]+31)//32 if WIDTH[k]>32 else WIDTH[k] for k in keys)
            if count:
                old=net.project
                net.project=torch.nn.Conv1d(old.in_channels+count,64,3,padding=1).to(e.DEV)
                with torch.no_grad():
                    net.project.weight.zero_()
                    net.project.weight[:,:old.in_channels].copy_(old.weight)
                    net.project.bias.copy_(old.bias)
            nets[family,arm]=net
    return nets


def context(net, inp, extras):
    mode='full' if net.start=='full' else ('channel' if net.use_channel else 'local')
    base=net.context(inp,mode)
    if mode=='full' and not net.use_channel:
        base=torch.cat((base[:,:29],torch.zeros_like(base[:,29:45]),base[:,45:]),1)
    blocks=[base]
    for k in net.extra_keys:
        a=extras[k].reshape(len(base),-1)
        assert a.shape[1]==WIDTH[k]
        if a.shape[1]<=32:
            blocks.append(a[:,:,None].expand(-1,-1,32))
        else:
            blocks.append(F.pad(a,(0,(-a.shape[1])%32)).reshape(len(base),-1,32))
    return torch.cat(blocks,1)


def train(sd,nets,bank,link,codec,rf,seg,stat):
    path=OUT/f'weights_{sd}.pt'
    if path.exists():
        assert e.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
        states=torch.load(path,map_location=e.DEV,weights_only=True)
        for key,m in nets.items():
            m.load_state_dict(states[key])
        return
    opts={key:torch.optim.AdamW(m.parameters(),lr=PLAN['lr'],fused=e.DEV.type=='cuda') for key,m in nets.items()}
    e.seed(sd+3107)
    for step in range(PLAN['steps']):
        inp,x,anchors,c,target,pic,y=e.training_batch(step,bank,link,codec,rf,seg,stat)
        add_projection(x,c,link)
        eps=torch.randn_like(target);t=torch.randint(e.P['diffusion_T'],(len(y),),device=e.DEV)
        for key,m in nets.items():
            objective,estimate=m.predict_training(target/m.scale,context(m,inp,x),t,eps)
            adjusted=e.BANDS.put(c,e.BANDS.cap(c,estimate*m.scale))
            scores=torch.einsum('bd,knd->bkn',rf(adjusted[:,1]),anchors).mean(2)
            loss=objective+2*F.mse_loss(codec.decode(e.inverse(adjusted[:,0])),pic)+.12*F.cross_entropy(14*scores,y)
            opt=opts[key];opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True);opt.step()
        if (step+1)%18==0:print('train',sd,step+1,flush=True)
    tmp=path.with_suffix('.tmp')
    torch.save({k:m.state_dict() for k,m in nets.items()},tmp);os.replace(tmp,path)
    e.save_json(path.with_suffix('.json'),dict(sha256=e.sha(path),steps=step+1,seed=sd))


@torch.no_grad()
def case(rx,snr,bank,new,link,codec,rf,seg,stat):
    if rx in PLAN['fit']:
        fit=e.CFG['fit'];tx0=fit['known'];unknown0=fit['unknown']
        sp=bank[fit['support']:fit['support']+5];qp=bank[fit['query']:fit['query']+32]
    else:
        i=(PLAN['screen']+PLAN['confirm']).index(rx)
        sp=new[37*i:37*i+5];qp=new[37*i+5:37*i+37]
        tx0=PLAN['tx_start']+16*i;unknown0=tx0+5
    known=torch.arange(tx0,tx0+5,device=e.DEV);unknown=torch.arange(unknown0,unknown0+8,device=e.DEV)
    nonce=6000000+rx*1000+snr*2
    sup=e.acquire(link,codec.encode(sp.repeat(5,1,1,1)),known.repeat_interleave(5),rx,snr,nonce)[0]
    sraw=link.estimator.raw
    pic=qp.repeat(13,1,1,1); tx=torch.cat((known,unknown)).repeat_interleave(32)
    obs=e.acquire(link,codec.encode(pic),tx,rx,snr,nonce+1)[0]
    # The shared feature builder also creates an unused oracle prototype. Dummy rows
    # ensure it cannot access any unknown support signals; the oracle is discarded.
    unused=(unknown,obs.bands.new_zeros(8,48))
    inp,x,anchors=e.make_features(codec,rf,seg,link,stat,obs,link.estimator.raw,sup,sraw,pic,tx,known,rx,snr,nonce+1,unused)
    x.pop('proto_oracle'); assert x['tx_id_oov'].count_nonzero()==0
    add_projection(x,obs.bands,link)
    return obs,inp,x,anchors,pic[:160]


def scores(rf,c,anchors):
    h=F.normalize(rf(c[:,1]),dim=-1)
    sim=-(1-torch.einsum('bd,kad->bka',h,F.normalize(anchors,dim=-1))).clamp_min(0).mean(2)
    top,index=sim.topk(2,dim=1)
    assert torch.isfinite(sim).all()
    return {'score':top[:,0], 'winner':index[:,0].byte(), 'valid':top[:,0]>top[:,1]}


@torch.no_grad()
def predict(sd,rx,snr,nets,batch,codec,rf,lp,link):
    obs,inp,extras,anchors,original=batch
    n=len(obs.bands); rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
    draws=torch.cat([torch.randn(2,min(64,n-i),12,32,device=e.DEV,generator=rng) for i in range(0,n,64)],1)
    res={}
    mask=torch.ones(2,8,device=e.DEV,dtype=torch.bool)
    for b,ids in enumerate(e.BANDS.pick):mask[b,ids]=False
    def save(name,fields):
        for k,v in fields.items():
            assert torch.isfinite(v).all()
            res[name+'__'+k]=v.cpu().numpy()
    def quality(c):return e.quality(lp,codec.decode(e.inverse(c[:,0])),original)
    save('direct',scores(rf,obs.bands,anchors))
    save('direct_0',quality(obs.bands[:160]))
    for (family,arm),net in nets.items():
        ctx=context(net,inp,extras)
        d=torch.stack([e.BANDS.cap(obs.bands,net.read(ctx,noise)) for noise in draws]).mean(0)
        c=e.BANDS.put(obs.bands,d)
        assert torch.equal(c[:,mask],obs.bands[:,mask])
        name=f'{family}_{arm}'
        save(name,scores(rf,c,anchors))
        if rx in PLAN['fit']:continue
        sub=obs.batch(0,160)
        corrected,_=e.observation_guide(c[:160],sub,link.estimator,e.BANDS,codec)
        assert torch.equal(corrected[:,1],c[:160,1]) and torch.equal(corrected[:,mask],sub.bands[:,mask])
        save(name+'_0',quality(c[:160]));save(name+'_1',quality(corrected))
    return res


def run_phase(stage):
    bank,_=e.images();new=locked_images(bank)
    link=get_link();codec,rf=e.load_backbones();seg=e.segmentation();lp=e.lpips_model()
    stat=torch.load(PREV/'full_context_results/historical_features.pt',map_location=e.DEV,weights_only=True)
    folder=OUT/'packets';folder.mkdir(exist_ok=True)
    for sd in SEEDS:
        e.seed(sd);nets=new_models(sd)
        if stage=='confirm':assert (OUT/f'weights_{sd}.pt').exists() and (OUT/'selection.json').exists()
        train(sd,nets,bank,link,codec,rf,seg,stat)
        for net in nets.values():net.eval().requires_grad_(False)
        for rx in (PLAN['fit']+PLAN['screen'] if stage=='screen' else PLAN['confirm']):
            for snr in PLAN['snr']:
                path=folder/f'{sd}_{rx}_{snr}.npz'
                if path.exists():continue
                arr=predict(sd,rx,snr,nets,case(rx,snr,bank,new,link,codec,rf,seg,stat),codec,rf,lp,link)
                tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**arr);os.replace(tmp,path)
            print(stage,sd,rx,flush=True)


def read_pack(sd,rx,snr):
    return np.load(OUT/'packets'/f'{sd}_{rx}_{snr}.npz',allow_pickle=False)


def fit_policy():
    cuts={}
    for sd in SEEDS:
        for snr in PLAN['snr']:
            for rx in PLAN['fit']:
                with read_pack(sd,rx,snr) as f:
                    for name in [k[:-7] for k in f.files if k.endswith('__score')]:
                        uk=f[name+'__score'][160:][f[name+'__valid'][160:]]
                        tag=f'{sd}/{snr}/{name}'
                        cuts[tag]=max(cuts.get(tag,-np.inf),float(np.sort(uk)[::-1][5]))
    freeze(OUT/'thresholds.json',cuts)
    return cuts


def csvout(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(stage, cuts):
    rows=[];pairs=[];target=np.repeat(np.arange(5),32)
    for sd in SEEDS:
        for rx in PLAN[stage]:
            for snr in PLAN['snr']:
                with read_pack(sd,rx,snr) as f:
                    arrays={k:f[k] for k in f.files}
                for arm in list(ARMS)+['direct']:
                    for guide in (GUIDES if arm!='direct' else [0]):
                        matched={}; frozen={}
                        for fam in (FAMILIES if arm!='direct' else ['direct']):
                            name=f'{fam}_{arm}' if arm!='direct' else 'direct'
                            sc,win,valid=[arrays[name+'__'+k] for k in ('score','winner','valid')]
                            threshold=cuts[f'{sd}/{snr}/{name}']
                            allow=valid & (sc>threshold)
                            cutoff=np.sort(sc[160:][valid[160:]])[::-1][5]
                            emp=valid & (sc>cutoff)
                            if emp[160:].sum()!=5:raise ValueError('Empirical FAR tie changed matched risk')
                            ok=win[:160]==target;key=f'{name}_{guide}__'
                            good=arrays[key+'mse']<=e.POLICY['quality_mse']
                            joint=ok & good & allow[:160];eqjoint=ok & good & emp[:160]
                            matched[fam]=eqjoint;frozen[fam]=joint
                            rows.append(dict(seed=sd,rx=rx,snr=snr,arm=arm,gdp=guide,family=fam,known=160,unknown=256,
                                correct=int((ok & allow[:160]).sum()),fa=int(allow[160:].sum()),joint=int(joint.sum()),
                                eq_joint=int(eqjoint.sum()),eq_correct=int((ok & emp[:160]).sum()),eq_fa=int(emp[160:].sum()),
                                image_pass=int(good.sum()),**{k:float(arrays[key+k].mean(dtype=np.float64)) for k in ('psnr','ssim','lpips')}))
                        if arm!='direct':
                            d,g=matched.values();fd,fg=frozen.values()
                            pairs.append(dict(seed=sd,rx=rx,snr=snr,arm=arm,gdp=guide,eq_gain=int((d&~g).sum()),eq_lost=int((~d&g).sum()),
                                frozen_gain=int((fd&~fg).sum()),frozen_lost=int((~fd&fg).sum())))
    csvout(OUT/f'{stage}_cells.csv',rows);csvout(OUT/f'{stage}_pairs.csv',pairs)
    grouped={}
    for p in pairs:
        key=(p['arm'],p['gdp']);g=grouped.setdefault(key,[0,0])
        g[0]+=p['eq_gain']-p['eq_lost'];g[1]+=p['frozen_gain']-p['frozen_lost']
    eligible={k:v for k,v in grouped.items() if ARMS[k[0]]['group']=='primary'}
    def ranking(frozen):
        return sorted(eligible,key=lambda k:(-eligible[k][int(frozen)],-eligible[k][int(not frozen)],k))
    if stage=='screen':
        freeze(OUT/'selection.json',dict(primary=list(ranking(False)[0]),secondary=list(ranking(True)[0]),
            screen_primary_gap=eligible[ranking(False)[0]],plan_sha=e.sha(OUT/'plan.json'),
            thresholds_sha=e.sha(OUT/'thresholds.json'),weights={str(sd):e.sha(OUT/f'weights_{sd}.pt') for sd in SEEDS}))
    print(stage,'matched leaders',[(key,eligible[key]) for key in ranking(False)[:4]],flush=True)


if __name__=='__main__':
    init_files()
    for stage in ('screen','confirm'):
        run_phase(stage)
        summarize(stage,fit_policy())
