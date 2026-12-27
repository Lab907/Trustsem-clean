"""Frozen 3017 pilot-projection RF, paired semantic guidance, held-out simulated receivers."""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fixed_projection_gdp import run_fixed as f
from sampler import guided_path, unguided_path

e = f.e
B = f.BANDS
OUT = HERE/'results'
RX = list(range(920, 936))
TX = 12400
SEED_HW, SEED_IMG = 61030921, 61030922
ARMS = ('none', 'post1', 'each', 'post8_each_draw', 'fixed1', 'fixed8')
SCHED = torch.linspace(e.P['diffusion_T']-1, 0, e.P['reverse_steps']).round().long().tolist()


def freeze_design():
    old = f.read(f.OUT/'lock.json')
    assert all(e.sha(f.OUT/f'weights_{s}.pt')==old['weights'][str(s)] for s in f.SEEDS)
    assert e.sha(f.OUT/'thresholds.json')==old['cuts']
    oldcuts=f.read(f.OUT/'thresholds.json')
    cuts={f'{s}/{snr}':oldcuts[f'{s}/{snr}/fixed'] for s in f.SEEDS for snr in f.SNRS}
    deps=[Path(__file__), HERE/'sampler.py', Path(f.__file__), HERE.parent/'run.py',f.common.PREV/'experiment.py',
          f.common.ROOT/'generators.py',f.common.ROOT/'physical_route/model.py',f.common.ROOT/'physical_route/receiver.py',
          f.common.ROOT/'radio.py',f.common.ROOT/'scoring.py',f.common.ROOT/'results/receivers.pt']
    plan=dict(primary='each minus post1 and none, frozen joint count on the same legitimate records',
              arms=list(ARMS),seeds=list(f.SEEDS),rx=RX,groups=[RX[:8],RX[8:]],snr=list(f.SNRS),
              tx_start=TX,hw_seed=SEED_HW,image_seed=SEED_IMG,targets=B.pick,reference_bands=B.stable,
              support_per_identity=5, schedule=SCHED,draws=2,step_relative_rms=.05,cap=e.P['cap_relative_rms'],
              primary_guidance='At every clean estimate: physical residual projection, negative observed-payload MSE gradient, strict descent, feed correction into next DDIM semantic state; final step returns its guided candidate.',
              guide_calls=dict(none=0,post1=1,each=16,post8_each_draw=16,fixed1=1,fixed8=8),
              receiver='Prior full-context diffusion checkpoint; deterministic projected RF score/threshold shared across arms.',
              secondary='post8_each_draw repeats post correction on each candidate before averaging, with the same two draws and 16 gradient evaluations as each. fixed1/fixed8 start with the received coefficients and use no diffusion.',
              quality_mse=f.read(f.OUT/'plan.json')['quality_mse'],historical_cuts=cuts,history_lock=old,
              sources={str(p):e.sha(p) for p in deps})
    assert SCHED[-1]==0 and len(SCHED)==8
    f.common.freeze(OUT/'plan.json',plan)
    return cuts


def new_images(bank):
    src=Path(os.environ.get('CIFAR100_TAR',Path.home()/'Downloads/cifar-100-python.tar.gz'))
    with tarfile.open(src) as archive:
        raw=pickle.load(archive.extractfile('cifar-100-python/test'),encoding='bytes')[b'data'].reshape(-1,3,32,32)
    h=lambda im: hashlib.sha256(im.tobytes()).hexdigest()
    used={h(im) for im in (bank.cpu().numpy()*255).round().astype(np.uint8)}
    for root in (HERE.parent, f.common.ROOT):
        for p in root.rglob('*.json'):
            if HERE in p.parents or p.stat().st_size>=8_000_000:continue
            if any(k in p.stem.lower() for k in ('image','cohort','manifest','content')):
                used.update(re.findall(r'"([a-f0-9]{64})"',p.read_text(encoding='utf8',errors='ignore')))
    rows=[]
    for idx in np.random.default_rng(SEED_IMG).permutation(len(raw)):
        key=h(raw[idx])
        if idx>=256 and key not in used:
            rows.append(dict(id=int(idx),sha256=key));used.add(key)
        if len(rows)==37*len(RX):break
    assert len(rows)==592
    f.common.freeze(OUT/'images.json',rows)
    return torch.as_tensor(raw[[r['id'] for r in rows]],device=e.DEV).float()/255


def model(sd):
    f.common.ARMS={'full':dict(start='full',factors=['channel','projection','t'])}
    net=f.common.new_models(sd)['diffusion','full']
    state=torch.load(f.OUT/f'weights_{sd}.pt',map_location=e.DEV,weights_only=True)
    net.load_state_dict(state['diffusion','full'])
    return net.eval().requires_grad_(False)


def link_for_holdout():
    link=f.link_with_cohorts()
    rng=np.random.default_rng(SEED_HW)
    for field,size in [('tx',TX+16*len(RX)),('rx',RX[-1]+1)]:
        x=getattr(link,field)
        setattr(link,field,torch.cat((x,x.new_tensor(rng.normal(size=(size-len(x),12))))))
    return link


@torch.no_grad()
def batch_for(rx,snr,images,link,codec,rf):
    ix=RX.index(rx);tx0=TX+16*ix
    support=images[37*ix:37*ix+5];query=images[37*ix+5:37*ix+37]
    roster=torch.arange(tx0,tx0+5,device=e.DEV)
    senders=torch.arange(tx0,tx0+13,device=e.DEV).repeat_interleave(32)
    obs,_,inputs,fixed,anchors=f.receive(link,codec,rf,rx,snr,support,query.repeat(13,1,1,1),
                                        roster,senders,6000000+rx*1000+snr*2)
    return obs,inputs,fixed,anchors,query.repeat(5,1,1,1)


@torch.no_grad()
def evaluate(net,sd,rx,snr,batch,codec,rf,lp,link,audit=False):
    obs,inputs,fixed,anchors,pics=batch
    n=len(obs.bands)
    locked=B.put(obs.bands,fixed)
    ctx=f.get_context(net,inputs,fixed,'full')
    rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
    noise=torch.cat([torch.randn(2,min(64,n-i),12,32,device=e.DEV,generator=rng) for i in range(0,n,64)],1)
    accepted_counts=[];none=[];each=[];terminal=[]
    raw_sem=B.gather(obs.bands,B.pick)[:,:6]
    protect=torch.ones(8,dtype=torch.bool,device=e.DEV);protect[B.pick[0]]=False
    def put(sem):
        residual=B.cap(obs.bands,torch.cat((sem,fixed[:,6:]),1))
        c=B.put(obs.bands,residual)
        # Avoid a second floating-point RF clamp: use the exact registered projection.
        c[:,1]=locked[:,1]
        return c
    def correction(candidate):
        return e.observation_guide(candidate,obs,link.estimator,B,codec)
    def verify_physical(c):
        assert torch.equal(c[:,1],locked[:,1]) and torch.equal(c[:,0,protect],obs.bands[:,0,protect])
        delta=B.gather(c-obs.bands,B.pick)
        assert torch.allclose(delta,B.cap(obs.bands,delta),atol=2e-6,rtol=1e-5)
    for z in noise:
        raw,rf_path=unguided_path(net,ctx,z,SCHED)
        if audit:
            assert torch.equal(raw,net.read(ctx,z))
            same,noop=guided_path(net,ctx,z,SCHED,rf_path,put,
                                  lambda c:(c,torch.zeros(n,device=e.DEV,dtype=torch.bool)),B,obs)
            assert torch.allclose(same,B.gather(put(raw[:,:6])-obs.bands,B.pick)[:,:6],atol=2e-6,rtol=1e-5)
            assert noop.count_nonzero()==0
        first=put(raw[:,:6]);verify_physical(first)
        none.append(B.gather(first-obs.bands,B.pick)[:,:6])
        updated,stats=guided_path(net,ctx,z,SCHED,rf_path,put,correction,B,obs)
        assert (stats[:7,2]>0).all() and (stats[:,0]>0).all()
        each.append(updated);accepted_counts.append(stats)
        post=first
        for _ in SCHED:post=correction(post)[0]
        terminal.append(B.gather(post-obs.bands,B.pick)[:,:6])
    def average(deltas):
        return put(torch.stack(deltas).mean(0))
    plain=average(none)
    c1=correction(locked)[0]
    c8=c1
    for _ in SCHED[1:]:c8=correction(c8)[0]
    candidates=dict(none=plain,post1=correction(plain)[0],each=average(each),
                    post8_each_draw=average(terminal),fixed1=c1,fixed8=c8)
    common_scores=f.common.scores(rf,locked,anchors)
    out={k:v.cpu().numpy() for k,v in common_scores.items()}
    out['trace']=torch.stack(accepted_counts).cpu().numpy()
    for arm,c in candidates.items():
        verify_physical(c)
        decoded=codec.decode(e.inverse(c[:160,0]))
        vals=e.quality(lp,decoded,pics)
        reencoded=codec.encode(decoded)
        vals['obs_mse']=(link.estimator.forward_channel(reencoded,obs.taps[:160])-obs.payload[:160]).abs().square().mean(1)
        for k,v in vals.items():
            assert torch.isfinite(v).all()
            out[arm+'__'+k]=v.cpu().numpy()
    return out


def main():
    freeze_design();e.seed(72)
    bank,_=e.images();new=new_images(bank);link=link_for_holdout()
    models={s:model(s) for s in f.SEEDS}
    codec,rf=e.load_backbones();lp=e.lpips_model()
    f.common.freeze(OUT/'lock.json',dict(plan=e.sha(OUT/'plan.json'),images=e.sha(OUT/'images.json')))
    folder=OUT/'packets';folder.mkdir(exist_ok=True)
    for rx in RX:
        for snr in f.SNRS:
            batch=batch_for(rx,snr,new,link,codec,rf)
            for sd,net in models.items():
                path=folder/f'{sd}_{rx}_{snr}.npz'
                if path.exists():continue
                values=evaluate(net,sd,rx,snr,batch,codec,rf,lp,link,audit=(rx==RX[0] and snr==f.SNRS[0]))
                tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**values);os.replace(tmp,path)
        print('evaluated RX',rx,flush=True)


if __name__=='__main__':main()
