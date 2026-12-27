"""Paired experiment with deterministic RF projection and semantic GDP in every primary arm."""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as common

e = common.e
BANDS = e.BANDS
OUT = HERE / 'results'
OLD = HERE.parent / 'absolute_joint'
VARIANTS = ('full', 'channel', 'channel_noise', 'channel_reference', 'channel_support')
SEEDS = (1701, 2879)
SNRS = (5, 15, 25)
FIT = list(range(40, 44))
REPLAY = list(range(820, 836))
NEW = list(range(880, 896))
STEPS = 108
FAMILIES = ('diffusion', 'gaussian')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def lock_protocol():
    sources = [Path(__file__), HERE.parent/'run.py', common.PREV/'experiment.py',
               common.ROOT/'radio.py', common.ROOT/'generators.py', common.ROOT/'scoring.py',
               common.ROOT/'physical_route/receiver.py', common.ROOT/'physical_route/model.py',
               common.ROOT/'results/receivers.pt', e.SUITE/'policy.json',
               OLD/'fresh/selection.json', OLD/'fresh/images.json']
    sources.extend(e.SUITE/f'models_{s}.pt' for s in SEEDS)
    common.freeze(OUT/'plan.json', dict(
        seeds=list(SEEDS), snr_db=list(SNRS), historical_fit=FIT, archive_replay=REPLAY,
        fresh_receivers=NEW, new_tx_start=11200, new_hardware_seed=30178801, new_images_seed=30178802,
        targets=BANDS.pick, references=BANDS.stable, support_per_identity=5, updates=STEPS,
        families=list(FAMILIES), auxiliary_condition_variants=list(VARIANTS[1:]),
        main='full vs same projected RF + single semantic GDP without generation; same-condition Gaussian',
        order='RF projection first; centered dual-branch residual; one semantic GDP correction on final candidate',
        conditioning='Observed full receiver, explicit bounded RF projection, standard t; no optional donor blocks',
        draw_count=2, reverse_steps=e.P['reverse_steps'], relative_rms=e.P['cap_relative_rms'],
        warm_start='family-specific 3017 full checkpoint', strength=1., quality_mse=e.POLICY['quality_mse'],
        historical_far_cap=.02, diagnostic_unknown_per_cell=5, fixed_before_evaluation=True,
        sources={str(p):e.sha(p) for p in sources}))
    assert BANDS.pick == [[1,2,4],[1,2,7]]


def image_sets(bank):
    path = Path(os.environ.get('CIFAR100_TAR', Path.home()/'Downloads/cifar-100-python.tar.gz'))
    with tarfile.open(path) as ar:
        raw = pickle.load(ar.extractfile('cifar-100-python/test'), encoding='bytes')[b'data'].reshape(-1,3,32,32)
    def digest(im):
        return hashlib.sha256(im.tobytes()).hexdigest()
    old = read(OLD/'fresh/images.json')
    used = {digest(im) for im in (bank.cpu().numpy()*255).round().astype(np.uint8)}
    for root in (common.ROOT,HERE.parent):
        for p in root.rglob('*.json'):
            if HERE in p.parents or p.stat().st_size > 8_000_000: continue
            if any(s in p.stem.lower() for s in ('image','cohort','manifest','content')):
                used.update(re.findall(r'"([a-f0-9]{64})"',p.read_text(encoding='utf8',errors='ignore')))
    new = []
    for i in np.random.default_rng(30178802).permutation(len(raw)):
        key = digest(raw[i])
        if i>=256 and key not in used:
            used.add(key); new.append(dict(id=int(i),sha256=key))
        if len(new)==37*len(NEW): break
    assert len(new)==592 and not {v['sha256'] for v in new}.intersection(v['sha256'] for v in old)
    common.freeze(OUT/'images.json',new)
    def extract(rows):
        assert all(digest(raw[v['id']])==v['sha256'] for v in rows)
        return torch.as_tensor(raw[[v['id'] for v in rows]],device=e.DEV).float()/255
    return extract(old),extract(new)


def link_with_cohorts():
    link = common.get_link()
    for seed, ntx, nrx in [(98202101, 9900, 836),(30178801,11500,896)]:
        rng = np.random.default_rng(seed)
        for name,size in [('tx',ntx),('rx',nrx)]:
            a = getattr(link,name)
            setattr(link,name,torch.cat([a,a.new_tensor(rng.normal(size=(size-len(a),12)))]))
    return link


@torch.no_grad()
def receive(link,codec,rf,rx,snr,support_images,query_images,roster,query_tx,nonce):
    sup = e.acquire(link,codec.encode(support_images.repeat(5,1,1,1)),
                    roster.repeat_interleave(5),rx,snr,nonce)[0]
    obs,truth = e.acquire(link,codec.encode(query_images),query_tx,rx,snr,nonce+1)
    anchors = rf(sup.bands[:,1]).reshape(5,5,-1)
    inp = e.features(obs,sup.bands,BANDS,codec)
    extras = {}
    common.add_projection(extras,obs.bands,link)
    direction = extras['projection'].reshape(-1,6,32)
    fixed = BANDS.cap(obs.bands,torch.cat((torch.zeros_like(direction),direction),1))
    # Feed the observed reference bands, plus the target coefficients after deterministic RF correction.
    inputs = (inp[0]+fixed,*inp[1:])
    return obs,truth,inputs,fixed,anchors


def get_context(net,inputs,fixed,variant):
    local,reference,support,rgb,taps,noise = inputs
    if variant not in ('full','channel_reference'):reference = torch.zeros_like(reference)
    if variant not in ('full','channel_support'):support = torch.zeros_like(support)
    ctx = net.context((local,reference,support,rgb,taps,noise),'full')
    if variant not in ('full','channel_noise'):
        ctx = torch.cat((ctx[:,:-1],torch.zeros_like(ctx[:,-1:])),1)
    return torch.cat((ctx,fixed[:,6:]),1)


def fit_models(sd,bank,link,codec,rf):
    common.ARMS = {v:dict(start='full',factors=['channel','projection','t']) for v in VARIANTS}
    e.seed(sd)
    nets = common.new_models(sd)
    weight = OUT/f'weights_{sd}.pt'
    if weight.exists():
        assert e.sha(weight)==read(weight.with_suffix('.json'))['sha256']
        states = torch.load(weight,map_location=e.DEV,weights_only=True)
        for key,m in nets.items(): m.load_state_dict(states[key])
    else:
        optimizers = {k:torch.optim.AdamW(n.parameters(),lr=.00035,fused=e.DEV.type=='cuda') for k,n in nets.items()}
        e.seed(sd+3107)
        for step in range(STEPS):
            roster = torch.randperm(32,device=e.DEV)[:5]
            y = torch.randint(5,(64,),device=e.DEV)
            ids = torch.randperm(4500,device=e.DEV)[:69]
            pic = bank[ids[5:]]
            rx = e.P['train_rx'][step%6]; snr = SNRS[(step//6)%3]
            obs,truth,inputs,fixed,anchors = receive(link,codec,rf,rx,snr,bank[ids[:5]],pic,roster,roster[y],4810000+2*step)
            desired = BANDS.cap(obs.bands,BANDS.gather(truth-obs.bands,BANDS.pick))-fixed
            eps = torch.randn_like(desired)
            t = torch.randint(e.P['diffusion_T'],(len(y),),device=e.DEV)
            for (family,v),m in nets.items():
                ctx = get_context(m,inputs,fixed,v)
                objective,est = m.predict_training(desired/m.scale,ctx,t,eps)
                c = BANDS.put(obs.bands,BANDS.cap(obs.bands,fixed+est*m.scale))
                logits = torch.einsum('bd,kad->bka',rf(c[:,1]),anchors).mean(2)
                loss = objective + 2*F.mse_loss(codec.decode(e.inverse(c[:,0])),pic) + .12*F.cross_entropy(14*logits,y)
                opt = optimizers[family,v]
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True);opt.step()
        tmp = weight.with_suffix('.tmp')
        torch.save({k:m.state_dict() for k,m in nets.items()},tmp);os.replace(tmp,weight)
        e.save_json(weight.with_suffix('.json'),dict(sha256=e.sha(weight),updates=STEPS))
    for m in nets.values(): m.eval().requires_grad_(False)
    return nets


def evaluation_batch(rx,snr,bank,old,new,link,codec,rf):
    if rx in FIT:
        f=e.CFG['fit'];tx=f['known'];uk=f['unknown'];sp=bank[f['support']:f['support']+5];qp=bank[f['query']:f['query']+32]
    else:
        prior=rx in REPLAY
        i=(REPLAY if prior else NEW).index(rx); images=old if prior else new
        tx=(9600 if prior else 11200)+16*i; uk=tx+5; sp=images[37*i:37*i+5];qp=images[37*i+5:37*i+37]
    reg=torch.arange(tx,tx+5,device=e.DEV)
    senders=torch.cat((reg,torch.arange(uk,uk+8,device=e.DEV))).repeat_interleave(32)
    obs,_,inp,fixed,anchors=receive(link,codec,rf,rx,snr,sp,qp.repeat(13,1,1,1),reg,senders,6000000+rx*1000+snr*2)
    return obs,inp,fixed,anchors,qp.repeat(5,1,1,1)


@torch.no_grad()
def evaluate(sd,rx,snr,nets,batch,codec,rf,lp,link):
    obs,inputs,fixed,anchors,pictures=batch
    protected=torch.ones(2,8,device=e.DEV,dtype=torch.bool)
    for branch,bands in enumerate(BANDS.pick):protected[branch,bands]=False
    result={}
    def export(name,values):
        for k,tensor in values.items():
            assert torch.isfinite(tensor).all()
            result[name+'__'+k]=tensor.cpu().numpy()
    def emit(name,c,guided=True):
        assert torch.equal(c[:,protected],obs.bands[:,protected])
        delta=BANDS.gather(c-obs.bands,BANDS.pick)
        assert torch.allclose(delta,BANDS.cap(obs.bands,delta),atol=2e-6,rtol=1e-5)
        export(name,common.scores(rf,c,anchors))
        if rx not in FIT:
            sub=obs.batch(0,160);out=c[:160]
            if guided:
                out,accepted=e.observation_guide(out,sub,link.estimator,BANDS,codec)
                assert torch.equal(out[:,1],c[:160,1]) and torch.equal(out[:,protected],sub.bands[:,protected])
                export(name,dict(gdp_accepted=accepted))
            export(name,e.quality(lp,codec.decode(e.inverse(out[:,0])),pictures))
    emit('direct',obs.bands,False)
    emit('fixed',BANDS.put(obs.bands,fixed))
    n=len(obs.bands)
    rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
    draws=torch.cat([torch.randn(2,min(64,n-i),12,32,device=e.DEV,generator=rng) for i in range(0,n,64)],1)
    for (family,variant),net in nets.items():
        ctx=get_context(net,inputs,fixed,variant)
        residual=torch.stack([BANDS.cap(obs.bands,fixed+net.read(ctx,z)) for z in draws]).mean(0)
        emit(family+'_'+variant,BANDS.put(obs.bands,residual))
        if variant=='full':
            center=BANDS.cap(obs.bands,fixed+net.read(ctx,torch.zeros_like(draws[0])))
            emit(family+'_zero',BANDS.put(obs.bands,center))
    return result


def fit_policy():
    cuts={}
    for sd in SEEDS:
        for snr in SNRS:
            for rx in FIT:
                with np.load(OUT/'packets'/f'{sd}_{rx}_{snr}.npz') as f:
                    for name in [k[:-7] for k in f.files if k.endswith('__score')]:
                        scores=f[name+'__score'][160:]; valid=f[name+'__valid'][160:]
                        cut=float(np.partition(scores[valid],-6)[-6])
                        key=f'{sd}/{snr}/{name}'
                        cuts[key]=max(cuts.get(key,-np.inf),cut)
    return cuts


def main():
    lock_protocol();e.seed(72)
    bank,_=e.images();old,new=image_sets(bank)
    link=link_with_cohorts();codec,rf=e.load_backbones();lp=e.lpips_model()
    nets={sd:fit_models(sd,bank,link,codec,rf) for sd in SEEDS}
    folder=OUT/'packets';folder.mkdir(exist_ok=True)
    for group,receivers in [('fit',FIT),('replay',REPLAY),('fresh',NEW)]:
        for rx in receivers:
            for snr in SNRS:
                batch=evaluation_batch(rx,snr,bank,old,new,link,codec,rf)
                for sd in SEEDS:
                    path=folder/f'{sd}_{rx}_{snr}.npz'
                    if path.exists():continue
                    result=evaluate(sd,rx,snr,nets[sd],batch,codec,rf,lp,link)
                    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**result);os.replace(tmp,path)
        if group=='fit':
            common.freeze(OUT/'thresholds.json',fit_policy())
            common.freeze(OUT/'lock.json',dict(plan=e.sha(OUT/'plan.json'),images=e.sha(OUT/'images.json'),
                cuts=e.sha(OUT/'thresholds.json'),weights={str(s):e.sha(OUT/f'weights_{s}.pt') for s in SEEDS}))
        print('completed',group,len(receivers),flush=True)


if __name__=='__main__': main()
