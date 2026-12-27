"""Frozen comparison of serial refinement and parallel fusion of the two receivers."""
import hashlib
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
from correction_budget import sweep
from active_receiver import ActiveReceiver

f,e,B = sweep.f,sweep.e,sweep.bands
OUT = HERE/"results"
NEW = list(range(1060,1076))
FIRST_TX, HW_SEED, IMAGE_SEED = 16100, 89071061, 89071062
GRADIENTS = dict(original=0, fixed32=32, diff16=32, serial=64, parallel=64, diff32=64, fixed64=64)


def freeze_inputs():
    previous = f.read(sweep.OUT/"plan.json")
    assert sweep.digest(sweep.HERE/"sweep.py")==previous["source"]
    plan=dict(primary="Serial: finish diff16 and then apply 32 GDP corrections to its merged semantic coefficients.",
              secondary="Parallel: average the semantic residuals from diff16 and independently computed fixed32, weights 1:1.",
              controls="Direct, both individual methods, two diffusion candidates corrected 32 times each, and 64 deterministic corrections",
              endpoint="Paired joint count against both individual methods, plus equal-gradient controls. No threshold or fusion-weight tuning.",
              replay=sweep.NEW, confirmation=NEW, seeds=list(f.SEEDS), snr=list(f.SNRS),
              new_tx=FIRST_TX, hw_seed=HW_SEED, image_seed=IMAGE_SEED, quality_mse=previous["quality_mse"],
              gradient_budget=GRADIENTS, default=sweep.digest(HERE.parent/"active_method.json"),
              archived_plan=sweep.digest(sweep.OUT/"plan.json"), archived_images=sweep.digest(sweep.OUT/"images.json"),
              historical_thresholds=sweep.digest(f.OUT/"thresholds.json"), source=sweep.digest(Path(__file__)))
    assert plan["historical_thresholds"]==previous["rf_cuts"]
    (OUT/"packets").mkdir(parents=True,exist_ok=True)
    f.common.freeze(OUT/"plan.json",plan)
    archive_path=Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(archive_path) as ar:
        raw=pickle.load(ar.extractfile("cifar-100-python/test"),encoding="bytes")[b"data"].reshape(-1,3,32,32)
    def checksum(x):
        return hashlib.sha256(x.tobytes()).hexdigest()
    bank,_=e.images()
    used={checksum(x) for x in (bank.cpu().numpy()*255).round().astype(np.uint8)}
    for root in (HERE.parent,f.common.ROOT):
        for path in root.rglob("*.json"):
            if HERE in path.parents or path.stat().st_size>=8_000_000:
                continue
            if any(word in path.stem.lower() for word in ("image","cohort","manifest","content")):
                used.update(re.findall(r'"([a-f0-9]{64})"',path.read_text(encoding="utf8",errors="ignore")))
    fresh=[]
    for idx in np.random.default_rng(IMAGE_SEED).permutation(len(raw)):
        h=checksum(raw[idx])
        if idx>=256 and h not in used:
            fresh.append(dict(id=int(idx),sha256=h))
            used.add(h)
        if len(fresh)==37*len(NEW):
            break
    assert len(fresh)==592
    f.common.freeze(OUT/"images.json",fresh)
    f.common.freeze(OUT/"lock.json",dict(plan=sweep.digest(OUT/"plan.json"), images=sweep.digest(OUT/"images.json")))
    def tensor(rows):
        assert all(checksum(raw[r["id"]])==r["sha256"] for r in rows)
        return torch.as_tensor(raw[[r["id"] for r in rows]],device=e.DEV).float()/255
    return tensor(f.read(sweep.OUT/"images.json")),tensor(fresh)


def extend_link(link,seed,tx_end,rx_end):
    rng=np.random.default_rng(seed)
    for name,size in (("tx",tx_end),("rx",rx_end)):
        block=getattr(link,name)
        setattr(link,name,torch.cat((block,block.new_tensor(rng.normal(size=(size-len(block),12))))))


@torch.no_grad()
def batch_for(rx,snr,images,link,codec,rf):
    replay=rx in sweep.NEW
    i=(sweep.NEW if replay else NEW).index(rx)
    tx=(sweep.FIRST_TX if replay else FIRST_TX)+16*i
    roster=torch.arange(tx,tx+5,device=e.DEV)
    senders=torch.arange(tx,tx+13,device=e.DEV).repeat_interleave(32)
    query=images[i*37+5:(i+1)*37]
    obs,_,inputs,fixed,anchors=f.receive(link,codec,rf,rx,snr,images[i*37:i*37+5],query.repeat(13,1,1,1),
                                         roster,senders,6000000+rx*1000+2*snr)
    return obs,inputs,fixed,anchors,query.repeat(5,1,1,1)


@torch.no_grad()
def evaluate(rx,snr,batch,models,link,codec,rf,lp,cuts):
    obs,inputs,fixed,anchors,pics=batch
    c=obs.bands
    n=len(c)
    projected=B.put(c,fixed)
    protected=torch.ones(8,device=e.DEV,dtype=torch.bool)
    protected[B.pick[0]]=False
    def correct(x):
        return e.observation_guide(x,obs,link.estimator,B,codec)
    def sem(x):
        return B.gather(x-c,B.pick)[:,:6]
    def put(delta):
        result=B.put(c,B.cap(c,torch.cat((delta,fixed[:,6:]),1)))
        result[:,1]=projected[:,1]
        return result
    def quality(x):
        image=codec.decode(e.inverse(x[:160,0]))
        return {k:v.cpu().numpy() for k,v in e.quality(lp,image,pics).items()}
    deterministic,_=sweep.trajectory(projected,correct,(32,64))
    fixed_values={arm:quality(x) for arm,x in (("original",c),("fixed32",deterministic[32]),("fixed64",deterministic[64]))}
    scores={arm:f.common.scores(rf,x,anchors) for arm,x in (("direct",c),("fixed",projected))}
    for sd,net in models.items():
        values={}
        for arm,measures in fixed_values.items():
            values.update({arm+"__"+k:v for k,v in measures.items()})
        for arm,s in scores.items():
            values.update({arm+"__"+k:v.cpu().numpy() for k,v in s.items()})
        ctx=f.get_context(net,inputs,fixed,"full")
        rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        noise=torch.cat([torch.randn(2,min(64,n-i),12,32,device=e.DEV,generator=rng) for i in range(0,n,64)],1)
        samples={16:[],32:[]}
        for draw in noise:
            start=put(net.read(ctx,draw)[:,:6])
            results,_=sweep.trajectory(start,correct,(16,32))
            for step in samples:
                samples[step].append(sem(results[step]))
        first=put(torch.stack(samples[16]).mean(0))
        serial,_=sweep.trajectory(first,correct,(32,))
        outputs=dict(diff16=first,serial=serial[32],parallel=put((sem(first)+sem(deterministic[32]))/2),
                     diff32=put(torch.stack(samples[32]).mean(0)))
        for arm,x in outputs.items():
            assert torch.equal(x[:,1],projected[:,1]) and torch.equal(x[:,0,protected],c[:,0,protected])
            delta=B.gather(x-c,B.pick)
            assert torch.allclose(delta,B.cap(c,delta),atol=2e-6,rtol=1e-5)
            values.update({arm+"__"+k:v for k,v in quality(x).items()})
        if rx in sweep.NEW:
            with np.load(sweep.OUT/"packets"/f"{sd}_{rx}_{snr}.npz") as saved:
                for arm in ("diff16","fixed32","diff32","fixed64","original"):
                    assert np.array_equal(values[arm+"__mse"],saved["fixed0" if arm=="original" else arm])
                for arm,prior in (("direct","original"),("fixed","projected")):
                    legal,fa=sweep.decision(*(values[arm+"__"+k] for k in ("score","valid","winner")),cuts[f"{sd}/{snr}/{arm}"])
                    assert np.array_equal(legal,saved[prior+"_legal"]) and fa==saved[prior+"_fa"]
        path=OUT/"packets"/f"{sd}_{rx}_{snr}.npz"
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**values)
        os.replace(tmp,path)


def main():
    e.seed(72)
    replay,fresh=freeze_inputs()
    link=sweep.p.link_for_holdout()
    extend_link(link,sweep.HW_SEED,sweep.FIRST_TX+16*len(sweep.NEW),max(sweep.NEW)+1)
    extend_link(link,HW_SEED,FIRST_TX+16*len(NEW),max(NEW)+1)
    receivers={sd:ActiveReceiver(sd) for sd in f.SEEDS}
    models={sd:r.model for sd,r in receivers.items()}
    codec,rf=receivers[f.SEEDS[0]].codec,receivers[f.SEEDS[0]].rf
    lp=e.lpips_model()
    cuts=f.read(f.OUT/"thresholds.json")
    for hw,images in ((sweep.NEW,replay),(NEW,fresh)):
        for rx in hw:
            for snr in f.SNRS:
                if all((OUT/"packets"/f"{sd}_{rx}_{snr}.npz").exists() for sd in f.SEEDS):
                    continue
                batch=batch_for(rx,snr,images,link,codec,rf)
                evaluate(rx,snr,batch,models,link,codec,rf,lp,cuts)
            print("Completed RX",rx,flush=True)


if __name__=="__main__":
    main()
