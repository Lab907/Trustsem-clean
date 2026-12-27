"""Select correction budgets on previous receivers and validate them on new hardware."""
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
sys.path.insert(0, str(HERE.parent/"semantic_combined_guidance"))
import run_combined as previous
from direct_baseline import decision
from report_combined import digest, read

p, f, e, bands = previous.p, previous.f, previous.e, previous.bands
OUT = HERE/"results"
STEPS = (0, 4, 8, 16, 24, 32, 48, 64)
NEW = list(range(1008, 1024))
FIRST_TX, HW_SEED, IMAGE_SEED = 14900, 78241009, 78241010


def image_sets():
    archive_path=Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(archive_path) as ar:
        raw=pickle.load(ar.extractfile("cifar-100-python/test"), encoding="bytes")[b"data"].reshape(-1,3,32,32)
    def key(row):
        return hashlib.sha256(row.tobytes()).hexdigest()
    bank,_=e.images()
    used={key(x) for x in (bank.cpu().numpy()*255).round().astype(np.uint8)}
    for root in (HERE.parent,f.common.ROOT):
        for path in root.rglob("*.json"):
            if HERE in path.parents or path.stat().st_size>=8_000_000:
                continue
            if any(w in path.stem.lower() for w in ("image","cohort","manifest","content")):
                used.update(re.findall(r'"([a-f0-9]{64})"',path.read_text(encoding="utf8",errors="ignore")))
    fresh=[]
    for i in np.random.default_rng(IMAGE_SEED).permutation(len(raw)):
        h=key(raw[i])
        if i>=256 and h not in used:
            fresh.append(dict(id=int(i),sha256=h))
            used.add(h)
        if len(fresh)==37*len(NEW):
            break
    assert len(fresh)==37*len(NEW)
    f.common.freeze(OUT/"images.json",fresh)
    def extract(rows):
        assert all(key(raw[row["id"]])==row["sha256"] for row in rows)
        return torch.as_tensor(raw[[r["id"] for r in rows]],device=e.DEV).float()/255
    return extract(read(p.OUT/"images.json")),extract(fresh)


@torch.no_grad()
def new_batch(rx,snr,images,link,codec,rf):
    idx=NEW.index(rx)
    first=FIRST_TX+16*idx
    support=images[37*idx:37*idx+5]
    query=images[37*idx+5:37*(idx+1)]
    roster=torch.arange(first,first+5,device=e.DEV)
    senders=torch.arange(first,first+13,device=e.DEV).repeat_interleave(32)
    obs,_,inp,fixed,anchors=f.receive(link,codec,rf,rx,snr,support,query.repeat(13,1,1,1),
                                      roster,senders,6000000+rx*1000+snr*2)
    return obs,inp,fixed,anchors,query.repeat(5,1,1,1)


def trajectory(start,correct,stops):
    states={0:start}
    taken={0:0}
    current=start
    for k in range(1,max(stops)+1):
        candidate,accepted=correct(current)
        if k in stops:
            states[k]=candidate
            taken[k]=int(accepted.sum())
        if not accepted.any() and torch.equal(current,candidate):
            for later in stops:
                if later>k:
                    states[later]=candidate
                    taken[later]=0
            break
        current=candidate
    return states,taken


@torch.no_grad()
def evaluate(rx,snr,batch,models,codec,rf,link,cuts):
    obs,inputs,fixed,anchors,pics=batch
    projected=bands.put(obs.bands,fixed)
    assert torch.equal(projected[:,0],obs.bands[:,0])
    def score(c):
        return {k:v.cpu().numpy() for k,v in f.common.scores(rf,c,anchors).items()}
    sr,sp=score(obs.bands),score(projected)
    def correct(c):
        return e.observation_guide(c,obs,link.estimator,bands,codec)
    def put(sem):
        residual=bands.cap(obs.bands,torch.cat((sem,fixed[:,6:]),1))
        c=bands.put(obs.bands,residual)
        c[:,1]=projected[:,1]
        return c
    def sem(c):
        return bands.gather(c-obs.bands,bands.pick)[:,:6]
    protect=torch.ones(8,dtype=torch.bool,device=e.DEV)
    protect[bands.pick[0]]=False
    def quality(c):
        assert torch.equal(c[:,1],projected[:,1]) and torch.equal(c[:,0,protect],obs.bands[:,0,protect])
        img=codec.decode(e.inverse(c[:160,0]))
        return (img-pics).square().mean((1,2,3)).cpu().numpy()
    stable,accepted=trajectory(projected,correct,STEPS)
    fixed_mse={k:quality(v) for k,v in stable.items()}
    n=len(obs.bands)
    for sd,net in models.items():
        result={}
        for arm,scores,method in (("original",sr,"direct"),("projected",sp,"fixed")):
            legal,fa=decision(*(scores[k] for k in ("score","valid","winner")),cuts[f"{sd}/{snr}/{method}"])
            result[arm+"_legal"]=legal
            result[arm+"_fa"]=fa
        for k in STEPS:
            result[f"fixed{k}"]=fixed_mse[k]
            result[f"fixed{k}_accepted"]=accepted[k]
        ctx=f.get_context(net,inputs,fixed,"full")
        rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        draws=torch.cat([torch.randn(2,min(64,n-j),12,32,device=e.DEV,generator=rng) for j in range(0,n,64)],1)
        values={k:[] for k in STEPS}
        counts=dict.fromkeys(STEPS,0)
        combined=[]
        for z in draws:
            raw,rf_path=p.unguided_path(net,ctx,z,p.SCHED)
            states,accepts=trajectory(put(raw[:,:6]),correct,STEPS)
            for k in STEPS:
                values[k].append(sem(states[k]))
                counts[k]+=accepts[k]
            last=None
            def guide_step(c):
                nonlocal last
                last,ok=correct(c)
                return last,ok
            guided,_=p.guided_path(net,ctx,z,p.SCHED,rf_path,put,guide_step,bands,obs)
            assert torch.equal(sem(last),guided)
            terminal,_=trajectory(last,correct,(8,))
            combined.append(sem(terminal[8]))
        for k in STEPS:
            result[f"diff{k}"]=quality(put(torch.stack(values[k]).mean(0)))
            result[f"diff{k}_accepted"]=counts[k]
        result["both"]=quality(put(torch.stack(combined).mean(0)))
        if rx in p.RX:
            with np.load(previous.OUT/"packets"/f"{sd}_{rx}_{snr}.npz") as old:
                for k in ("score","valid","winner"):
                    assert np.array_equal(old[k],sp[k])
                for a,b in (("fixed8","fixed8"),("fixed16","fixed16"),("fixed32","fixed32"),
                            ("diff8","post8"),("diff16","post16"),("both","both")):
                    assert np.array_equal(result[a],old[b+"__mse"]),(sd,rx,snr,a)
        path=OUT/"packets"/f"{sd}_{rx}_{snr}.npz"
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**result)
        os.replace(tmp,path)


def methods():
    return ["fixed"+str(k) for k in STEPS]+["diff"+str(k) for k in STEPS]+["both"]


def cost(arm):
    if arm=="both":
        return 32
    return int(arm[5:]) if arm.startswith("fixed") else 2*int(arm[4:])


def lock_selection(plan):
    tally=dict.fromkeys(methods(),0)
    for rx in p.RX:
        for snr in f.SNRS:
            for sd in f.SEEDS:
                with np.load(OUT/"packets"/f"{sd}_{rx}_{snr}.npz") as z:
                    for arm in tally:
                        tally[arm]+=int(((z[arm]<=plan["quality_mse"]) & z["projected_legal"]).sum())
    def pick(names):
        return min(names,key=lambda a:(-tally[a],cost(a),not a.startswith("fixed"),a))
    f.common.freeze(OUT/"selection.json",dict(overall=pick(tally),deterministic=pick([a for a in tally if a.startswith("fixed")]),
                diffusion=pick([a for a in tally if not a.startswith("fixed")]),development=tally,plan=digest(OUT/"plan.json")))


def main():
    (OUT/"packets").mkdir(parents=True,exist_ok=True)
    prior=read(previous.OUT/"plan.json")
    cuts=read(f.OUT/"thresholds.json")
    assert digest(f.OUT/"thresholds.json")==read(f.OUT/"lock.json")["cuts"]
    assert all(digest(f.OUT/f"weights_{sd}.pt")==sha for sd,sha in prior["frozen_weights"].items())
    plan=dict(development=p.RX,confirmation=NEW,budgets=list(STEPS),extra="8 guided + 8 terminal",
              choose="Maximize development joint count, then fewer gradient calls, then deterministic.",
              tx=FIRST_TX,hardware_seed=HW_SEED,image_seed=IMAGE_SEED,quality_mse=prior["quality_mse"],
              seeds=list(f.SEEDS),snr=list(f.SNRS),rf_cuts=digest(f.OUT/"thresholds.json"),
              previous_plan=digest(previous.OUT/"plan.json"),weights=prior["frozen_weights"],source=digest(Path(__file__)))
    f.common.freeze(OUT/"plan.json",plan)
    e.seed(72)
    old,new=image_sets()
    link=p.link_for_holdout()
    rng=np.random.default_rng(HW_SEED)
    for field,n in (("tx",FIRST_TX+16*len(NEW)),("rx",max(NEW)+1)):
        base=getattr(link,field)
        setattr(link,field,torch.cat((base,base.new_tensor(rng.normal(size=(n-len(base),12))))))
    models={sd:p.model(sd) for sd in f.SEEDS}
    codec,rf=e.load_backbones()
    for receivers,images,make_batch in ((p.RX,old,p.batch_for),(NEW,new,new_batch)):
        if receivers==NEW:
            lock_selection(plan)
        for rx in receivers:
            for snr in f.SNRS:
                if all((OUT/"packets"/f"{sd}_{rx}_{snr}.npz").exists() for sd in f.SEEDS):
                    continue
                batch=make_batch(rx,snr,images,link,codec,rf)
                evaluate(rx,snr,batch,models,codec,rf,link,cuts)
            print("Completed RX",rx,flush=True)


if __name__=="__main__":
    main()
