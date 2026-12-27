"""Choose a diffusion receiver by measured latency at a fixed joint-delivery tolerance."""
import argparse
import copy
import functools
import hashlib
import json
import os
import pickle
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"results"
sys.path.insert(0,str(ROOT))
from active_receiver import ActiveReceiver
from combine_receivers import run_pair as paired
from correction_budget import sweep

f,e,B=paired.f,paired.e,paired.B
NEW=list(range(1120,1136))
TX,HW_SEED,IMAGE_SEED=17500,91271120,91271121
REPEATS=15
TOLERANCE_PP=.10


def screen_scores():
    old=f.read(sweep.OUT/"summary.json")["confirmation"]
    mix=f.read(paired.OUT/"summary.json")["replay"]["metrics"]
    scores={a:v["joint"] for a,v in old.items()}
    for name,row in mix.items():
        if name in scores:
            assert scores[name]==row["joint"]
        scores[name]=row["joint"]
    return scores


def is_diffusion(name):
    return name.startswith("diff") or name in ("both","serial","parallel")


def items(box,rx,snr,imgs,tx):
    link,codec=box
    ids=torch.arange(tx,tx+5,device=e.DEV)
    senders=torch.arange(tx,tx+13,device=e.DEV).repeat_interleave(32)
    nonce=6000000+rx*1000+snr*2
    sup=e.acquire(link,codec.encode(imgs[:5].repeat(5,1,1,1)),ids.repeat_interleave(5),rx,snr,nonce)[0]
    obs=e.acquire(link,codec.encode(imgs[5:].repeat(13,1,1,1)),senders,rx,snr,nonce+1)[0]
    return obs,sup.bands,ids.tolist()


def read_raw():
    archive=Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(archive) as data:
        return pickle.load(data.extractfile("cifar-100-python/test"),encoding="bytes")[b"data"].reshape(-1,3,32,32)


def extract(raw,rows):
    assert all(hashlib.sha256(raw[row["id"]].tobytes()).hexdigest()==row["sha256"] for row in rows)
    return torch.as_tensor(raw[[row["id"] for row in rows]],device=e.DEV).float()/255


def link_for_screen():
    link=sweep.p.link_for_holdout()
    paired.extend_link(link,sweep.HW_SEED,sweep.FIRST_TX+16*len(sweep.NEW),max(sweep.NEW)+1)
    return link


@torch.no_grad()
def predict(receiver, observed, supports, roster, snr, sampling_seed, names, cuts):
    """Share identical computations only when multiple arms are evaluated together."""
    c=observed.bands
    anchors=receiver.rf(supports[:,1]).reshape(5,5,-1)
    projected=fixed=None
    if any(a!="original" for a in names):
        extras={}
        f.common.add_projection(extras,c,receiver.link)
        direction=extras["projection"].reshape(len(c),6,32)
        fixed=B.cap(c,torch.cat((torch.zeros_like(direction),direction),1))
        projected=B.put(c,fixed)

    def correct(start,count):
        for _ in range(count):
            start,_=e.observation_guide(start,observed,receiver.link.estimator,B,receiver.codec)
        return start
    def put(delta):
        x=B.put(c,B.cap(c,torch.cat((delta,fixed[:,6:]),1)))
        x[:,1]=projected[:,1]
        return x
    def sem(x):
        return B.gather(x-c,B.pick)[:,:6]

    restored={}
    if "original" in names:
        restored["original"]=c
    fixed_steps={int(a[5:]) for a in names if a.startswith("fixed")}
    if "parallel" in names:
        fixed_steps.add(32)
    x=projected
    last=0
    for k in sorted(fixed_steps):
        x=correct(x,k-last)
        restored["fixed"+str(k)]=x
        last=k
    if any(is_diffusion(a) for a in names):
        local,*background=e.features(observed,supports,B,receiver.codec)
        ctx=f.get_context(receiver.model,(local+fixed,*background),fixed,"full")
        rng=torch.Generator(device=c.device).manual_seed(sampling_seed)
        noise=torch.cat([torch.randn(2,min(64,len(c)-i),12,32,device=c.device,generator=rng) for i in range(0,len(c),64)],1)
        stops={int(a[4:]) for a in names if a.startswith("diff")}
        if "serial" in names or "parallel" in names:
            stops.add(16)
        chunks={k:[] for k in stops}
        guided=[]
        for draw in noise:
            if "both" in names:
                raw,rf_path=sweep.p.unguided_path(receiver.model,ctx,draw,sweep.p.SCHED)
                final=None
                def step(candidate):
                    nonlocal final
                    final,ok=e.observation_guide(candidate,observed,receiver.link.estimator,B,receiver.codec)
                    return final,ok
                sweep.p.guided_path(receiver.model,ctx,draw,sweep.p.SCHED,rf_path,put,step,B,observed)
                guided.append(sem(correct(final,8)))
            else:
                raw=receiver.model.read(ctx,draw)
            x=put(raw[:,:6])
            last=0
            for k in sorted(stops):
                x=correct(x,k-last)
                chunks[k].append(sem(x))
                last=k
        for k,values in chunks.items():
            restored["diff"+str(k)]=put(torch.stack(values).mean(0))
        if guided:
            restored["both"]=put(torch.stack(guided).mean(0))
        if "serial" in names:
            restored["serial"]=correct(restored["diff16"],32)
        if "parallel" in names:
            restored["parallel"]=put((sem(restored["diff16"])+sem(restored["fixed32"]))/2)
    scores={}
    output={}
    for arm in names:
        branch="direct" if arm=="original" else "fixed"
        if branch not in scores:
            scores[branch]=f.common.scores(receiver.rf,c if arm=="original" else projected,anchors)
        s=scores[branch]
        threshold=cuts[branch]
        output[arm]=dict(image=receiver.codec.decode(e.inverse(restored[arm][:,0])),score=s["score"],valid=s["valid"],
                         accepted=s["valid"]&(s["score"]>threshold),winner_index=s["winner"],threshold=threshold,
                         matched_identity=[roster[i] for i in s["winner"].tolist()])
    return output


def stratum(seed,snr):
    cuts=f.read(f.OUT/"thresholds.json")
    return {b:cuts[f"{seed}/{snr}/{b}"] for b in ("direct","fixed")}


def freeze_plan():
    (OUT/"packets").mkdir(parents=True,exist_ok=True)
    scores=screen_scores()
    cutoff=max(v for a,v in scores.items() if is_diffusion(a))-int(15360*TOLERANCE_PP/100)
    eligible=[a for a,v in scores.items() if is_diffusion(a) and v>=cutoff]
    plan=dict(required="diffusion",metric="correct ID, RF accepted, image MSE at historical quality threshold",
              screening="RX1008–1023; same archived packets for the sweep and the fusion study",
              tolerance_pp=TOLERANCE_PP,screen_joint=scores,eligible=sorted(eligible),min_joint=cutoff,
              cost_rule="minimum warm batch-1 wall-clock median among eligible, then batch-16 median; models and observed tensors already on GPU",
              batches=[1,16],warmup_per_method=3,repeats=REPEATS,order_seed=120898,
              confirmation=NEW,tx=TX,hardware_seed=HW_SEED,image_seed=IMAGE_SEED,seeds=list(f.SEEDS),snr=list(f.SNRS),
              quality_mse=f.read(sweep.OUT/"plan.json")["quality_mse"],source=sweep.digest(Path(__file__)),
              thresholds_sha256=sweep.digest(f.OUT/"thresholds.json"),cohort_sha256=sweep.digest(sweep.OUT/"images.json"))
    f.common.freeze(OUT/"plan.json",plan)
    return plan


@torch.no_grad()
def benchmark(plan):
    if (OUT/"selection.json").is_file():
        return f.read(OUT/"selection.json")["selected"]
    names=sorted(set(plan["eligible"])|{"original","fixed24","fixed32","diff8","diff16","both","serial","parallel"})
    model=ActiveReceiver(f.SEEDS[0])
    snr=15
    cuts=stratum(f.SEEDS[0],snr)
    rows=f.read(sweep.OUT/"images.json")[:37*2]
    pics=extract(read_raw(),rows)
    link=link_for_screen()
    cohorts=[items((link,model.codec),sweep.NEW[i],snr,pics[37*i:37*(i+1)],sweep.FIRST_TX+16*i) for i in range(2)]
    raw={str(n):{a:[] for a in names} for n in plan["batches"]}
    rng=np.random.default_rng(plan["order_seed"])
    for n in plan["batches"]:
        for rep in range(-plan["warmup_per_method"],REPEATS):
            obs,sup,ids=cohorts[rep%2]
            pos=(73*(rep+3))%(len(obs.bands)-n+1)
            sample=obs.batch(pos,pos+n)
            seed=31000+rep
            for arm in rng.permutation(names):
                if arm.startswith("diff"):
                    trial=copy.copy(model)
                    trial.corrections=int(arm[4:])
                    call=functools.partial(trial.receive,sample,sup,ids,snr,seed)
                else:
                    call=functools.partial(predict,model,sample,sup,ids,snr,seed,[arm],cuts)
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                result=call()
                torch.cuda.synchronize()
                ms=(time.perf_counter_ns()-start)/1e6
                if rep>=0:
                    raw[str(n)][arm].append(ms)
                del result
    medians={str(n):{a:float(np.median(raw[str(n)][a])) for a in names} for n in plan["batches"]}
    selected=min(plan["eligible"],key=lambda a:(medians["1"][a],medians["16"][a],a))
    f.common.freeze(OUT/"timing.json",dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),samples_ms=raw,median_ms=medians))
    f.common.freeze(OUT/"selection.json",dict(selected=selected,plan=sweep.digest(OUT/"plan.json"),timing=sweep.digest(OUT/"timing.json")))
    print("Frozen selection:",selected,medians["1"][selected],flush=True)
    return selected


def confirmation_images():
    path=OUT/"images.json"
    raw=read_raw()
    if not path.exists():
        bank,_=e.images()
        used={hashlib.sha256(x.tobytes()).hexdigest() for x in (bank.cpu().numpy()*255).round().astype(np.uint8)}
        for study in (ROOT,f.common.ROOT):
            for old in study.rglob("*.json"):
                if HERE in old.parents or old.stat().st_size>=8_000_000:
                    continue
                if any(word in old.stem.lower() for word in ("image","manifest","content","cohort")):
                    used.update(re.findall(r'"([a-f0-9]{64})"',old.read_text(encoding="utf8",errors="ignore")))
        rows=[]
        for idx in np.random.default_rng(IMAGE_SEED).permutation(len(raw)):
            h=hashlib.sha256(raw[idx].tobytes()).hexdigest()
            if idx>=256 and h not in used:
                rows.append(dict(id=int(idx),sha256=h))
                used.add(h)
            if len(rows)==37*len(NEW):
                break
        assert len(rows)==592
        f.common.freeze(path,rows)
    return extract(raw,f.read(path))


@torch.no_grad()
def confirm(selected):
    names=list(dict.fromkeys(["original","fixed24","fixed32","diff8","diff16","diff32","serial","parallel",selected]))
    imgs=confirmation_images()
    link=link_for_screen()
    paired.extend_link(link,paired.HW_SEED,paired.FIRST_TX+16*len(paired.NEW),max(paired.NEW)+1)
    paired.extend_link(link,HW_SEED,TX+16*len(NEW),max(NEW)+1)
    models={sd:ActiveReceiver(sd) for sd in f.SEEDS}
    codec=models[f.SEEDS[0]].codec
    lp=e.lpips_model()
    f.common.freeze(OUT/"validation_lock.json",dict(selection=sweep.digest(OUT/"selection.json"),images=sweep.digest(OUT/"images.json"),compare=names))
    for i,rx in enumerate(NEW):
        pics=imgs[i*37:(i+1)*37]
        for snr in f.SNRS:
            obs,sup,ids=items((link,codec),rx,snr,pics,TX+16*i)
            for sd,model in models.items():
                path=OUT/"packets"/f"{sd}_{rx}_{snr}.npz"
                if path.exists():
                    continue
                seed=sd*10000+rx*100+snr
                results=predict(model,obs,sup,ids,snr,seed,names,stratum(sd,snr))
                if i in (0,len(NEW)-1):
                    audited=copy.copy(model)
                    if selected.startswith("diff"):
                        audited.corrections=int(selected[4:])
                        active=audited.receive(obs,sup,ids,snr,seed)
                        for field in ("score","valid","winner_index","accepted","image"):
                            assert torch.equal(results[selected][field],active[field])
                out={}
                for a,r in results.items():
                    quality=e.quality(lp,r["image"][:160],pics[5:].repeat(5,1,1,1))
                    for k in ("score","valid","accepted","winner_index"):
                        out[a+"__"+k]=r[k].cpu().numpy()
                    for k,t in quality.items():
                        out[a+"__"+k]=t.cpu().numpy()
                tmp=path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,**out)
                os.replace(tmp,path)
        print("Completed RX",rx,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--only-benchmark",action="store_true")
    args=parser.parse_args()
    e.seed(72)
    selected=benchmark(freeze_plan())
    if not args.only_benchmark:
        confirm(selected)
