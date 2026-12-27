"""Pair the placement of observed-payload corrections with a fixed RF receiver."""
import hashlib
import importlib.util
import os
import pickle
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "semantic_step_guidance"
sys.path.insert(0, str(PREVIOUS))
spec = importlib.util.spec_from_file_location("pilot_guidance_study", PREVIOUS / "experiment.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
f, e, bands = p.f, p.e, p.B
OUT = HERE / "results"
NEW_RX = list(range(960, 976))
NEW_TX, HW_SEED, IMAGE_SEED = 13600, 61209961, 61209962
ARMS = ["each8", "post8", "both", "post16", "fixed8", "fixed16", "fixed32"]


def lock_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = f.read(p.OUT / "plan.json")
    for name, checksum in previous["sources"].items():
        assert e.sha(Path(name)) == checksum
    for sd in f.SEEDS:
        assert e.sha(f.OUT / f"weights_{sd}.pt") == previous["history_lock"]["weights"][str(sd)]
    assert e.sha(f.OUT / "thresholds.json") == previous["history_lock"]["cuts"]
    plan = dict(arms=ARMS, replay=p.RX, confirmation=NEW_RX, tx_start=NEW_TX,
                hardware_seed=HW_SEED, image_seed=IMAGE_SEED, schedule=p.SCHED, draws=2,
                seeds=list(f.SEEDS), snr=list(f.SNRS), quality_mse=previous["quality_mse"],
                rf_cuts=previous["historical_cuts"], selected_bands=bands.pick,
                previous_plan=e.sha(p.OUT/"plan.json"), replay_images=e.sha(p.OUT/"images.json"),
                frozen_weights=previous["history_lock"]["weights"], runner=e.sha(Path(__file__)),
                gradients_per_query=dict(each8=16, post8=16, both=32, post16=32,
                                         fixed8=8, fixed16=16, fixed32=32),
                primary="On new receivers: paired joint delivery, both vs post8; both vs post16 at equal gradient budget.",
                secondary="both vs each8; fixed RF projection with 8, 16 and 32 terminal-only steps without diffusion.",
                protocol="Same observations and frozen RF decisions. Two matched random draws. Apply 8 semantic corrections after the 8 guided reverse steps to each candidate, then average the two residuals.")
    f.common.freeze(OUT/"plan.json", plan)


def image_sets(bank):
    archive_path = Path(os.environ.get("CIFAR100_TAR", Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(archive_path) as archive:
        raw = pickle.load(archive.extractfile("cifar-100-python/test"), encoding="bytes")[b"data"].reshape(-1,3,32,32)
    def digest(pic):
        return hashlib.sha256(pic.tobytes()).hexdigest()
    replay = f.read(p.OUT/"images.json")
    used = {digest(pic) for pic in (bank.cpu().numpy()*255).round().astype(np.uint8)}
    for root in (HERE.parent, f.common.ROOT):
        for path in root.rglob("*.json"):
            if HERE in path.parents or path.stat().st_size >= 8_000_000:
                continue
            if any(word in path.stem.lower() for word in ("image", "cohort", "manifest", "content")):
                used.update(re.findall(r'"([a-f0-9]{64})"', path.read_text(encoding="utf8", errors="ignore")))
    used.update(row["sha256"] for row in replay)
    fresh = []
    for idx in np.random.default_rng(IMAGE_SEED).permutation(len(raw)):
        key = digest(raw[idx])
        if idx >= 256 and key not in used:
            fresh.append(dict(id=int(idx),sha256=key))
            used.add(key)
        if len(fresh) == 37*len(NEW_RX):
            break
    assert len(fresh)==592
    f.common.freeze(OUT/"fresh_images.json", fresh)
    def tensor(rows):
        assert all(digest(raw[row["id"]])==row["sha256"] for row in rows)
        return torch.as_tensor(raw[[row["id"] for row in rows]], device=e.DEV).float()/255
    return tensor(replay), tensor(fresh)


@torch.no_grad()
def fresh_batch(rx,snr,images,link,codec,rf):
    i=NEW_RX.index(rx)
    first=NEW_TX+16*i
    support=images[37*i:37*i+5]
    query=images[37*i+5:37*(i+1)]
    roster=torch.arange(first,first+5,device=e.DEV)
    senders=torch.arange(first,first+13,device=e.DEV).repeat_interleave(32)
    obs,_,inputs,fixed,anchors=f.receive(link,codec,rf,rx,snr,support,query.repeat(13,1,1,1),
                                         roster,senders,6000000+rx*1000+snr*2)
    return obs,inputs,fixed,anchors,query.repeat(5,1,1,1)


@torch.no_grad()
def compare(net,sd,rx,snr,batch,codec,rf,lp,link):
    obs,inputs,fixed,anchors,images=batch
    n=len(obs.bands)
    locked=bands.put(obs.bands,fixed)
    context=f.get_context(net,inputs,fixed,"full")
    rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
    draws=torch.cat([torch.randn(2,min(64,n-i),12,32,device=e.DEV,generator=rng)
                     for i in range(0,n,64)],1)
    protect=torch.ones(8,dtype=torch.bool,device=e.DEV)
    protect[bands.pick[0]]=False
    def physical(semantic):
        c=bands.put(obs.bands,bands.cap(obs.bands,torch.cat((semantic,fixed[:,6:]),1)))
        c[:,1]=locked[:,1]
        return c
    def correct(c):
        return e.observation_guide(c,obs,link.estimator,bands,codec)
    def terminal(c,stops):
        snapshots={}
        for k in range(1,max(stops)+1):
            c,_=correct(c)
            if k in stops:
                snapshots[k]=c
        return snapshots
    def semantic(c):
        return bands.gather(c-obs.bands,bands.pick)[:,:6]
    residuals={key:[] for key in ("each8","both","post8","post16")}
    for noise in draws:
        raw,rf_path=p.unguided_path(net,context,noise,p.SCHED)
        unguided=terminal(physical(raw[:,:6]),(8,16))
        last_candidate=None
        def guide_step(c):
            nonlocal last_candidate
            result=correct(c)
            last_candidate=result[0]
            return result
        guided,trace=p.guided_path(net,context,noise,p.SCHED,rf_path,physical,guide_step,bands,obs)
        assert torch.equal(semantic(last_candidate),guided) and (trace[:-1,2]>0).all()
        combined=terminal(last_candidate,(8,))[8]
        residuals["each8"].append(guided)
        residuals["both"].append(semantic(combined))
        residuals["post8"].append(semantic(unguided[8]))
        residuals["post16"].append(semantic(unguided[16]))
    outputs={k:physical(torch.stack(v).mean(0)) for k,v in residuals.items()}
    outputs.update({f"fixed{k}":c for k,c in terminal(locked,(8,16,32)).items()})
    scores=f.common.scores(rf,locked,anchors)
    result={k:v.cpu().numpy() for k,v in scores.items()}
    for key,c in outputs.items():
        assert torch.equal(c[:,1],locked[:,1])
        assert torch.equal(c[:,0,protect],obs.bands[:,0,protect])
        delta=bands.gather(c-obs.bands,bands.pick)
        assert torch.allclose(delta,bands.cap(obs.bands,delta),atol=2e-6,rtol=1e-5)
        image=codec.decode(e.inverse(c[:160,0]))
        measures=e.quality(lp,image,images)
        for metric,values in measures.items():
            assert torch.isfinite(values).all()
            result[f"{key}__{metric}"]=values.cpu().numpy()
    return result


def main():
    lock_plan()
    e.seed(72)
    bank,_=e.images()
    replay,fresh=image_sets(bank)
    link=p.link_for_holdout()
    hardware=np.random.default_rng(HW_SEED)
    for field,size in (("tx",NEW_TX+16*len(NEW_RX)),("rx",NEW_RX[-1]+1)):
        previous=getattr(link,field)
        extra=previous.new_tensor(hardware.normal(size=(size-len(previous),12)))
        setattr(link,field,torch.cat((previous,extra)))
    models={sd:p.model(sd) for sd in f.SEEDS}
    codec,rf=e.load_backbones()
    lp=e.lpips_model()
    f.common.freeze(OUT/"lock.json",dict(plan=e.sha(OUT/"plan.json"),fresh_images=e.sha(OUT/"fresh_images.json")))
    folder=OUT/"packets"
    folder.mkdir(exist_ok=True)
    for rx in p.RX+NEW_RX:
        for snr in f.SNRS:
            batch=None
            for sd,net in models.items():
                path=folder/f"{sd}_{rx}_{snr}.npz"
                if path.exists():
                    continue
                if batch is None:
                    batch=p.batch_for(rx,snr,replay,link,codec,rf) if rx in p.RX else fresh_batch(rx,snr,fresh,link,codec,rf)
                result=compare(net,sd,rx,snr,batch,codec,rf,lp,link)
                tmp=path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,**result)
                os.replace(tmp,path)
        print("Completed RX",rx,flush=True)


if __name__=="__main__":
    main()
