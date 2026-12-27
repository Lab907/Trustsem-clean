"""Compare actual condition combinations using paired noise and a common RF decision."""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import design_train as d
from design_train import OUT, ROOT, HERE, B, e, f, r, last


def image_manifest():
    raw = last.prev.read_raw()
    old_images = last.prev.extract(raw, d.read(last.OUT/"images.json"))
    used = {hashlib.sha256(x.tobytes()).hexdigest() for x in raw[:256]}
    train,_=e.images()
    used.update(hashlib.sha256(x.tobytes()).hexdigest() for x in (train.cpu().numpy()*255).round().astype(np.uint8))
    for base in [*ROOT.parent.glob("*3017"),r.ROOT]:
        for path in base.rglob("*.json"):
            if HERE in path.parents or path.stat().st_size >= 8_000_000:
                continue
            if any(w in path.stem.lower() for w in ("image","cohort","content","manifest")):
                used.update(re.findall(r'"([a-f0-9]{64})"',path.read_text(encoding="utf8",errors="ignore")))
    selected=[]
    for idx in np.random.default_rng(d.CONTENT_SEED).permutation(len(raw)):
        key=hashlib.sha256(raw[idx].tobytes()).hexdigest()
        if key not in used:
            selected.append(dict(id=int(idx),sha256=key))
            used.add(key)
        if len(selected)==37*len(d.TEST_RX):
            break
    assert len(selected)==37*len(d.TEST_RX), "Insufficient unused CIFAR test images"
    r.freeze(OUT/"images.json",selected)
    return old_images,last.prev.extract(raw,selected)


def networks(arms):
    r.ARMS=arms
    nets={}
    hashes={}
    for sd in f.SEEDS:
        models=r.new_models(sd)
        for folder in {v["folder"] for v in arms.values()}:
            path=(OUT if folder=="new_weights" else ROOT)/folder/f"weights_{sd}.pt"
            hashes[f"{folder}/{sd}"]=e.sha(path)
            assert hashes[f"{folder}/{sd}"]==d.read(path.with_suffix(".json"))["sha256"]
            states=torch.load(path,map_location=e.DEV,weights_only=True)
            for (family,arm),net in models.items():
                v=arms[arm]
                if v["folder"]==folder:
                    net.load_state_dict(states[family,v["weight_key"]])
                    net.eval().requires_grad_(False)
        nets[sd]=models
    r.freeze(OUT/"weights.json",hashes)
    return nets


@torch.no_grad()
def rx_features(obs,raw,sup,sraw,codec,rf,link,seg,stat):
    inp=e.features(obs,sup.bands,B,codec)
    pilot=link.pilot
    gains=[(value*pilot.conj()).mean(1) for value in raw[:2]]
    aligned=raw[1]*torch.exp(-1j*(gains[1]*gains[0].conj()).angle())[:,None]
    drift=torch.stack([(gains[1].abs().clamp_min(.01)/gains[0].abs().clamp_min(.01)).log(),
                       (gains[1]*gains[0].conj()).angle()],1)
    snr=10*((raw[0]+aligned).abs().square().mean(1)/4/obs.noise.clamp_min(1e-8)).log10()
    def normalize(item,signals):
        return ((e.descriptors(item,signals,pilot)-stat[0])/stat[1]).clamp(-8,8)
    desc=normalize(sup,sraw).reshape(5,5,2,128)
    bg=torch.stack((desc.mean((0,1)),desc.var(1,unbiased=True).mean(0).sqrt()),dim=1).flatten()
    bg=torch.cat((bg,bg.new_tensor([np.log1p(25),np.log1p(5),1])))
    anchors=rf(sup.bands[:,1]).reshape(5,5,-1)
    proto=anchors.mean(1)
    pred=(rf(obs.bands[:,1]) @ F.normalize(proto,dim=1).T).argmax(1)
    coarse=codec.decode(obs.payload)
    signal=torch.stack((raw[2],raw[0]),1)
    def iq(x):
        return torch.view_as_real(x).flatten(1)
    extra=dict(time_iq=iq(signal), spectrum=iq(torch.fft.fft(signal,norm="ortho")),
               symbol_rx=iq(codec.encode(coarse)), snr_rx=snr.clamp(-5,40)[:,None]/25, drift_rx=drift,
               ll2=4*F.avg_pool2d(2*coarse-1,4), layout_rx=e.layout(seg,coarse),
               semantic512=codec.encoder(coarse).flatten(1), stats256=normalize(obs,raw).flatten(1),
               background515=bg[None].expand(len(coarse),-1), prior64=stat[2].expand(len(coarse),-1),
               proto_rx=proto[pred])
    r.add_projection(extra,obs.bands,link)
    return inp,extra,anchors


@torch.no_grad()
def cell(rx,snr,tx,pics,arms,models,box,stage):
    link,codec,rf,seg,stat,lp,cuts=box
    paths={sd:OUT/stage/f"{rx}_{snr}_{sd}.npz" for sd in f.SEEDS}
    if all(path.exists() for path in paths.values()):
        return
    ids=torch.arange(tx,tx+5,device=e.DEV)
    senders=torch.arange(tx,tx+13,device=e.DEV).repeat_interleave(32)
    nonce=6000000+rx*1000+snr*2
    sup=e.acquire(link,codec.encode(pics[:5].repeat(5,1,1,1)),ids.repeat_interleave(5),rx,snr,nonce)[0]
    sraw=link.estimator.raw
    ref=pics[5:].repeat(13,1,1,1)
    obs=e.acquire(link,codec.encode(ref),senders,rx,snr,nonce+1)[0]
    raw=link.estimator.raw
    inp,extra,anchors=rx_features(obs,raw,sup,sraw,codec,rf,link,seg,stat)
    if rx==d.DEV_RX[0]:
        uk=ids[-1]+torch.arange(1,9,device=e.DEV)
        _,original,_=e.make_features(codec,rf,seg,link,stat,obs,raw,sup,sraw,ref,senders,ids,rx,snr,
                                     nonce+1,(uk,obs.bands.new_zeros(8,48)))
        r.add_projection(original,obs.bands,link)
        assert all(torch.equal(value,original[k]) for k,value in extra.items())
    c=obs.bands
    projection=extra["projection"].reshape(len(c),6,32)
    fixed=B.cap(c,torch.cat([torch.zeros_like(projection),projection],1))
    projected=B.put(c,fixed)
    protected=sorted(set(range(8))-set(B.pick[0]))
    def put(sem):
        out=B.put(c,B.cap(c,torch.cat([sem,fixed[:,6:]],1)))
        out[:,1]=projected[:,1]
        return out
    def correct(out,n):
        for _ in range(n):
            out,_=e.observation_guide(out,obs,link.estimator,B,codec)
        return out
    def image_fields(out):
        assert torch.equal(out[:,0,protected],c[:,0,protected])
        decoded=codec.decode(e.inverse(out[:,0]))[:160]
        if stage=="confirmation":
            return {k:v.cpu().numpy() for k,v in e.quality(lp,decoded,ref[:160]).items()}
        return {"mse":(decoded-ref[:160]).square().mean((1,2,3)).cpu().numpy()}
    direct=image_fields(c)
    baseline=image_fields(correct(projected,32))
    direct_rf=r.scores(rf,c,anchors)
    fixed_rf=r.scores(rf,projected,anchors)
    for sd,path in paths.items():
        if path.exists():
            continue
        fields={}
        def record(name,values):
            fields.update({name+"__"+k:v for k,v in values.items()})
        record("fixed32",baseline)
        record("direct",direct)
        for name,s in (("fixed",fixed_rf),("direct",direct_rf)):
            accept=s["valid"] & (s["score"]>cuts[f"{sd}/{snr}/{name}"])
            fields[name+"_legal"]=(accept[:160] & (s["winner"][:160]==torch.arange(5,device=e.DEV).repeat_interleave(32))).cpu().numpy()
            fields[name+"_unknown"]=accept[160:].cpu().numpy()
        if stage=="screen":
            with np.load(last.OUT/"confirmation"/f"{rx}_5_{sd}.npz") as old:
                for key,new in (("fixed32","fixed32__mse"),("legal","fixed_legal"),("unknown","fixed_unknown")):
                    assert np.array_equal(old[key],fields[new])
        rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        draws=torch.cat([torch.randn(2,min(64,len(c)-i),12,32,device=e.DEV,generator=rng)
                         for i in range(0,len(c),64)],1)
        for arm in arms:
            for family in f.FAMILIES:
                net=models[sd][family,arm]
                ctx=r.context(net,inp,extra)
                deltas=[]
                for noise in draws:
                    out=correct(put(net.read(ctx,noise)[:,:6]),16)
                    deltas.append(B.gather(out-c,B.pick)[:,:6])
                out=put(torch.stack(deltas).mean(0))
                assert torch.equal(out[:,1],projected[:,1])
                record(arm+"_"+family,image_fields(out))
        assert all(np.isfinite(v).all() for v in fields.values())
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**fields)
        os.replace(tmp,path)


def select(arms):
    counts={k:dict(diffusion=0,gaussian=0,fixed32=0) for k in arms}
    for rx in d.DEV_RX:
        for sd in f.SEEDS:
            with np.load(OUT/"screen"/f"{rx}_5_{sd}.npz") as z:
                for k,totals in counts.items():
                    for fam in totals:
                        key=(fam if fam=="fixed32" else k+"_"+fam)+"__mse"
                        totals[fam]+=int((z["fixed_legal"] & (z[key]<=last.CUT)).sum())
    for key,t in counts.items():
        t["gap"]=t["diffusion"]-max(t["fixed32"],t["gaussian"])
    def leader(order,pool):
        return min(pool,key=lambda k:tuple(-counts[k][m] for m in order)+(len(arms[k]["factors"]),k))
    grid=[k for k in arms if k.startswith("grid")]
    singles=[k for k in grid if k.count("1")==1]
    result=dict(primary=leader(("gap","diffusion"),arms),absolute=leader(("diffusion","gap"),arms),
                grid=leader(("gap","diffusion"),grid),single=leader(("gap","diffusion"),singles),
                counts=counts,plan=e.sha(OUT/"plan.json"),weights=e.sha(OUT/"weights.json"))
    r.freeze(OUT/"selection.json",result)
    return list(dict.fromkeys([result["primary"],result["absolute"],"grid00000",result["grid"],result["single"]]))


def main():
    arms=d.freeze_plan()
    for folder in ("screen","confirmation"):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    e.seed(72)
    old,fresh=image_manifest()
    models=networks(arms)
    link=last.source_link()
    last.prev.paired.extend_link(link,d.HW_SEED,d.TX+16*len(d.TEST_RX),d.TEST_RX[-1]+1)
    codec,rf=e.load_backbones()
    box=(link,codec,rf,e.segmentation(),d.historical_features(),e.lpips_model(),d.read(f.OUT/"thresholds.json"))
    r.freeze(OUT/"run_lock.json",dict(evaluator=e.sha(Path(__file__)),images=e.sha(OUT/"images.json"),
                                      weights=e.sha(OUT/"weights.json"),screen_images=e.sha(last.OUT/"images.json"),
                                      auxiliary="Also confirm the highest ranked five-axis factorial variant and the best single switch under the primary ranking.",
                                      plan=e.sha(OUT/"plan.json")))
    for i,rx in enumerate(d.DEV_RX):
        cell(rx,5,last.TX+16*i,old[37*i:37*(i+1)],arms,models,box,"screen")
        print("Screened",rx,flush=True)
    finalists=select(arms)
    r.freeze(OUT/"holdout_lock.json",dict(selected=finalists,selection=e.sha(OUT/"selection.json"),
                                          run=e.sha(OUT/"run_lock.json")))
    print("Locked finalists",finalists,flush=True)
    for i,rx in enumerate(d.TEST_RX):
        for snr in f.SNRS:
            cell(rx,snr,d.TX+16*i,fresh[37*i:37*(i+1)],finalists,models,box,"confirmation")
        print("Confirmed",rx,flush=True)


if __name__=="__main__":
    main()
