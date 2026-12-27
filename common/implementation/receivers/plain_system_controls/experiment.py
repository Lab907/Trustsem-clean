"""Plain conditional baselines on the frozen RX5200-5215 cohort."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from semantic_model_controls import evaluate as previous

e, r, f, B, study = previous.e, previous.r, previous.f, previous.B, previous.study
SOURCE = previous.OLD
OUT = HERE/"results"
FAMILIES = ("mean", "gaussian")


@torch.no_grad()
def observe(link, codec, rf, stat, rx, snr, support_images, query_images, roster, senders, nonce):
    support = e.acquire(link, codec.encode(support_images.repeat(5,1,1,1)),
                        roster.repeat_interleave(5), rx, snr, nonce)[0]
    desc = ((e.descriptors(support,link.estimator.raw,link.pilot)-stat[0])/stat[1]).clamp(-8,8).reshape(5,5,2,128)
    bg = torch.stack((desc.mean((0,1)),desc.var(1,unbiased=True).mean(0).sqrt()),1).flatten()
    bg = torch.cat((bg,bg.new_tensor([np.log1p(25),np.log1p(5),1])))
    obs,truth = e.acquire(link,codec.encode(query_images),senders,rx,snr,nonce+1)
    native = e.features(obs,support.bands,B,codec)
    assert torch.equal(native[0],B.gather(obs.bands,B.pick))
    return obs,truth,native,bg,rf(support.bands[:,1]).reshape(5,5,-1)


def context(model, native, bg):
    cond = model.context(native,"full")
    if bg is not None:
        extra = F.pad(bg,(0,29)).reshape(1,17,32).expand(len(cond),-1,-1)
        cond = torch.cat((cond,extra),1)
    return cond


def train(sd,bank,link,codec,rf,stat):
    path = OUT/f"weights_{sd}.pt"
    with patch.multiple(r,ARMS={"full":dict(start="full",factors=["channel"])},FAMILIES=FAMILIES):
        models = {name:m for (name,_),m in r.new_models(sd).items()}
    if path.exists():
        assert e.sha(path)==f.read(path.with_suffix(".json"))["sha256"]
        weights = torch.load(path,map_location=e.DEV,weights_only=True)
        for name,net in models.items():
            net.project=study.InputProjection(net.project)
            net.load_state_dict(weights[name])
    else:
        for phase,(episode_seed,nonce) in enumerate(((sd+3107,4810000),(sd+9296,4970000))):
            for net in models.values():
                if phase:
                    net.project=study.InputProjection(net.project)
                net.train().requires_grad_(True)
            opts={k:torch.optim.AdamW(n.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for k,n in models.items()}
            e.seed(episode_seed)
            for i in range(108):
                ids=torch.randperm(32,device=e.DEV)[:5]
                y=torch.randint(5,(64,),device=e.DEV)
                idx=torch.randperm(4500,device=e.DEV)[:69]
                x=bank[idx[5:]]
                obs,truth,native,bg,anchors=observe(link,codec,rf,stat,e.P["train_rx"][i%6],
                    f.SNRS[(i//6)%3],bank[idx[:5]],x,ids,ids[y],nonce+2*i)
                target=B.cap(obs.bands,B.gather(truth-obs.bands,B.pick))
                eps=torch.randn_like(target)
                t=torch.randint(e.P["diffusion_T"],(len(y),),device=e.DEV)
                for name,m in models.items():
                    obj,est=m.predict_training(target/m.scale,context(m,native,bg if phase else None),t,eps)
                    coeff=B.put(obs.bands,B.cap(obs.bands,est*m.scale))
                    logits=torch.einsum("bd,kad->bka",rf(coeff[:,1]),anchors).mean(2)
                    loss=obj+2*F.mse_loss(codec.decode(e.inverse(coeff[:,0])),x)+.12*F.cross_entropy(14*logits,y)
                    opt=opts[name]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
                    opt.step()
            print("Historical training",sd,phase+1,flush=True)
        tmp=path.with_suffix(".tmp")
        torch.save({k:n.state_dict() for k,n in models.items()},tmp)
        os.replace(tmp,path)
        r.freeze(path.with_suffix(".json"),dict(sha256=e.sha(path),updates=216))
    return {k:n.eval().requires_grad_(False) for k,n in models.items()}


@torch.no_grad()
def evaluate(stage,rx,snr,images,roster,unknown,link,codec,rf,stat,lp,nets,hashes):
    query=images[5:].repeat(13,1,1,1)
    senders=torch.cat((roster,unknown)).repeat_interleave(32)
    obs,_,native,bg,anchors=observe(link,codec,rf,stat,rx,snr,images[:5],query,roster,senders,6000000+rx*1000+2*snr)
    c=obs.bands
    direct=r.scores(rf,c,anchors)
    protected=torch.ones((2,8),device=e.DEV,dtype=torch.bool)
    for side,selected in enumerate(B.pick):
        protected[side,selected]=False
    for sd,families in nets.items():
        path=OUT/stage/f"{rx}_{snr}_{sd}.npz"
        if path.exists():
            continue
        rng=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        draws=torch.cat([torch.randn(2,min(64,len(c)-i),12,32,generator=rng,device=e.DEV)
                         for i in range(0,len(c),64)],1)
        values={"direct__"+k:x.cpu().numpy() for k,x in direct.items()}
        if stage=="test":
            ref=SOURCE/"fresh/test"/path.name
            assert e.sha(ref)==hashes[str(ref)]
            with np.load(ref) as old:
                for key,val in values.items():
                    np.testing.assert_array_equal(val,old[key])
                direct_mse=(codec.decode(e.inverse(c[:160,0]))-query[:160]).square().mean((1,2,3)).cpu().numpy()
                np.testing.assert_allclose(direct_mse,old["direct__mse"],rtol=1e-6,atol=2e-7)
        for family,m in families.items():
            cond=context(m,native,bg)
            a,b=[B.cap(c,m.read(cond,z)) for z in draws]
            assert torch.equal(a,b)==(family=="mean")
            corrected=B.put(c,(a+b)/2)
            assert torch.equal(corrected[:,protected],c[:,protected])
            metrics=r.scores(rf,corrected,anchors)
            if stage=="test":
                im=codec.decode(e.inverse(corrected[:160,0]))
                metrics.update(e.quality(lp,im,query[:160]))
            for k,val in metrics.items():
                assert torch.isfinite(val).all()
                values[family+"__"+k]=val.cpu().numpy()
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**values)
        os.replace(tmp,path)


def calibrate():
    cuts={}
    for sd in f.SEEDS:
        for snr in f.SNRS:
            for method in ("direct",*FAMILIES):
                ranks=[]
                for rx in f.FIT:
                    with np.load(OUT/"fit"/f"{rx}_{snr}_{sd}.npz") as z:
                        scores=z[method+"__score"][160:][z[method+"__valid"][160:]]
                        ranks.append(float(np.partition(scores,-6)[-6]))
                cuts[f"{sd}/{snr}/{method}"]=max(ranks)
    ref=f.read(SOURCE/"thresholds.json")
    assert all(ref[k]==val for k,val in cuts.items() if k.endswith("/direct"))
    return cuts


def run():
    orig=f.read(SOURCE/"plan.json")
    for dest in ("fit","test"):
        (OUT/dest).mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),SOURCE/"images.json",SOURCE/"plan.json",SOURCE/"thresholds.json",SOURCE/"summary.json",
           previous.OUT/"summary.json",
           e.SUITE/"policy.json",*[e.SUITE/f"models_{sd}.pt" for sd in f.SEEDS]]
    r.freeze(OUT/"plan.json",dict(seeds=list(f.SEEDS),snrs=list(f.SNRS),fit=f.FIT,test=orig["fresh"],
        quality_mse=orig["quality_mse"],bands=B.pick,hardware=orig["hardware_seed"],tx=orig["new_tx"],
        primary="Replace semantic generator, leave RF at direct input in the two plain baselines. Full system and direct rows use the published predictions.",
        secondary="Permit independent baseline predictions for both branches; fit each learned RF method on the four historical receivers using the original rule.",
        training="From each family's pre-projection full base. Same two 108-step historical stages, same episode seeds, targets from unprojected observations, background 515 in stage 2. No RF projection input/output or observation correction.",
        hashes={str(p):e.sha(p) for p in files}))
    e.seed(72)
    codec,rf=e.load_backbones()
    stat=study.d.historical_features()
    bank,_=e.images()
    lp=e.lpips_model()
    link=r.get_link()
    nets={sd:train(sd,bank,link,codec,rf,stat) for sd in f.SEEDS}
    fit=e.CFG["fit"]
    images=torch.cat((bank[fit["support"]:fit["support"]+5],bank[fit["query"]:fit["query"]+32]))
    for rx in f.FIT:
        for snr in f.SNRS:
            evaluate("fit",rx,snr,images,torch.arange(5,device=e.DEV)+fit["known"],
                     torch.arange(8,device=e.DEV)+fit["unknown"],link,codec,rf,stat,lp,nets,{})
    r.freeze(OUT/"thresholds.json",calibrate())
    print("Historical gates frozen",flush=True)
    receivers=orig["fresh"]
    with patch.multiple(previous.prev.prior,OUT=SOURCE,RX=receivers):
        images=previous.prev.prior.fresh_images()
    link=r.get_link()
    study.d.last.prev.paired.extend_link(link,orig["hardware_seed"],orig["new_tx"]+16*len(receivers),receivers[-1]+1)
    hashes=f.read(SOURCE/"summary.json")["fresh"]["sources"]
    for i,rx in enumerate(receivers):
        ids=torch.arange(13,device=e.DEV)+orig["new_tx"]+16*i
        for snr in f.SNRS:
            evaluate("test",rx,snr,images[37*i:37*i+37],ids[:5],ids[5:],link,codec,rf,stat,lp,nets,hashes)
        print("Evaluated",rx,flush=True)


if __name__=="__main__":
    no_projection=patch.object(r,"add_projection",side_effect=AssertionError("Projection used by a plain arm"))
    no_gdp=patch.object(e,"observation_guide",side_effect=AssertionError("GDP used by a plain arm"))
    with no_projection, no_gdp:
        run()
