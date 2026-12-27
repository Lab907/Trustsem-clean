"""Evaluate learned Gaussian and deterministic mean on the selected receiver's frozen cohort."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from current_receiver import CurrentReceiver, study

e,f,r,B,prev = study.e,study.f,study.r,study.bands,study.previous
OLD = ROOT/"rf_projection_seven/results"
OUT = HERE/"results"


def protocol():
    original = f.read(OLD/"plan.json")
    params = f.read(ROOT/"active_method.json")
    assert B.pick == [params["semantic_targets"],params["rf_targets"]]
    paths = [Path(__file__),OLD/"plan.json",OLD/"thresholds.json",OLD/"images.json",OLD/"summary.json",
             ROOT/"current_receiver.json",Path(study.__file__),Path(prev.__file__),Path(f.__file__),
             Path(r.__file__),r.ROOT/"generators.py",r.ROOT/"physical_route/model.py",r.ROOT/"scoring.py",
             r.PREV/"full_context_results/historical_features.pt",e.SUITE/"policy.json",r.ROOT/"results/receivers.pt"]
    for sd in f.SEEDS:
        for directory in (e.SUITE,f.OUT,study.OUT):
            stem = "models" if directory==e.SUITE else "weights"
            paths.append(directory/f"{stem}_{sd}.pt")
    assert list(f.SEEDS)==original["seeds"] and list(f.SNRS)==original["snrs"]
    r.freeze(OUT/"plan.json",dict(receivers=original["fresh"],snrs=original["snrs"],seeds=original["seeds"],
        tx=original["new_tx"],hardware_seed=original["hardware_seed"],mse=original["quality_mse"],
        sources={str(p):e.sha(p) for p in paths},bands=B.pick,
        method="Primary Gaussian and separately MSE-trained deterministic conditional mean use their own full 3017 checkpoints. Same projected-receiver historical fit (108 steps), background adaptation (108 steps), two candidate slots, 16 terminal corrections each. The mean has duplicate draws; separately continue its single result to 32 sequential corrections.",
        comparison="Previously evaluated RX5200-5215, two shared-event seeds. Use archived direct, fixed32 and deployed diffusion predictions. Identical fixed RF decisions for all but direct. No validation sweep or threshold refit."))
    return original


def models(seed,bank,link,codec,rf,stat):
    # Reuse the recorded first projection adaptation for Gaussian. Train the mean
    # using that same routine from its own pre-existing full-condition checkpoint.
    first = OUT/"mean_projection"
    first.mkdir(exist_ok=True)
    with patch.multiple(f,OUT=first,VARIANTS=("full",),FAMILIES=("mean",)):
        with patch.multiple(r,ARMS={},FAMILIES=("mean",)):
            mean = f.fit_models(seed,bank,link,codec,rf)["mean","full"]
    arm_spec = {"full":dict(start="full",factors=["channel","projection","t"])}
    with patch.multiple(r,ARMS=arm_spec,FAMILIES=("gaussian",)):
        gaussian = r.new_models(seed)["gaussian","full"]
    parent = torch.load(f.OUT/f"weights_{seed}.pt",map_location=e.DEV,weights_only=True)
    gaussian.load_state_dict(parent["gaussian","full"])
    nets = {"mean":mean,"gaussian":gaussian}
    for net in nets.values():
        net.project = study.InputProjection(net.project)
        net.hide_time = True
        net.train().requires_grad_(True)
    path = OUT/f"weights_{seed}.pt"
    if path.exists():
        assert e.sha(path)==f.read(path.with_suffix(".json"))["sha256"]
        states = torch.load(path,map_location=e.DEV,weights_only=True)
        for family,net in nets.items():
            net.load_state_dict(states[family])
    else:
        opts = {k:torch.optim.AdamW(v.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for k,v in nets.items()}
        e.seed(seed+9296)
        for step in range(108):
            roster = torch.randperm(32,device=e.DEV)[:5]
            labels = torch.randint(5,(64,),device=e.DEV)
            ids = torch.randperm(4500,device=e.DEV)[:69]
            image = bank[ids[5:]]
            obs,truth,inputs,fixed,bg,anchors = prev.receive(link,codec,rf,stat,e.P["train_rx"][step%6],
                f.SNRS[(step//6)%3],bank[ids[:5]],image,roster,roster[labels],4970000+2*step)
            target = B.cap(obs.bands,B.gather(truth-obs.bands,B.pick))-fixed
            noise = torch.randn_like(target)
            t = torch.randint(e.P["diffusion_T"],(len(labels),),device=e.DEV)
            for family,net in nets.items():
                loss,pred = net.predict_training(target/net.scale,study.context(net,"background",inputs,fixed,bg),t,noise)
                coeff = B.put(obs.bands,B.cap(obs.bands,fixed+pred*net.scale))
                logits = torch.einsum("bd,kad->bka",rf(coeff[:,1]),anchors).mean(2)
                loss = loss+2*F.mse_loss(codec.decode(e.inverse(coeff[:,0])),image)+.12*F.cross_entropy(14*logits,labels)
                opt=opts[family]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
                opt.step()
        tmp=path.with_suffix(".tmp")
        torch.save({k:n.state_dict() for k,n in nets.items()},tmp)
        os.replace(tmp,path)
        r.freeze(path.with_suffix(".json"),dict(sha256=e.sha(path)))
    nets["diffusion"]=CurrentReceiver(seed).model
    return {k:n.eval().requires_grad_(False) for k,n in nets.items()}


@torch.no_grad()
def score_cell(rx,snr,tx,pics,link,codec,rf,stat,lp,nets,hashes):
    ids=torch.arange(13,device=e.DEV)+tx
    query=pics[5:].repeat(13,1,1,1)
    obs,_,inputs,fixed,bg,anchors=prev.receive(link,codec,rf,stat,rx,snr,pics[:5],query,ids[:5],
        ids.repeat_interleave(32),6000000+rx*1000+snr*2)
    c=obs.bands
    sub=obs.batch(0,160)
    projected=B.put(c,fixed)
    rf_out=r.scores(rf,projected,anchors)
    def put_sem(delta):
        joined=torch.cat((delta,fixed[:160,6:]),1)
        out=B.put(c[:160],B.cap(c[:160],joined))
        out[:,1]=projected[:160,1]
        return out
    def correct(coeff):
        for _ in range(16):
            coeff,_=e.observation_guide(coeff,sub,link.estimator,B,codec)
        assert torch.equal(coeff[:,1],projected[:160,1])
        return coeff
    for sd,group in nets.items():
        filename=f"{rx}_{snr}_{sd}.npz"
        path=OUT/"packets"/filename
        source=OLD/"fresh/test"/filename
        assert e.sha(source)==hashes[str(source)]
        if path.exists():
            continue
        values={}
        with np.load(source,allow_pickle=False) as old:
            for key,v in rf_out.items():
                np.testing.assert_array_equal(v.cpu().numpy(),old["fixed__"+key])
        def record(name,coeff):
            q=e.quality(lp,codec.decode(e.inverse(coeff[:,0])),query[:160])
            assert all(torch.isfinite(v).all() for v in q.values())
            values.update({name+"__"+k:v.cpu().numpy() for k,v in q.items()})
        generator=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        draws=torch.cat([torch.randn(2,min(64,len(c)-i),12,32,device=e.DEV,generator=generator)
                         for i in range(0,len(c),64)],1)
        for name,net in group.items():
            ctx=study.context(net,"background",inputs,fixed,bg)
            residuals=[net.read(ctx,z)[:160,:6] for z in draws]
            assert torch.equal(*residuals)==(name=="mean")
            first=correct(put_sem(residuals[0]))
            second=first if name=="mean" else correct(put_sem(residuals[1]))
            mean_delta=torch.stack([B.gather(x-c[:160],B.pick)[:,:6] for x in (first,second)]).mean(0)
            record(name,put_sem(mean_delta))
            if name=="mean":
                extended=correct(first)
                record("mean32",put_sem(B.gather(extended-c[:160],B.pick)[:,:6]))
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**values)
        os.replace(tmp,path)


def main():
    (OUT/"packets").mkdir(parents=True,exist_ok=True)
    source=protocol()
    e.seed(72)
    link=r.get_link()
    codec,rf=e.load_backbones()
    stat=study.d.historical_features()
    bank,_=e.images()
    nets={sd:models(sd,bank,link,codec,rf,stat) for sd in f.SEEDS}
    lp=e.lpips_model()
    print("All model weights frozen",flush=True)
    receivers=source["fresh"]
    with patch.object(prev.prior,"OUT",OLD),patch.object(prev.prior,"RX",receivers):
        pictures=prev.prior.fresh_images()
    link=r.get_link()
    tx=source["new_tx"]
    study.d.last.prev.paired.extend_link(link,source["hardware_seed"],tx+16*len(receivers),receivers[-1]+1)
    hashes=f.read(OLD/"summary.json")["fresh"]["sources"]
    for i,rx in enumerate(receivers):
        for snr in f.SNRS:
            score_cell(rx,snr,tx+16*i,pictures[37*i:37*i+37],link,codec,rf,stat,lp,nets,hashes)
        print("receiver",rx,flush=True)


if __name__=="__main__":
    main()
