"""Matched historical adaptation, development selection, then frozen evaluation."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"projected_rf_diffusion"),str(ROOT)]
from receiver import f,study
from projected_rf_diffusion import holdout
from projected_rf_diffusion import evaluate as first
from compact_inputs.factory import FULL_LOCK,original,sha
from compact_inputs.model import CompactGenerator,training_context

OUT=HERE/"results"
ARMS=("original","full108","drop7","drop57","drop7_refit","drop57_refit")
TRAINED=("full108","drop7_refit","drop57_refit")
NEW_RX=list(range(19300,19316))
NEW_TX,NEW_HW,IMAGE_SEED=360000,1728311,1728312
MARGINS=dict(joint_pp=0.10,psnr_db=0.03,rf_mse_relative=0.02)


def save(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    os.replace(temp,path)


def lock_plan():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[FULL_LOCK,HERE/"experiment.py",HERE/"model.py",HERE/"factory.py"]
    f.common.freeze(OUT/"plan.json",dict(arms=list(ARMS),seeds=list(f.SEEDS),snrs=list(f.SNRS),steps=108,
        development=holdout.RECEIVERS,confirmation=NEW_RX,tx=NEW_TX,hardware=NEW_HW,image_seed=IMAGE_SEED,
        limits=MARGINS,quality_mse=study.d.last.CUT, hashes={str(p):sha(p) for p in paths},
        rule="On development prefer the fewest inputs meeting absolute joint loss <=0.10 percentage points, mean PSNR loss <=0.03 dB, and mean legal RF MSE increase <=2% relative to original and the equally adapted full model (for 108-step arms). Within width choose highest joint count, then lowest RF MSE. Confirm ONLY that selected candidate against the same references on new receivers, with identical RF decisions. Criteria are empirical engineering tolerances."))


def model_for(base,arm):
    if arm in ("original","full108"):
        return copy.deepcopy(base.model)
    return CompactGenerator(base.model,keep_channel=arm.startswith("drop7"))


def train(seed,bank):
    e=study.e
    base=original(seed)
    nets={arm:model_for(base,arm).train().requires_grad_(True) for arm in TRAINED}
    marker=OUT/f"trained_{seed}.json"
    if marker.is_file():
        checks=f.read(marker)
        assert all(sha(OUT/key)==val for key,val in checks.items())
        return
    opts={key:torch.optim.AdamW(net.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for key,net in nets.items()}
    e.seed(seed+29043)
    codec,rf=base.codec,base.rf
    link=f.common.get_link()
    for step in range(108):
        roster=torch.randperm(32,device=e.DEV)[:5]
        labels=torch.randint(5,(64,),device=e.DEV)
        ids=torch.randperm(4500,device=e.DEV)[:69]
        image=bank[ids[5:]]
        obs,truth,inputs,fixed,bg,anchors=study.previous.receive(link,codec,rf,base.stat,e.P["train_rx"][step%6],
            f.SNRS[(step//6)%3],bank[ids[:5]],image,roster,roster[labels],8724000+2*step)
        bands=f.BANDS
        desired=bands.cap(obs.bands,bands.gather(truth-obs.bands,bands.pick))-fixed
        eps=torch.randn_like(desired)
        t=torch.randint(e.P["diffusion_T"],(len(labels),),device=e.DEV)
        for arm,net in nets.items():
            ctx=training_context(net,inputs,fixed,bg)
            loss,pred=net.predict_training(desired/net.scale,ctx,t,eps)
            coeff=bands.put(obs.bands,bands.cap(obs.bands,fixed+pred*net.scale))
            logits=torch.einsum("bd,kad->bka",rf(coeff[:,1]),anchors).mean(2)
            loss=loss+2*F.mse_loss(codec.decode(e.inverse(coeff[:,0])),image)+.12*F.cross_entropy(14*logits,labels)
            opts[arm].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
            opts[arm].step()
        if (step+1)%36==0:
            print("trained",seed,step+1,flush=True)
    checks={}
    for arm,net in nets.items():
        path=OUT/f"{arm}_{seed}.pt"
        temp=path.with_suffix(".tmp")
        torch.save(net.state_dict(),temp)
        os.replace(temp,path)
        checks[path.name]=sha(path)
    save(marker,checks)


def load_arms(arms):
    nets={}
    for seed in f.SEEDS:
        base=original(seed)
        for arm in arms:
            receiver=copy.copy(base)
            if arm!="original":
                receiver.model=model_for(base,arm)
            if arm in TRAINED:
                path=OUT/f"{arm}_{seed}.pt"
                assert sha(path)==f.read(OUT/f"trained_{seed}.json")[path.name]
                receiver.model.load_state_dict(torch.load(path,map_location=study.e.DEV,weights_only=True))
            receiver.model.eval().requires_grad_(False)
            nets[seed,arm]=receiver
    return nets


@torch.no_grad()
def evaluate(stage,arms):
    dev=stage=="development"
    receivers=holdout.RECEIVERS if dev else NEW_RX
    directory=holdout.OUT if dev else OUT/stage
    dest=OUT/stage
    dest.mkdir(parents=True,exist_ok=True)
    with patch.multiple(first,HERE=directory,OUT=directory,NEW=receivers,IMAGE_SEED=holdout.IMAGE if dev else IMAGE_SEED):
        images=first.confirmation_images()
    nets=load_arms(arms)
    codec=next(iter(nets.values())).codec
    lp=study.e.lpips_model()
    link=f.common.get_link()
    tx=holdout.FIRST_TX if dev else NEW_TX
    first.previous.base.d.last.prev.paired.extend_link(link,holdout.HARDWARE if dev else NEW_HW,tx+16*len(receivers),receivers[-1]+1)
    for i,rx in enumerate(receivers):
        pics=images[37*i:37*i+37]
        ids=torch.arange(13,device=study.e.DEV)+tx+16*i
        for snr in f.SNRS:
            nonce=6000000+rx*1000+snr*2
            sup,_=study.e.acquire(link,codec.encode(pics[:5].repeat(5,1,1,1)),ids[:5].repeat_interleave(5),rx,snr,nonce)
            raw=link.estimator.raw
            queries=pics[5:].repeat(13,1,1,1)
            obs,truth=study.e.acquire(link,codec.encode(queries),ids.repeat_interleave(32),rx,snr,nonce+1)
            for seed in f.SEEDS:
                name=f"{rx}_{snr}_{seed}.npz"
                if (dest/name).exists():
                    continue
                bg=nets[seed,"original"].enrollment_background(sup,raw)
                args=(obs,sup.bands,ids[:5].tolist(),snr,seed*10000+rx*100+snr,bg)
                data={}
                for arm in arms:
                    ans=nets[seed,arm].receive(*args)
                    for key in ("score","accepted","winner_index","valid"):
                        v=ans[key].cpu().numpy()
                        if arm=="original":
                            data[key]=v
                        else:
                            np.testing.assert_array_equal(v,data[key])
                    q=study.e.quality(lp,ans["image"][:160],queries[:160])
                    for key in ("mse","psnr","ssim","lpips"):
                        data[arm+"_"+key]=q[key].cpu().numpy()
                    ix=f.BANDS.pick[1]
                    data[arm+"_rf_mse"]=(ans["rf_bands"][:160,ix]-truth[:160,1,ix]).double().square().mean((1,2,3)).cpu().numpy()
                    if arm=="original" and dev:
                        with np.load(holdout.OUT/"final/third"/name) as z:
                            np.testing.assert_array_equal(data["original_mse"],z["image_mse"])
                            np.testing.assert_array_equal(data["score"],z["score"])
                tmp=(dest/name).with_suffix(".tmp.npz")
                np.savez_compressed(tmp,**data)
                os.replace(tmp,dest/name)
        print(stage,rx,flush=True)


def aggregate(stage,arms):
    rx_list=holdout.RECEIVERS if stage=="development" else NEW_RX
    rows=[]
    for rx in rx_list:
        for snr in f.SNRS:
            for seed in f.SEEDS:
                with np.load(OUT/stage/f"{rx}_{snr}_{seed}.npz") as z:
                    auth=z["accepted"][:160]&(z["winner_index"][:160]==np.arange(5).repeat(32))
                    original=auth&(z["original_mse"]<=study.d.last.CUT)
                    for arm in arms:
                        good=z[arm+"_mse"]<=study.d.last.CUT
                        joint=auth&good
                        row=dict(arm=arm,rx=rx,snr=snr,seed=seed,image=int(good.sum()),joint=int(joint.sum()),
                                 legal=int(auth.sum()),unknown=int(z["accepted"][160:].sum()),
                                 gained=int((joint&~original).sum()),lost=int((original&~joint).sum()))
                        row.update({k:float(z[arm+"_"+k].mean(dtype=np.float64)) for k in ("psnr","ssim","lpips","rf_mse")})
                        rows.append(row)
    totals={}
    for arm in arms:
        part=[row for row in rows if row["arm"]==arm]
        totals[arm]={k:sum(r[k] for r in part) for k in ("image","joint","legal","unknown","gained","lost")}
        totals[arm].update({k:float(np.mean([r[k] for r in part])) for k in ("psnr","ssim","lpips","rf_mse")})
    save(OUT/stage/"metrics.json",dict(totals=totals,cells=rows))
    return totals


def acceptable(totals,arm,n):
    refs=["original","full108"] if arm in TRAINED else ["original"]
    a=totals[arm]
    for ref in refs:
        b=totals[ref]
        if (100*(b["joint"]-a["joint"])/n>MARGINS["joint_pp"] or b["psnr"]-a["psnr"]>MARGINS["psnr_db"]
                or a["rf_mse"]>b["rf_mse"]*(1+MARGINS["rf_mse_relative"])):
            return False
    return True


def main():
    mode=argparse.ArgumentParser(description=__doc__)
    mode.add_argument("stage",choices=("train","development","confirmation"))
    stage=mode.parse_args().stage
    lock_plan()
    study.e.seed(72)
    if stage=="train":
        bank,_=study.e.images()
        for seed in f.SEEDS:
            train(seed,bank)
        return
    if stage=="development":
        evaluate(stage,ARMS)
        totals=aggregate(stage,ARMS)
        options=[a for a in ARMS if a.startswith("drop") and acceptable(totals,a,len(holdout.RECEIVERS)*960)]
        if options:
            chosen=min(options,key=lambda a:(not a.startswith("drop57"),-totals[a]["joint"],totals[a]["rf_mse"],a))
        else:
            chosen="original"
        f.common.freeze(OUT/"selection.json",dict(arm=chosen,eligible=options))
        print("selected",chosen,flush=True)
        return
    selection=f.read(OUT/"selection.json")["arm"]
    arms=list(dict.fromkeys(["original","full108",selection]))
    evaluate(stage,arms)
    totals=aggregate(stage,arms)
    passed=acceptable(totals,selection,len(NEW_RX)*960)
    save(OUT/"decision.json",dict(selected=selection,passed=passed,deploy=selection if passed else "original"))
    print("confirmation",selection,passed,flush=True)


if __name__=="__main__":
    main()
