"""Scan checkpoint durations on fixed validation packets with the production losses."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAB = ROOT.parents[2] / "dual_wavelet_lab"
sys.path[:0] = [str(ROOT), str(LAB)]
from time_background import run_factorial as st
from compact_inputs.model import CompactGenerator
from foundation import Identity, load_backbones
from radio import Codec, Link, DEV, P, images, inverse, seed

OUT = HERE/"results"
CFG = json.loads((HERE/"protocol.json").read_text(encoding="utf8"))


def write_json(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT/name
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    os.replace(temp,target)


def save_weights(model, path):
    temp = path.with_suffix(".tmp")
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp)
    os.replace(temp,path)


def minimum(rows, column):
    row=min(rows,key=lambda r:(r[column],r["step"]))
    return {"step":row["step"],"loss":row[column]}


def curve_summary(rows):
    return {key:minimum(rows,key) for key in rows[0] if key!="step"}


def identity_terms(model, observed, target, tx, domain):
    h, ref = model(observed),model(target)
    ce = F.cross_entropy(16*h@F.normalize(model.centers,dim=1).T,tx)
    pair = (1-(h*ref).sum(1)).mean()
    cov = ((h-h.mean(0)).T@(domain-domain.mean(0))/len(tx)).square().sum()
    return dict(ce=ce,pair=pair,cov=cov,total=ce+.5*pair+6*cov)


def codec_terms(model, link, picture, tx, rx, snr, nonce):
    z = model.encode(picture)
    obs,_,_ = link.packet(z,tx,rx,snr,nonce)
    noisy = F.mse_loss(model.decode(inverse(obs[:,0])),picture)
    clean = F.mse_loss(model.decode(z),picture)
    return dict(noisy=noisy,clean=clean,total=noisy+.25*clean)


@torch.no_grad()
def backbone_validation(stage,model,bank,link):
    idx=torch.arange(192,device=DEV)
    tx,rx=idx%32,16+idx//32
    values=[]
    for j,snr in enumerate(CFG["snr_db"]):
        snrs=torch.full_like(tx,snr).float()
        if stage=="codec":
            loss=codec_terms(model,link,bank[5200+j*192+idx],tx,rx,snrs,9000450+j)
        else:
            obs,ref,_=link.packet(link.pilot.expand(len(tx),-1),tx,rx,snrs,9000450+j)
            loss=identity_terms(model,obs[:,1],ref[:,1],tx,F.one_hot(rx-16,6).float())
        values.append({k:float(v) for k,v in loss.items()})
    return {k:float(np.mean([v[k] for v in values])) for k in values[0]}


def backbones():
    seed(P["base_seed"])
    bank,_=images()
    link=Link()
    codec,rf=Codec().to(DEV),Identity().to(DEV)
    # Extending codec training must not change the random packets in RF training.
    rng_at_original_transition=None
    for stage,model,lr in (("codec",codec,.0015),("rf",rf,.001)):
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
        grid=CFG[f"{stage}_grid"]
        rows=[]
        best=float("inf")
        for n in range(grid["end"]+1):
            if stage=="codec" and n==P["codec_steps"]:
                rng_at_original_transition=(torch.get_rng_state(),torch.cuda.get_rng_state() if DEV.type=="cuda" else None)
            if n%grid["step"]==0:
                row=dict(step=n,**backbone_validation(stage,model,bank,link))
                rows.append(row)
                if row["total"]<best:
                    best=row["total"]
                    save_weights(model,OUT/f"{stage}.pt")
                if n%500==0:
                    print(stage,n,round(best,7),flush=True)
            if n==grid["end"]:
                break
            if stage=="codec":
                b=P["batch"]
                pic=bank[torch.randint(0,4500,(b,),device=DEV)]
                snr=torch.randint(5,26,(b,),device=DEV).float()
                tx=torch.randint(32,(b,),device=DEV)
                rx=torch.randint(10,16,(b,),device=DEV)
                loss=codec_terms(model,link,pic,tx,rx,snr,70000+n)
            else:
                tx=torch.randperm(32,device=DEV)[:16].repeat(4)
                rx=torch.randint(10,16,tx.shape,device=DEV)
                snr=torch.randint(5,26,tx.shape,device=DEV).float()
                obs,ref,_=link.packet(link.pilot.expand(len(tx),-1),tx,rx,snr,100000+n)
                loss=identity_terms(model,obs[:,1],ref[:,1],tx,F.one_hot(rx-10,6).float())
            optimizer.zero_grad(set_to_none=True)
            loss["total"].backward()
            optimizer.step()
        write_json(stage+".json",dict(rows=rows,best=curve_summary(rows),sha256=st.e.sha(OUT/f"{stage}.pt")))
        if stage=="codec":
            torch.set_rng_state(rng_at_original_transition[0])
            if DEV.type=="cuda":
                torch.cuda.set_rng_state(rng_at_original_transition[1])


def selected_backbones():
    codec,rf=load_backbones()
    for model,name in ((codec,"codec"),(rf,"rf")):
        model.load_state_dict(torch.load(OUT/f"{name}.pt",map_location=DEV,weights_only=True))
    return codec,rf


@torch.no_grad()
def validation_cases(bank,codec,rf,link,stat):
    cases=[]
    for i in range(18):
        roster=(torch.arange(5,device=DEV)+3*i)%32
        labels=torch.arange(20,device=DEV)%5
        start=5200+25*i
        picture=bank[start+5:start+25]
        obs,truth,inputs,fixed,bg,anchors=st.previous.receive(link,codec,rf,stat,16+i//3,
            CFG["snr_db"][i%3],bank[start:start+5],picture,roster,roster[labels],9010010+2*i)
        desired=st.bands.cap(obs.bands,st.bands.gather(truth-obs.bands,st.bands.pick))-fixed
        generator=torch.Generator(device=DEV).manual_seed(9020000+i)
        noise=torch.randn(desired.shape,device=DEV,generator=generator)
        t=(torch.arange(len(labels),device=DEV)*3+i)%60
        cases.append((obs,inputs,fixed,bg,anchors,picture,labels,desired,noise,t))
    return cases


def diffusion_terms(net,codec,rf,obs,inputs,fixed,bg,anchors,picture,labels,desired,noise,t):
    velocity,pred=net.predict_training(desired/net.scale,st.context(net,"background",inputs,fixed,bg),t,noise)
    c=st.bands.put(obs.bands,st.bands.cap(obs.bands,fixed+pred*net.scale))
    mse=F.mse_loss(codec.decode(inverse(c[:,0])),picture)
    logits=torch.einsum("bd,kad->bka",rf(c[:,1]),anchors).mean(2)
    ce=F.cross_entropy(14*logits,labels)
    return dict(velocity=velocity,image=mse,identity=ce,total=velocity+2*mse+.12*ce)


def diffusion():
    seed(72)
    codec,rf=selected_backbones()
    bank,_=images()
    link,stat=st.r.get_link(),st.d.historical_features()
    cases=validation_cases(bank,codec,rf,link,stat)
    step_dir=OUT/"candidates"
    step_dir.mkdir(exist_ok=True)
    by_seed={}
    grid=CFG["diffusion_grid"]
    for sd in CFG["seeds"]:
        seed(sd)
        net=st.time_study.ActiveReceiver(sd).model
        net.project=st.InputProjection(net.project)
        net.hide_time=True
        net.train().requires_grad_(True)
        opt=torch.optim.AdamW(net.parameters(),lr=.00035,fused=DEV.type=="cuda")
        seed(sd+9296)
        rows=[]
        for n in range(grid["end"]+1):
            if n%grid["step"]==0:
                with torch.no_grad():
                    losses=[diffusion_terms(net,codec,rf,*case) for case in cases]
                    row={k:float(torch.stack([v[k] for v in losses]).double().mean()) for k in losses[0]}
                    rows.append(dict(step=n,**row))
                    # Constructing a compact network initializes temporary weights. Preserve RNG for training.
                    with torch.random.fork_rng(devices=[DEV.index or 0] if DEV.type=="cuda" else []):
                        save_weights(CompactGenerator(net,False),step_dir/f"model_{sd}_{n}.pt")
                if n%108==0:
                    print("diffusion",sd,n,round(row["total"],6),flush=True)
            if n==grid["end"]:
                break
            with torch.no_grad():
                roster=torch.randperm(32,device=DEV)[:5]
                labels=torch.randint(5,(64,),device=DEV)
                idx=torch.randperm(4500,device=DEV)[:69]
                picture=bank[idx[5:]]
                obs,truth,inputs,fixed,bg,anchors=st.previous.receive(link,codec,rf,stat,P["train_rx"][n%6],
                    CFG["snr_db"][(n//6)%3],bank[idx[:5]],picture,roster,roster[labels],4970000+2*n)
                desired=st.bands.cap(obs.bands,st.bands.gather(truth-obs.bands,st.bands.pick))-fixed
                noise=torch.randn_like(desired)
                t=torch.randint(P["diffusion_T"],(len(labels),),device=DEV)
            loss=diffusion_terms(net,codec,rf,obs,inputs,fixed,bg,anchors,picture,labels,desired,noise,t)
            opt.zero_grad(set_to_none=True)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
            opt.step()
        by_seed[str(sd)]=dict(rows=rows,best=curve_summary(rows))
    rows=[]
    for v,w in zip(*(d["rows"] for d in by_seed.values())):
        rows.append({k:v[k] if k=="step" else (v[k]+w[k])/2 for k in v})
    write_json("diffusion.json",dict(by_seed=by_seed,rows=rows,best=curve_summary(rows)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("backbones","diffusion","both"))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    if stage in ("backbones","both"):
        backbones()
    if stage in ("diffusion","both"):
        diffusion()
