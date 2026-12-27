"""Paired 2x2 semantic input ablation, with frozen RF and the true time step."""
import hashlib
import os
import pickle
import re
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "literature_conditions"))
import experiment_conditions as prev

d, e, f, r, ev = prev.d, prev.e, prev.f, prev.r, prev.ev
OUT = HERE / "results"
RX = list(range(3840, 3856))
TX = 64000
TRIPLE = ["background515", "noise_map", "innovation", "t"]
SLOTS = {"control": ("zero", "zero"), "adjoint": ("adjoint", "zero"),
         "ellipse": ("zero", "ellipse"), "combined": ("adjoint", "ellipse")}
FROZEN = {"prior_triple": "both_background", "prior_bg": "background"}


def lock():
    OUT.mkdir(parents=True, exist_ok=True)
    r.freeze(OUT / "protocol.json", dict(
        seeds=list(f.SEEDS), rx=RX, tx_start=TX, hardware_seed=920870, image_seed=920871,
        snr=5, slots={k:list(v) for k,v in SLOTS.items()}, previous_factors=TRIPLE,
        primary="adjoint vs refit zero-slot control, matched Gaussian and deterministic fixed32",
        support="5 observed packets per identity; 5 enrolled, 8 unknown devices per receiver",
        assessment="positive net in both training seeds and receiver-bootstrap lower 95% above zero "
                   "for all three primary contrasts. Remaining arms exploratory; report all.",
        controls="Both 192-wide input slots always allocated. Start from identical family-specific "
                 "three-condition weights, append zero-initialized kernels, use 108 paired historical updates. "
                 "Also replay literal archived background and triple. All diffusion arms see t.",
        semantics="No new terminal updates; each family has 2 candidates, 16 corrections each. 8 reverse steps for diffusion. "
                  "Only selected semantic coefficients used downstream. One frozen projected RF mask per cell.",
        data="Nonoverlapping, unused images selected from official CIFAR-100 training split indices >=32000 "
             "for both supports and queries. Disjoint from model-fit prefix. Simulated channels.",
        quality_mse=d.last.CUT, sources={str(k):e.sha(k) for k in
             [Path(__file__),Path(ev.__file__),Path(prev.__file__),Path(r.__file__),f.OUT/"thresholds.json",
              *[prev.OUT/f"weights_{s}.pt" for s in f.SEEDS]]}))


def fresh_images():
    archive=Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(archive) as file:
        full=pickle.load(file.extractfile("cifar-100-python/train"),encoding="bytes")[b"data"].reshape(-1,3,32,32)
    path=OUT/"images.json"
    if not path.exists():
        used={hashlib.sha256(x.tobytes()).hexdigest() for x in full[:32000]}
        for root in [*prev.ROOT.parent.glob("*3017*"),r.ROOT]:
            for p in root.rglob("*.json"):
                if p.stat().st_size<8_000_000 and any(s in p.stem.lower() for s in ("image","content","cohort","manifest")):
                    used.update(re.findall(r'"([a-f0-9]{64})"',p.read_text(encoding="utf8",errors="ignore")))
        rows=[]
        for idx in np.random.default_rng(920871).permutation(np.arange(32000,len(full))):
            key=hashlib.sha256(full[idx].tobytes()).hexdigest()
            if key not in used:
                rows.append(dict(id=int(idx),sha256=key))
                used.add(key)
            if len(rows)==37*len(RX):
                break
        assert len(rows)==37*len(RX)
        r.freeze(path,rows)
    return d.last.prev.extract(full,d.read(path))


@torch.no_grad()
def features(obs,raw,codec,link):
    old=prev.conditions(obs,raw,codec,link)
    ids=d.B.pick[0]
    predicted=link.estimator.forward_channel(codec.encode(codec.decode(obs.payload)),obs.taps)
    error=obs.payload-predicted
    adj=sum(obs.taps[:,k,None].conj()*error.roll(-delay,-1)
            for k,delay in enumerate(link.estimator.delays))
    adj=e.wave(adj)[:,ids].flatten(1)
    first,second=raw[:2]
    a,b=[(p*link.pilot.conj()).mean(1) for p in (first,second)]
    rot=torch.exp(-1j*(b*a.conj()).angle())[:,None]
    gain=torch.polar(((a.abs()+b.abs())/2).clamp_min(.05),a.angle())
    delta=e.wave((first-rot*second)/(2**.5*gain[:,None]))[:,ids]
    z=torch.complex(delta[:,:,0],delta[:,:,1])
    window=torch.cat((z[:,:,-2:],z,z[:,:,:2]),dim=-1).unfold(-1,5,1)
    centered=window-window.mean(-1,keepdim=True)
    ellipse=centered.square().mean(-1)/centered.abs().square().mean(-1).clamp_min(1e-10)
    assert ellipse.abs().max()<1.0001 and torch.isfinite(adj).all()
    ell=torch.stack((ellipse.real,ellipse.imag),2).flatten(1)
    zero=torch.zeros_like(adj)
    blocks={"adjoint":adj,"ellipse":ell,"zero":zero}
    for arm,(a,b) in SLOTS.items():
        old[arm+"_slots"]=torch.cat((blocks[a],blocks[b]),1)
    return old


def models_and_backbones():
    r.OUT=OUT
    r.WIDTH.update(noise_map=96,innovation=192,**{name+"_slots":384 for name in SLOTS})
    codec,rf=e.load_backbones()
    seg,stat=e.segmentation(),d.historical_features()
    train_link=r.get_link()
    bank,_=e.images()
    historic=e.make_features
    def train_features(codec,rf,seg,link,stat,obs,raw,*args):
        inputs,extra,anchors=historic(codec,rf,seg,link,stat,obs,raw,*args)
        extra.update(features(obs,raw,codec,link))
        return inputs,extra,anchors
    models={}
    for sd in f.SEEDS:
        e.seed(sd)
        spec={k:dict(start="full",factors=TRIPLE+[k+"_slots"]) for k in SLOTS}
        r.ARMS={**spec,**{k:dict(start="full",factors=prev.ARMS[v]) for k,v in FROZEN.items()}}
        nets=r.new_models(sd)
        path=prev.OUT/f"weights_{sd}.pt"
        assert e.sha(path)==d.read(path.with_suffix(".json"))["sha256"]
        archive=torch.load(path,map_location=e.DEV,weights_only=True)
        for (family,arm),net in nets.items():
            assert not net.hide_time
            state=dict(archive[family,FROZEN.get(arm,"both_background")])
            if arm in SLOTS:
                old=state["project.weight"]
                expanded=torch.zeros_like(net.project.weight)
                assert expanded.shape[1]==old.shape[1]+12
                expanded[:,:old.shape[1]]=old
                state["project.weight"]=expanded
            net.load_state_dict(state)
        with patch.object(e,"make_features",train_features):
            r.train(sd,{k:m for k,m in nets.items() if k[1] in SLOTS},bank,train_link,codec,rf,seg,stat)
        models[sd]={k:m.eval().requires_grad_(False) for k,m in nets.items()}
    return models,(codec,rf,seg,stat)


def main():
    lock()
    imgs=fresh_images()
    models,(codec,rf,seg,stat)=models_and_backbones()
    e.seed(72)
    link=d.last.source_link()
    d.last.prev.paired.extend_link(link,920870,TX+16*len(RX),RX[-1]+1)
    box=(link,codec,rf,seg,stat,e.lpips_model(),d.read(f.OUT/"thresholds.json"))
    native=ev.rx_features
    def rx_features(obs,raw,sup,sraw,codec,rf,link,seg,stat):
        inp,extra,anchors=native(obs,raw,sup,sraw,codec,rf,link,seg,stat)
        extra.update(features(obs,raw,codec,link))
        return inp,extra,anchors
    arms=list(SLOTS)+list(FROZEN)
    with patch.object(prev,"OUT",OUT),patch.object(ev,"OUT",OUT),patch.object(ev,"rx_features",rx_features):
        prev.run_stage("confirmation",RX,imgs,TX,arms,models,box)
        masks,psnr,rf_counts=prev.totals("confirmation",RX,arms)
    draws=np.random.default_rng(920872).integers(0,len(RX),(20000,len(RX)))
    contrasts={}
    for arm in arms:
        win=masks[arm+"_diffusion"]
        comparisons={k:prev.contrast(win,masks[k],draws) for k in
                     [arm+"_gaussian","fixed32","control_diffusion","prior_triple_diffusion","prior_bg_diffusion"]}
        interaction=(win.astype(int)-masks[arm+"_gaussian"])-(masks["control_diffusion"].astype(int)-masks["control_gaussian"])
        per_rx=interaction.sum((1,2))
        comparisons["change_in_gap"]=dict(net=int(interaction.sum()),seeds=interaction.sum((0,2)).tolist(),
            receiver_ci_pp=np.percentile(100*per_rx[draws].mean(1)/320,[2.5,97.5]).tolist())
        contrasts[arm]=comparisons
    required=[contrasts["adjoint"][k] for k in ["adjoint_gaussian","control_diffusion","fixed32"]]
    r.freeze(OUT/"result.json",dict(counts={k:int(v.sum()) for k,v in masks.items()},psnr=psnr,rf_counts=rf_counts,
             contrasts=contrasts,primary_pass=all(min(c["seeds"])>0 and c["receiver_ci_pp"][0]>0 for c in required),
             weights={str(s):e.sha(OUT/f"weights_{s}.pt") for s in f.SEEDS},
             records=5120,unknown_records=8192,receivers=RX,manifest=e.sha(OUT/"images.json")))
    print("Finished",flush=True)


if __name__=="__main__":
    main()
