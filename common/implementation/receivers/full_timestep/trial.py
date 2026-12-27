"""Isolate the step embedding on the production diff16 receiver."""
import copy
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"results"
sys.path.insert(0,str(ROOT))
from single_pilot_background import trial as previous
from active_receiver import ActiveReceiver
from generators import timestep_embedding

e,f,r,d=previous.e,previous.f,previous.r,previous.d
RX=list(range(4600,4616))
TX=85008
ARMS=("adapt_visible","adapt_hidden","frozen_visible","frozen_hidden")


def plan():
    cfg=f.read(ROOT/"active_method.json")
    sources=[Path(__file__),ROOT/"active_receiver.py",ROOT/"active_method.json",
             f.OUT/"thresholds.json",r.ROOT/"results/receivers.pt",Path(f.__file__),
             r.ROOT/"generators.py",r.PREV/"experiment.py",*[f.OUT/f"weights_{s}.pt" for s in f.SEEDS]]
    r.freeze(OUT/"plan.json",dict(rx=RX,tx=TX,hardware_seed=961211,snrs=list(f.SNRS),seeds=list(f.SEEDS),
        arms=list(ARMS),settings=cfg,quality_mse=d.last.CUT,sources={str(p):e.sha(p) for p in sources},
        primary="Visible minus hidden t after 108 matched historical updates from the same time-trained checkpoint. No input trials or model selection. Frozen historical gate, all three SNRs, paired joint counts. Report both 8-RX cohorts, seeds, SNRs and receiver-clustered 95% interval.",
        diagnostic="Exact same production checkpoint, visible vs inference-only hidden. Keep all native inputs including explicit pilot direction. The hidden network always receives the embedding of step 0. The corruption target, noise level and reverse scheduler still use the real step.",
        evidence="For a stable improvement require positive joint net in both cohorts and seeds and a strictly positive lower receiver-level CI. Inspect PSNR, SSIM and LPIPS separately. RF output must match packet by packet."))


def fit(seed,receiver,bank,link):
    model=receiver.model
    nets={a:copy.deepcopy(model) for a in ARMS}
    for arm,net in nets.items():
        net.hide_time=arm.endswith("hidden")
        if arm.startswith("adapt"):
            net.train().requires_grad_(True)
    train={a:nets[a] for a in ARMS[:2]}
    path=OUT/f"weights_{seed}.pt"
    if path.exists():
        assert e.sha(path)==f.read(path.with_suffix(".json"))["sha256"]
        state=torch.load(path,map_location=e.DEV,weights_only=True)
        for a,net in train.items():
            net.load_state_dict(state[a])
    else:
        opts={a:torch.optim.AdamW(net.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for a,net in train.items()}
        e.seed(seed+9296)
        for step in range(108):
            roster=torch.randperm(32,device=e.DEV)[:5]
            y=torch.randint(5,(64,),device=e.DEV)
            ids=torch.randperm(4500,device=e.DEV)[:69]
            img=bank[ids[5:]]
            obs,truth,inputs,fixed,anchors=f.receive(link,receiver.codec,receiver.rf,
                e.P["train_rx"][step%6],f.SNRS[(step//6)%3],bank[ids[:5]],img,roster,roster[y],4970000+2*step)
            desired=f.BANDS.cap(obs.bands,f.BANDS.gather(truth-obs.bands,f.BANDS.pick))-fixed
            eps=torch.randn_like(desired)
            step_ids=torch.randint(e.P["diffusion_T"],(len(y),),device=e.DEV)
            for arm,net in train.items():
                ctx=f.get_context(net,inputs,fixed,"full")
                loss,est=net.predict_training(desired/net.scale,ctx,step_ids,eps)
                restored=f.BANDS.put(obs.bands,f.BANDS.cap(obs.bands,fixed+est*net.scale))
                logits=torch.einsum("bd,kad->bka",receiver.rf(restored[:,1]),anchors).mean(2)
                loss=loss+2*F.mse_loss(receiver.codec.decode(e.inverse(restored[:,0])),img)+.12*F.cross_entropy(14*logits,y)
                opts[arm].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
                opts[arm].step()
            if (step+1)%36==0:
                print("trained",seed,step+1,flush=True)
        temp=path.with_suffix(".tmp")
        torch.save({a:n.state_dict() for a,n in train.items()},temp)
        os.replace(temp,path)
        e.save_json(path.with_suffix(".json"),{"sha256":e.sha(path)})
    return {a:n.eval().requires_grad_(False) for a,n in nets.items()}


@torch.no_grad()
def evaluate(i,snr,pics,link,receivers,nets,lp):
    rx=RX[i]
    paths={s:OUT/"test"/f"{rx}_{snr}_{s}.npz" for s in f.SEEDS}
    if all(p.exists() for p in paths.values()):
        return
    ids=torch.arange(5,device=e.DEV)+TX+16*i
    senders=(torch.arange(13,device=e.DEV)+ids[0]).repeat_interleave(32)
    nonce=6000000+rx*1000+snr*2
    codec=receivers[f.SEEDS[0]].codec
    sup=e.acquire(link,codec.encode(pics[:5].repeat(5,1,1,1)),ids.repeat_interleave(5),rx,snr,nonce)[0]
    target=pics[5:].repeat(13,1,1,1)
    obs=e.acquire(link,codec.encode(target),senders,rx,snr,nonce+1)[0]
    for sd,path in paths.items():
        if path.exists():
            continue
        receiver=receivers[sd]
        arrays={}
        for arm in ARMS:
            net=nets[sd][arm]
            trace=[]
            def save_input(module,args):
                trace.append(args[0][0].detach().clone())
            hook=net.time.register_forward_pre_hook(save_input)
            try:
                with patch.object(receiver,"model",net):
                    result=receiver.receive(obs,sup.bands,ids.tolist(),snr,sd*10000+rx*100+snr)
            finally:
                hook.remove()
            steps=torch.tensor([59,51,42,34,25,17,8,0]*2,device=e.DEV)
            assert torch.equal(torch.stack(trace),timestep_embedding(steps*0 if net.hide_time else steps,24))
            for key in ("accepted","score","winner_index","valid"):
                v=result[key].cpu().numpy()
                if key in arrays:
                    np.testing.assert_array_equal(arrays[key],v)
                else:
                    arrays[key]=v
            q=e.quality(lp,result["image"][:160],target[:160])
            for key,v in q.items():
                assert torch.isfinite(v).all()
                arrays[arm+"__"+key]=v.cpu().numpy()
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,**arrays)
        os.replace(temp,path)


def main():
    (OUT/"test").mkdir(parents=True,exist_ok=True)
    plan()
    with patch.object(previous.prior,"OUT",OUT),patch.object(previous.prior,"RX",RX):
        pics=previous.prior.fresh_images()
    e.seed(72)
    link=r.get_link()
    bank,_=e.images()
    receivers={s:ActiveReceiver(s) for s in f.SEEDS}
    nets={s:fit(s,receivers[s],bank,link) for s in f.SEEDS}
    lp=e.lpips_model()
    d.last.prev.paired.extend_link(link,961211,TX+16*len(RX),RX[-1]+1)
    for i,rx in enumerate(RX):
        for snr in f.SNRS:
            evaluate(i,snr,pics[37*i:37*i+37],link,receivers,nets,lp)
        print("evaluated",rx,flush=True)


if __name__=="__main__":
    main()
