"""Matched single-input trials on the full diff16 receiver."""
import copy
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "receiver_input_followup"))
import trial as prior

d, e, f, r = prior.d, prior.e, prior.f, prior.r
B = f.BANDS
OUT = HERE / "results"
RX = list(range(4400, 4416))
TX = 79000
ARMS = ("zero", "pilot", "background")
FAMILIES = f.FAMILIES
SNRS = (5, 15, 25)


def protocol():
    cfg = f.read(ROOT / "active_method.json")
    assert B.pick == [cfg["semantic_targets"], cfg["rf_targets"]]
    sources = [ROOT / "active_method.json", Path(f.__file__), Path(r.__file__),
               f.OUT / "thresholds.json", r.ROOT / "results/receivers.pt",
               r.PREV / "full_context_results/historical_features.pt"]
    for s in f.SEEDS:
        path = f.OUT / f"weights_{s}.pt"
        assert e.sha(path) == cfg["weights_sha256"][str(s)]
        sources.append(path)
    assert e.sha(f.OUT / "thresholds.json") == cfg["thresholds_sha256"]
    r.freeze(OUT / "protocol.json", dict(rx=RX, cohorts=[RX[:8], RX[8:]], tx=TX,
        hardware_seed=961104, snrs=list(SNRS), seeds=list(f.SEEDS), arms=list(ARMS),
        checkpoints={str(p):e.sha(p) for p in sources}, image_mse=d.last.CUT,
        primary="Frozen fixed RF, same-event joint counts with each single input vs zero and vs matched Gaussian. Report both cohorts. 5 dB separately.",
        secondary="Same images, alternative RF readout uses mean of the two budgeted full residuals, including the fixed pilot. Historical max sixth-highest unknown score fit per method, seed, SNR. Post-hoc 5/256 also reported.",
        inputs="All arms share corrected local IQ, reference, short support mean, coarse RGB, channel, noise and time. Only the explicit six pilot channels or padded 515-D support background can be enabled.",
        training="Same full native checkpoint for each family, identical padded width, 108 paired AdamW updates, two common random draws, eight reverse steps, 16 terminal corrections per draw. No combination selection."))


@torch.no_grad()
def receive(link, codec, rf, stat, rx, snr, support_images, query, roster, senders, nonce):
    sup = e.acquire(link, codec.encode(support_images.repeat(5,1,1,1)), roster.repeat_interleave(5), rx, snr, nonce)[0]
    desc = ((e.descriptors(sup, link.estimator.raw, link.pilot)-stat[0])/stat[1]).clamp(-8,8).reshape(5,5,2,128)
    bg = torch.stack((desc.mean((0,1)), desc.var(1,unbiased=True).mean(0).sqrt()),dim=1).flatten()
    bg = torch.cat((bg, bg.new_tensor([np.log1p(25),np.log1p(5),1])))
    assert bg.shape == (515,)
    obs, truth = e.acquire(link, codec.encode(query), senders, rx, snr, nonce+1)
    inputs = e.features(obs, sup.bands, B, codec)
    extra = {}
    r.add_projection(extra, obs.bands, link)
    direction = extra["projection"].reshape(-1,6,32)
    fixed = B.cap(obs.bands,torch.cat((torch.zeros_like(direction),direction),1))
    inputs = (inputs[0]+fixed,*inputs[1:])
    return obs, truth, inputs, fixed, bg, rf(sup.bands[:,1]).reshape(5,5,-1)


def context(net, arm, inputs, fixed, bg):
    native = f.get_context(net,inputs,fixed,"full")
    pilot = native[:,-6:]
    assert torch.equal(pilot,fixed[:,6:])
    env = F.pad(bg,(0,29)).reshape(1,17,32).expand(len(pilot),-1,-1)
    return torch.cat((native[:,:-6],pilot if arm=="pilot" else torch.zeros_like(pilot),
                      env if arm=="background" else torch.zeros_like(env)),1)


def fit_models(sd, bank, link, codec, rf, stat):
    e.seed(sd)
    with patch.object(r,"ARMS",{"full":dict(start="full",factors=["channel","projection","t"])}):
        originals = r.new_models(sd)
    state = torch.load(f.OUT / f"weights_{sd}.pt",map_location=e.DEV,weights_only=True)
    nets = {}
    for family in FAMILIES:
        model = originals[family,"full"]
        model.load_state_dict(state[family,"full"])
        old = model.project
        model.project = torch.nn.Conv1d(old.in_channels+17,64,3,padding=1).to(e.DEV)
        with torch.no_grad():
            model.project.weight.zero_()
            model.project.weight[:,:old.in_channels].copy_(old.weight)
            model.project.bias.copy_(old.bias)
        for arm in ARMS:
            nets[family,arm] = copy.deepcopy(model).train()
    target = OUT / f"weights_{sd}.pt"
    if target.exists():
        assert e.sha(target)==f.read(target.with_suffix(".json"))["sha256"]
        trained = torch.load(target,map_location=e.DEV,weights_only=True)
        for k,m in nets.items():
            m.load_state_dict(trained[k])
    else:
        opts = {k:torch.optim.AdamW(m.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for k,m in nets.items()}
        e.seed(sd+9296)
        for step in range(108):
            roster = torch.randperm(32,device=e.DEV)[:5]
            y = torch.randint(5,(64,),device=e.DEV)
            rows = torch.randperm(4500,device=e.DEV)[:69]
            pic = bank[rows[5:]]
            obs,truth,inp,fixed,bg,anchors = receive(link,codec,rf,stat,e.P["train_rx"][step%6],
                SNRS[(step//6)%3],bank[rows[:5]],pic,roster,roster[y],4970000+2*step)
            target_delta = B.cap(obs.bands,B.gather(truth-obs.bands,B.pick))-fixed
            noise = torch.randn_like(target_delta)
            t = torch.randint(e.P["diffusion_T"],(len(y),),device=e.DEV)
            for key,net in nets.items():
                assert not net.hide_time
                loss,estimate = net.predict_training(target_delta/net.scale,context(net,key[1],inp,fixed,bg),t,noise)
                restored = B.put(obs.bands,B.cap(obs.bands,fixed+estimate*net.scale))
                logits = torch.einsum("bd,kad->bka",rf(restored[:,1]),anchors).mean(2)
                loss = loss+2*F.mse_loss(codec.decode(e.inverse(restored[:,0])),pic)+.12*F.cross_entropy(14*logits,y)
                opt = opts[key]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
                opt.step()
            if (step+1)%36==0:
                print("historical fit",sd,step+1,flush=True)
        tmp = target.with_suffix(".tmp")
        torch.save({k:v.state_dict() for k,v in nets.items()},tmp)
        os.replace(tmp,target)
        e.save_json(target.with_suffix(".json"),{"sha256":e.sha(target)})
    return {k:m.eval().requires_grad_(False) for k,m in nets.items()}


@torch.no_grad()
def cell(rx,snr,pics,roster,unknown,models,link,codec,rf,stat,lp,stage):
    paths = {sd:OUT/stage/f"{rx}_{snr}_{sd}.npz" for sd in f.SEEDS}
    if all(p.exists() for p in paths.values()):
        return
    ref = pics[5:].repeat(13,1,1,1)
    senders = torch.cat((roster,unknown)).repeat_interleave(32)
    obs,_,inp,fixed,bg,anchors = receive(link,codec,rf,stat,rx,snr,pics[:5],ref,roster,senders,6000000+rx*1000+snr*2)
    c = obs.bands
    projected = B.put(c,fixed)
    sub = obs.batch(0,160)
    def put_sem(delta):
        out = B.put(c[:160],B.cap(c[:160],torch.cat((delta,fixed[:160,6:]),1)))
        out[:,1] = projected[:160,1]
        return out
    def correct(out,steps):
        for _ in range(steps):
            out,_ = e.observation_guide(out,sub,link.estimator,B,codec)
        assert torch.equal(out[:,1],projected[:160,1])
        return out
    fields = {}
    def record(name, values):
        for field,v in values.items():
            assert torch.isfinite(v).all()
            fields[name+"__"+field] = v.cpu().numpy()
    def image(name,out):
        record(name,e.quality(lp,codec.decode(e.inverse(out[:,0])),ref[:160]))
    record("fixed",r.scores(rf,projected,anchors))
    record("direct",r.scores(rf,c,anchors))
    if stage=="test":
        image("direct",c[:160])
        image("fixed32",correct(projected[:160],32))
    for sd,path in paths.items():
        if path.exists():
            continue
        gen=torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        draws=torch.cat([torch.randn(2,min(64,len(c)-i),12,32,device=e.DEV,generator=gen) for i in range(0,len(c),64)],1)
        for (family,arm),net in models[sd].items():
            name = family+"_"+arm
            ctx = context(net,arm,inp,fixed,bg)
            generated = [net.read(ctx,z) for z in draws]
            joint_residual = torch.stack([B.cap(c,fixed+v) for v in generated]).mean(0)
            record(name,r.scores(rf,B.put(c,joint_residual),anchors))
            if stage=="test":
                candidates = [correct(put_sem(v[:160,:6]),16) for v in generated]
                mean_sem = torch.stack([B.gather(q-c[:160],B.pick)[:,:6] for q in candidates]).mean(0)
                image(name,put_sem(mean_sem))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**fields)
        os.replace(tmp,path)


def calibrate():
    cuts = {}
    original = f.read(f.OUT/"thresholds.json")
    for sd in f.SEEDS:
        for snr in SNRS:
            for rx in f.FIT:
                with np.load(OUT/"fit"/f"{rx}_{snr}_{sd}.npz") as z:
                    for k in z.files:
                        if not k.endswith("__score"):
                            continue
                        valid = z[k[:-7]+"__valid"][160:]
                        key = f"{sd}/{snr}/{k[:-7]}"
                        value = float(np.sort(z[k][160:][valid])[-6])
                        cuts[key] = max(cuts.get(key,-np.inf),value)
    for k in cuts:
        if k.rsplit("/",1)[-1] in ("fixed","direct"):
            assert cuts[k]==original[k], (k,cuts[k],original[k])
    r.freeze(OUT/"thresholds.json",cuts)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol()
    for stage in ("fit","test"):
        (OUT/stage).mkdir(exist_ok=True)
    # Uses the archived unused-content scanner and verifies each selected image hash.
    with patch.object(prior,"OUT",OUT),patch.object(prior,"RX",RX):
        images=prior.fresh_images()
    e.seed(72)
    bank,_=e.images()
    link=r.get_link()
    codec,rf=e.load_backbones()
    stat=d.historical_features()
    lp=e.lpips_model()
    models={sd:fit_models(sd,bank,link,codec,rf,stat) for sd in f.SEEDS}
    fit=e.CFG["fit"]
    fit_images=torch.cat((bank[fit["support"]:fit["support"]+5],bank[fit["query"]:fit["query"]+32]))
    dev=e.DEV
    for rx in f.FIT:
        for snr in SNRS:
            cell(rx,snr,fit_images,torch.arange(5,device=dev)+fit["known"],torch.arange(8,device=dev)+fit["unknown"],
                 models,link,codec,rf,stat,lp,"fit")
    calibrate()
    print("historical thresholds frozen",flush=True)
    d.last.prev.paired.extend_link(link,961104,TX+16*len(RX),max(RX)+1)
    for i,rx in enumerate(RX):
        start=TX+16*i
        for snr in SNRS:
            cell(rx,snr,images[37*i:37*i+37],torch.arange(5,device=dev)+start,torch.arange(8,device=dev)+start+5,
                 models,link,codec,rf,stat,lp,"test")
        print("completed receiver",rx,flush=True)


if __name__=="__main__":
    main()
