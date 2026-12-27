"""Enable the frozen generators' RF output after pilot projection; match Gaussian controls."""
import copy
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"selected_background_additions"))
import run_study as base

e, f, r, prev, B = base.e, base.f, base.r, base.prev, base.B
OUT = HERE/"results"
NEW = list(range(5200,5216))
NEW_TX = 103008
HW = 963713


def fit_gaussian(sd,bank,link,codec,rf,stat,receive):
    e.seed(sd)
    with patch.object(r,"ARMS",{"full":dict(start="full",factors=["channel","projection","t"])}):
        model = r.new_models(sd)["gaussian","full"]
    parents = torch.load(f.OUT/f"weights_{sd}.pt",map_location=e.DEV,weights_only=True)
    model.load_state_dict(parents["gaussian","full"])
    model.hide_time = True
    model.project = base.study.InputProjection(model.project)
    path = OUT/f"gaussian_{sd}.pt"
    def fit(nets,stage):
        opts = {a:torch.optim.AdamW(m.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for a,m in nets.items()}
        e.seed(sd+(9296 if stage==1 else 19728))
        for step in range(108):
            roster = torch.randperm(32,device=e.DEV)[:5]
            labels = torch.randint(5,(64,),device=e.DEV)
            ids = torch.randperm(4500,device=e.DEV)[:69]
            image = bank[ids[5:]]
            source = prev.receive if stage==1 else receive
            nonce = (4970000 if stage==1 else 5130000)+2*step
            obs,truth,inputs,fixed,extra,anchors = source(link,codec,rf,stat,e.P["train_rx"][step%6],
                f.SNRS[(step//6)%3],bank[ids[:5]],image,roster,roster[labels],nonce)
            target = B.cap(obs.bands,B.gather(truth-obs.bands,B.pick))-fixed
            eps = torch.randn_like(target)
            t = torch.randint(e.P["diffusion_T"],(len(labels),),device=e.DEV)
            for arm,net in nets.items():
                cond = (base.study.context(net,"background",inputs,fixed,extra) if stage==1
                        else base.context(net,arm,inputs,fixed,extra))
                loss,pred = net.predict_training(target/net.scale,cond,t,eps)
                restored = B.put(obs.bands,B.cap(obs.bands,fixed+pred*net.scale))
                logits = torch.einsum("bd,kad->bka",rf(restored[:,1]),anchors).mean(2)
                loss = loss + 2*F.mse_loss(codec.decode(e.inverse(restored[:,0])),image) + .12*F.cross_entropy(14*logits,labels)
                opts[arm].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
                opts[arm].step()
        print("matched Gaussian",sd,"phase",stage,flush=True)
    if not path.exists():
        fit({"background":model.train().requires_grad_(True)},1)
    model.project = base.Addition(model.project)
    nets = {a:copy.deepcopy(model).train().requires_grad_(True) for a in ("control","seven")}
    if path.exists():
        assert e.sha(path)==f.read(path.with_suffix(".json"))["sha256"]
        states = torch.load(path,map_location=e.DEV,weights_only=True)
        for arm,net in nets.items():
            net.load_state_dict(states[arm])
    else:
        fit(nets,2)
        tmp = path.with_suffix(".tmp")
        torch.save({a:m.state_dict() for a,m in nets.items()},tmp)
        os.replace(tmp,path)
        r.freeze(path.with_suffix(".json"),{"sha256":e.sha(path)})
    for arm,net in nets.items():
        assert bool(net.project.extra.weight[:,:65].count_nonzero())==(arm=="seven")
        assert not net.project.extra.weight[:,65:].count_nonzero()
    return {("gaussian",a):m.eval().requires_grad_(False) for a,m in nets.items()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parentplan = f.read(base.OUT/"plan.json")
    sources = {**parentplan["sources"],str(Path(__file__)):e.sha(Path(__file__))}
    for sd in f.SEEDS:
        path = base.OUT/f"weights_{sd}.pt"
        assert e.sha(path)==f.read(path.with_suffix(".json"))["sha256"]
        sources[str(path)] = e.sha(path)
        sources[str(f.OUT/f"weights_{sd}.pt")] = e.sha(f.OUT/f"weights_{sd}.pt")
    assert all(e.sha(Path(k))==v for k,v in sources.items())
    r.freeze(OUT/"plan.json",dict(seeds=list(f.SEEDS),snrs=list(f.SNRS),fit=f.FIT,replay=base.NEW,
        fresh=NEW,new_tx=NEW_TX,hardware_seed=HW,quality_mse=base.d.last.CUT,sources=sources,
        primary="Hold the frozen selected semantic images; compare seven diffusion RF to fixed RF, matched background-only diffusion, and same-seven Gaussian. Also compare the seven-minus-background increment in each family. No parameter search.",
        secondary="Enable the same seven-conditioned model for both branches. Report within-method frozen gates, common original gate and post-hoc five unknown accepts of 256 separately. Fit each frozen gate only on four historical receivers, then reuse it in both evaluation cohorts.",
        sampling="Add predicted residual to bounded pilot projection, cap per target band at the native 0.75 relative RMS, mean of two draws before scoring. Same support, identity network, seed, input, residual budget in all families. No new gain or rescoring parameters."))
    e.seed(72)
    link = r.get_link()
    extractor = base.original_extractor()(link)
    extractor.fit(link)
    receive = base.receive_fn(extractor,e.segmentation())
    stat = base.d.historical_features()
    codec,rf = e.load_backbones()
    bank,_ = e.images()
    nets = {}
    for sd in f.SEEDS:
        archived = base.train(sd,None,link,codec,rf,stat,receive)
        nets[sd] = {k:v for k,v in archived.items() if k[1]!="bispectrum"}
        nets[sd].update(fit_gaussian(sd,bank,link,codec,rf,stat,receive))
    lp = e.lpips_model()
    fit = e.CFG["fit"]
    pics = torch.cat((bank[fit["support"]:fit["support"]+5],bank[fit["query"]:fit["query"]+32]))
    with patch.object(prev,"OUT",OUT),patch.object(prev,"receive",receive),patch.object(prev,"context",base.context):
        (OUT/"fit").mkdir(exist_ok=True)
        for rx in f.FIT:
            for snr in f.SNRS:
                prev.cell(rx,snr,pics,torch.arange(5,device=e.DEV)+fit["known"],
                          torch.arange(8,device=e.DEV)+fit["unknown"],nets,link,codec,rf,stat,lp,"fit")
        prev.calibrate()
    print("all historical thresholds frozen",flush=True)
    for stage,rxs,tx,hw,source in (("replay",base.NEW,97000,963211,base.OUT),("fresh",NEW,NEW_TX,HW,OUT)):
        with patch.object(prev.prior,"OUT",source),patch.object(prev.prior,"RX",rxs):
            pics = prev.prior.fresh_images()
        link = r.get_link()
        base.d.last.prev.paired.extend_link(link,hw,tx+16*len(rxs),rxs[-1]+1)
        replay = stage=="replay"
        dest = OUT/stage
        tag = "scores" if replay else "test"
        (dest/tag).mkdir(parents=True,exist_ok=True)
        methods = {sd:{k:v for k,v in cases.items() if k[0]=="gaussian" or not replay} for sd,cases in nets.items()}
        with patch.object(prev,"OUT",dest),patch.object(prev,"receive",receive),patch.object(prev,"context",base.context):
            for i,rx in enumerate(rxs):
                roster = torch.arange(13,device=e.DEV)+tx+16*i
                for snr in f.SNRS:
                    prev.cell(rx,snr,pics[i*37:i*37+37],roster[:5],roster[5:],methods,link,codec,rf,stat,lp,tag)
                print(stage,rx,flush=True)


if __name__=="__main__":
    main()
