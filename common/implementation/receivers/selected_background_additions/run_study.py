"""Two separate input additions on the selected full receiver. Run with python -B."""
import copy
import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from current_receiver import CurrentReceiver, study

prev, e, r, f, d, B = study.previous, study.e, study.r, study.f, study.d, study.bands
OUT = HERE / "results"
NEW = list(range(5000,5016))
SIX = ("ll2","proto_rx","snr_rx","spectrum","stats256","symbol_rx")
ARMS = ("control","seven","bispectrum")
SOURCE = r.ROOT / "physical_route/rf_preamble_conditions_3017/run.py"


def original_extractor():
    paths = sys.path.copy()
    try:
        spec = importlib.util.spec_from_file_location("archived_preamble_features",SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.PreambleFeatures
    finally:
        sys.path[:] = paths


def pack(values):
    x = values.flatten(1)
    if x.shape[1] <= 32:
        return x[:,:,None].expand(-1,-1,32)
    return F.pad(x,(0,(-x.shape[1])%32)).reshape(len(x),-1,32)


class Addition(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.extra = torch.nn.Conv1d(70,64,3,padding=1,bias=False).to(e.DEV)
        torch.nn.init.zeros_(self.extra.weight)

    def forward(self,x):
        return self.original(x[:,:-70].contiguous()) + self.extra(x[:,-70:].contiguous())


def context(net, arm, inputs, fixed, extras):
    bg, six, bis = extras
    native = study.context(net,"background",inputs,fixed,bg)
    if arm == "frozen":
        return native
    return torch.cat((native,six if arm=="seven" else torch.zeros_like(six),
                      bis if arm=="bispectrum" else torch.zeros_like(bis)),1)


def receive_fn(extractor,seg):
    @torch.no_grad()
    def receive(link,codec,rf,stat,rx,snr,pics,query,roster,senders,nonce):
        sup = e.acquire(link,codec.encode(pics.repeat(5,1,1,1)),roster.repeat_interleave(5),rx,snr,nonce)[0]
        sraw = link.estimator.raw
        obs,truth = e.acquire(link,codec.encode(query),senders,rx,snr,nonce+1)
        raw = link.estimator.raw
        inputs,feat,anchors = prev.prior.ev.rx_features(obs,raw,sup,sraw,codec,rf,link,seg,stat)
        direction = feat["projection"].reshape(-1,6,32)
        fixed = B.cap(obs.bands,torch.cat((torch.zeros_like(direction),direction),1))
        six = torch.cat([pack(feat[k]) for k in SIX],1)
        bis = pack(extractor.encode(raw)["bispectrum"])
        assert six.shape[1:]==(65,32) and bis.shape[1:]==(5,32)
        assert torch.isfinite(six).all() and torch.isfinite(bis).all()
        return obs,truth,(inputs[0]+fixed,*inputs[1:]),fixed,(feat["background515"][0],six,bis),anchors
    return receive


def train(sd,bank,link,codec,rf,stat,receive):
    e.seed(sd)
    original = CurrentReceiver(sd).model
    widened = copy.deepcopy(original)
    widened.project = Addition(widened.project)
    nets = {arm:copy.deepcopy(widened).requires_grad_(True).train() for arm in ARMS}
    path = OUT / f"weights_{sd}.pt"
    if path.exists():
        assert e.sha(path)==f.read(path.with_suffix(".json"))["sha256"]
        states = torch.load(path,map_location=e.DEV,weights_only=True)
        for arm in ARMS:
            nets[arm].load_state_dict(states[arm])
    else:
        optim = {k:torch.optim.AdamW(m.parameters(),lr=.00035,fused=e.DEV.type=="cuda") for k,m in nets.items()}
        e.seed(sd+19728)
        for step in range(108):
            roster = torch.randperm(32,device=e.DEV)[:5]
            labels = torch.randint(5,(64,),device=e.DEV)
            ids = torch.randperm(4500,device=e.DEV)[:69]
            pic = bank[ids[5:]]
            obs,truth,inputs,fixed,extra,anchors = receive(link,codec,rf,stat,e.P["train_rx"][step%6],
                f.SNRS[(step//6)%3],bank[ids[:5]],pic,roster,roster[labels],5130000+2*step)
            desired = B.cap(obs.bands,B.gather(truth-obs.bands,B.pick))-fixed
            eps = torch.randn_like(desired)
            t = torch.randint(e.P["diffusion_T"],(len(labels),),device=e.DEV)
            for arm,net in nets.items():
                cond = context(net,arm,inputs,fixed,extra)
                loss,pred = net.predict_training(desired/net.scale,cond,t,eps)
                restored = B.put(obs.bands,B.cap(obs.bands,fixed+pred*net.scale))
                logits = torch.einsum("bd,kad->bka",rf(restored[:,1]),anchors).mean(2)
                loss = loss+2*F.mse_loss(codec.decode(e.inverse(restored[:,0])),pic)+.12*F.cross_entropy(14*logits,labels)
                optim[arm].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
                optim[arm].step()
            if (step+1)%36==0:
                print("historical fit",sd,step+1,flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save({k:n.state_dict() for k,n in nets.items()},tmp)
        os.replace(tmp,path)
        r.freeze(path.with_suffix(".json"),dict(sha256=e.sha(path)))
    for arm,net in nets.items():
        kernel = net.project.extra.weight
        assert bool(kernel[:,:65].count_nonzero()) == (arm=="seven")
        assert bool(kernel[:,65:].count_nonzero()) == (arm=="bispectrum")
    nets["frozen"] = original
    return {("diffusion",k):n.eval().requires_grad_(False) for k,n in nets.items()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths = [Path(__file__), HERE.parent/"current_receiver.json", HERE.parent/"current_receiver.py",
             SOURCE, SOURCE.parent/"plan.json",Path(study.__file__),Path(prev.__file__),Path(prev.prior.ev.__file__),
             f.OUT/"thresholds.json",r.PREV/"full_context_results/historical_features.pt",
             *[study.OUT / f"weights_{sd}.pt" for sd in f.SEEDS]]
    r.freeze(OUT/"plan.json",dict(replay=study.NEW,confirmation=NEW,seeds=list(f.SEEDS),snrs=list(f.SNRS),
        arms=["frozen",*ARMS],seven=["background515",*SIX],bispectrum="156 real coordinates as archived, standardized on historical preambles only",
        matched_updates=108,quality_mse=d.last.CUT,new_tx=97000,new_hardware_seed=963211,
        primary="Each addition vs equally refit control on independent 16 receivers; frozen historical RF thresholds. Report paired gains, losses and receiver bootstrap; robust positive requires both halves and both seed totals positive and lower interval >0. Two contrasts, descriptive intervals.",
        sources={str(p):e.sha(p) for p in paths}))
    e.seed(72)
    link = r.get_link()
    extractor = original_extractor()(link)
    extractor.fit(link)
    codec,rf = e.load_backbones()
    bank,_ = e.images()
    lp,seg,stat = e.lpips_model(),e.segmentation(),d.historical_features()
    receive = receive_fn(extractor,seg)
    models = {sd:train(sd,bank,link,codec,rf,stat,receive) for sd in f.SEEDS}
    for stage,rxs,tx,hw,src in (("replay",study.NEW,90016,962211,study.OUT),
                                ("confirmation",NEW,97000,963211,OUT)):
        dest = OUT/stage
        (dest/"test").mkdir(parents=True,exist_ok=True)
        with patch.object(prev.prior,"OUT",src),patch.object(prev.prior,"RX",rxs):
            pics = prev.prior.fresh_images()
        link = r.get_link()
        d.last.prev.paired.extend_link(link,hw,tx+16*len(rxs),rxs[-1]+1)
        with patch.object(prev,"OUT",dest),patch.object(prev,"receive",receive),patch.object(prev,"context",context):
            for i,rx in enumerate(rxs):
                ids = torch.arange(13,device=e.DEV)+tx+16*i
                for snr in f.SNRS:
                    prev.cell(rx,snr,pics[37*i:37*i+37],ids[:5],ids[5:],models,link,codec,rf,stat,lp,"test")
                print(stage,rx,flush=True)


if __name__=="__main__":
    main()
