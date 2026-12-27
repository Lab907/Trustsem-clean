"""Full-complex-preamble strengthening of the TIFS adaptation, using training-only feature diffusion."""
import json
import sys
import importlib.util
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import BASE, HERE, DEV, SNRS, EnvelopeDDPM, PilotFrontend, iq, load_selected, sweep, training_bank
spec=importlib.util.spec_from_file_location("journal_paired_eval",HERE/"evaluate.py")
paired=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
from evaluate_yin import common_cuts, count, get_data, packet
from measurements import score_record


class ComplexInputID(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.Linear(512,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,52))
        self.classes=nn.Parameter(torch.randn(32,52))

    def forward(self,x):
        return F.normalize(self.map(x.flatten(1)),dim=-1)


def fit():
    sweep.e.seed(40823)
    _,_,(idx,_,_,p,_,_,tx,rx)=training_bank(load_selected(1701))
    tr=torch.where(idx<4500)[0]
    input_scale=p[tr].square().mean().sqrt()
    p=p/input_scale
    model=ComplexInputID().to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007)
    cells=[[tr[(rx[tr]==r)&(tx[tr]==k)] for k in range(32)] for r in range(10,16)]
    local=torch.arange(8,device=DEV).repeat_interleave(5)
    for step in range(2200):
        ids=torch.randperm(32,device=DEV)[:8]
        j=torch.stack([c[torch.randint(len(c),(10,),device=DEV)] for c in [cells[step%6][k] for k in ids.tolist()]])
        emb=model(p[j.flatten()]).reshape(8,10,52)
        proto=F.normalize(emb[:,:5].mean(1))
        q=emb[:,5:].reshape(-1,52)
        loss=F.cross_entropy(24*q@proto.T,local)+F.cross_entropy(16*q@F.normalize(model.classes).T,ids.repeat_interleave(5))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        h=model(p[tr])
        group=(rx[tr]-10)*32+tx[tr]
        mean=torch.stack([h[group==j].mean(0) for j in range(192)])
        dev=h-mean[group]
        std=dev.std(0).clamp_min(.001)
        dev=dev/std
    aug=EnvelopeDDPM().to(DEV)
    opt=torch.optim.AdamW(aug.parameters(),lr=.001)
    for step in range(1200):
        rows=torch.randint(len(dev),(64,),device=DEV)
        t=torch.randint(32,(len(rows),),device=DEV)
        noise=torch.randn_like(dev[rows])
        alpha=aug.alpha[t,None]
        pred=aug(alpha.sqrt()*dev[rows]+(1-alpha).sqrt()*noise,t)
        loss=F.mse_loss(pred,noise)
        if step>=600:
            loss=loss+.05*F.l1_loss(torch.fft.rfft(pred,norm="ortho").abs(),torch.fft.rfft(noise,norm="ortho").abs())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(),aug.eval(),std,input_scale


@torch.no_grad()
def evaluate(model,aug,std,input_scale):
    net=load_selected(1701)
    summary={}
    for mode in ("development","test"):
        link,groups,sources=get_data(mode,net)
        dev=mode=="development"
        if dev:
            groups=groups[:4]
        front=PilotFrontend(link.pilot)
        validation={}
        for snr in ((2,8,20) if dev else SNRS):
            outputs={}
            for i,(rx,ids,support,query,truth) in enumerate(groups):
                nonce=6000000+1000*rx+round(10*snr)//5
                sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
                enrolled=front.observations(link.estimator.raw)[0]
                sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
                observed=front.observations(link.estimator.raw)[0]
                h=model(iq(torch.cat((enrolled,observed)),front)/input_scale)
                seed=sweep.sampling_seed(rx,snr,1701)
                var=aug.draw(500,torch.Generator(device=DEV).manual_seed(seed+2)).reshape(25,20,52)
                expanded=F.normalize(h[:25,None]+var*std,dim=-1)
                gallery=torch.cat((h[:25,None],expanded),1).reshape(5,105,52)
                for kind,score in paired.match(gallery,h[25:]).items():
                    if dev or kind==selected:
                        rank=score_record(score,ids,torch.isfinite(score).all(1))
                        outputs.setdefault(kind,[]).append(packet(rx,ids,sources[i*37+5:(i+1)*37],rank,None,truth))
            if dev:
                for k,rows in outputs.items():
                    a=np.concatenate(rows)
                    mask=(a["image_ok"]>=0)&a["valid"]&(a["winner"]==a["tx"])&(a["score"]>paired.cutoff(a,14))
                    validation[k]=validation.get(k,0)+int(mask.sum())
                continue
            with np.load(HERE/f"packets_{snr:g}.npz") as archive:
                data={k:archive[k] for k in archive.files}
            a=np.concatenate(outputs[selected])
            orig=data["MSCBAM-DDPM"]
            for key in ("rx","tx","source"):
                np.testing.assert_array_equal(orig[key],a[key])
            a["image_ok"]=orig["image_ok"]
            data["MSCBAM-DDPM-IQ"]=a
            budget,cuts=common_cuts(data)
            assert budget==56
            np.savez_compressed(HERE/f"iq_{snr:g}.npz",rf=a)
            summary[str(snr)]=dict(unknown=budget,cuts=cuts,methods={k:count(v,cuts[k]) for k,v in data.items()})
        if dev:
            selected=max(validation,key=validation.get)
            envelope=json.loads((HERE/"choice.json").read_text())["validation"]["MSCBAM-DDPM"]["rf"]
            strongest=max(envelope.values())
            primary="MSCBAM-DDPM-IQ" if validation[selected]>strongest else "MSCBAM-DDPM"
            (HERE/"iq_choice.json").write_text(json.dumps(dict(selected=selected,validation=validation,
                       envelope_best=strongest,primary=primary),indent=2))
            print("Full I/Q validation",validation,primary,flush=True)
    (HERE/"verified.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    if "--test" in sys.argv:
        saved=torch.load(HERE/"iq_weights.pt",map_location=DEV,weights_only=True)
        model,aug=ComplexInputID().to(DEV),EnvelopeDDPM().to(DEV)
        model.load_state_dict(saved["identity"])
        aug.load_state_dict(saved["aug"])
        evaluate(model.eval(),aug.eval(),saved["std"],saved["input_scale"])
    else:
        model,aug,std,input_scale=fit()
        torch.save(dict(identity=model.state_dict(),aug=aug.state_dict(),std=std,input_scale=input_scale),HERE/"iq_weights.pt")
