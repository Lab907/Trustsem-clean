"""Run the three literature receivers on the paired Wi-Fi rounds used in Table 5."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import commin
from adapt import load_models
from common_thresholds import CONFIG, site_lock, tally
from fingerprint_readout import ImageReadout
from iq_check import ComplexInputID, EnvelopeDDPM
from real_capture_compatibility.site_metric import template_distances, whiteners
from scoring import lpips_model, quality
from semantic_guidance import Models, guo
from semantic_preamble_comparison import guided_rf
from train import DEV, HERE, NoisePredictor, latent

CAP = HERE.parents[1] / "real_capture_compatibility"
OUT = CAP / "literature_table5_results"
SEED, STEPS = 1701, 600
NAMES = ("Guo", "CommIN", "MSCBAM-DDPM")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def frozen(model, state):
    model.load_state_dict(state)
    return model.to(DEV).eval().requires_grad_(False)


def tensor(array):
    return torch.as_tensor(array,device=DEV)


def rf_input(raw, pilot):
    # A single Wi-Fi frame has two identical known training symbols. Align, remove
    # scalar gain and the public pilot, then fit the baselines' 256-sample input.
    reps = raw.astype(np.complex128).reshape(-1,2,64)
    shifts = np.stack([np.roll(pilot,k) for k in range(64)])
    lag = (abs(reps @ shifts.conj().T)**2).sum(1).argmax(1)
    aligned = np.take_along_axis(reps, ((np.arange(64)+lag[:,None])%64)[:,None,:], axis=-1)
    gains = (aligned*pilot.conj()).mean(-1)
    scale = abs(gains).mean(1)
    assert np.all(scale>1e-10)
    waves = aligned*np.exp(-1j*np.angle(gains))[:,:,None]/scale[:,None,None]
    residual = resample(waves.mean(1)-pilot,256,axis=-1)
    noise = np.sqrt((abs(waves[:,0]-waves[:,1])**2).mean(1)/2)
    return latent(tensor(residual.astype(np.complex64))), tensor(noise.astype(np.float32)).view(-1,1,1,1)


@torch.no_grad()
def radio_scores(folder, rows, gm, models, pscale, identity, aug, iq_weights):
    hw = torch.load(HERE/"composed_receivers/semantic_preamble/weights.pt",map_location=DEV,weights_only=True)
    inn = frozen(commin.Degradation(8),hw["inn"])
    result = {name:{} for name in NAMES}
    with np.load(folder/"radio.npz") as data:
        def extract(raw, seed):
            x, level = rf_input(raw,data["pilot"])
            buckets = {k:[] for k in NAMES}
            for start in range(0,len(raw),48):
                w = x[start:start+48]
                sigma = level[start:start+48] / np.sqrt(2.)
                seed_batch = seed+start
                a = guo(gm,"preamble",w/gm.rf_scale,(sigma/gm.rf_scale).clamp(.012,6),8,2,seed_batch)
                b = guided_rf(w/pscale,(sigma/pscale).clamp(.012,6),models["rf_prior"],inn,
                              4,1.,.1,hw["limit"],seed_batch)
                for name, z in zip(NAMES,(a,b,identity(w/iq_weights["input_scale"]))):
                    buckets[name].append(z.flatten(1).cpu().double().numpy())
            return {k:np.concatenate(v) for k,v in buckets.items()}
        # Same six off-test development links as the original measured distance fit.
        groups = [extract(x,20000+i*1000) for i,x in enumerate(data["development"])]
        white = whiteners(groups)
        for rx in (5,6):
            gallery = extract(data[f"gallery_{rx}"],30000+rx)
            bg = extract(data[f"background_{rx}"],40000+rx)
            q = extract(data[f"query_{rx}"],50000+rx)
            selected = [r for r in rows if r["rx"]==rx]
            cutoff = site_lock()["capture"]["score_min_exclusive"][str(rx)]
            h = tensor(gallery[NAMES[2]]).float()
            perturb = aug.draw(200,torch.Generator(device=DEV).manual_seed(SEED+rx))
            synth = F.normalize(h[:,None]+perturb.reshape(10,20,52)*iq_weights["std"],dim=-1)
            for name in NAMES:
                g = gallery[name].reshape(2,5,-1)
                if name == NAMES[2]:
                    g = torch.cat([h[:,None],synth],dim=1).reshape(2,105,52).cpu().double().numpy()
                distances = template_distances([{name:v} for v in g],bg,q,(name,),white)
                assert np.isfinite(distances).all()
                truth = [r["tx"] for r in selected]
                flags = tally(-distances,[1,2],np.zeros(len(q[name])),truth,"capture",cutoff)
                for i,r in enumerate(selected):
                    result[name][r["id"]] = dict(winner=int(flags["winner"][i]),score=float(flags["score"][i]),
                                                  rf=bool(flags["rf_correct"][i]),valid=bool(flags["valid"][i]))
    return result


class CaptureGuo(nn.Module):
    """Gaussian feature prediction and epsilon prior in the digital codec's native latent."""
    def __init__(self):
        super().__init__()
        self.gaussian = nn.Sequential(nn.Conv2d(33,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),
                                      nn.SiLU(),nn.Conv2d(64,32,3,padding=1))
        self.prior = NoisePredictor(16)

    def moments(self,z,mask,level):
        mu,logscale=self.gaussian(torch.cat((z,mask,level.log().expand_as(z[:,:1])),1)).chunk(2,1)
        return z+mu,level*logscale.clamp(-3,2).exp()

    def loss(self,clean,z,mask,level):
        mu,sd=self.moments(z,mask,level)
        # Same Gaussian KL and epsilon-prediction objectives as the latent implementation.
        kl=sd.log()-level.log()+(level.square()+(mu-clean).square())/(2*sd.square())-.5
        sample=mu+sd*torch.randn_like(mu)
        target=clean+level*torch.randn_like(clean)
        missing=1-mask
        gaussian=(missing*((sample-target).square()+.1*kl+.0005*(mu.square()+sd.square()-1-2*sd.log()))).sum()/missing.sum().clamp_min(1)
        sigma=torch.empty_like(level).uniform_(np.log(.01),np.log(8)).exp()
        noise=torch.randn_like(clean)
        return gaussian+F.mse_loss(self.prior(clean+sigma*noise,sigma),noise)

    def restore(self,z,mask,level,rng):
        mu,sd=self.moments(z,mask,level)
        t=sd.square().mean((1,2,3),keepdim=True).sqrt().clamp(.012,8)
        draws=[]
        for _ in range(2):
            state=mu+sd*torch.randn(z.shape,device=DEV,generator=rng)
            for step in range(8,0,-1):
                state=state-t/8*self.prior(state,t*(step/8))
            draws.append(state)
        return z+(1-mask)*torch.stack(draws).mean(0)


class CaptureReadout(nn.Module):
    def __init__(self,identity,readout):
        super().__init__()
        self.adapter=nn.Conv2d(32,8,4,stride=4)
        self.identity=identity
        self.readout=readout

    def forward(self,z,mask):
        features=self.identity(self.adapter(torch.cat((z,mask),1)))
        return self.readout(features)


def level_from_mask(mask):
    return (1-mask.mean((1,2,3),keepdim=True)).clamp_min(0).sqrt().clamp_min(.012)


def decode(codec,z):
    return codec(torch.cat((z,torch.ones_like(z)),1)).clamp(0,1)


def fit_images(folder,codec,identity):
    ck = lambda name: torch.load(HERE/name,map_location=DEV,weights_only=True)
    guo_native=CaptureGuo().to(DEV)
    inn=frozen(commin.Degradation(),ck("composed_receivers/commin/inn.pt")).requires_grad_(True)
    readout=ImageReadout()
    readout.load_state_dict(ck("fingerprint_readout/readout.pt"))
    msc=CaptureReadout(identity,readout).to(DEV)
    nets=(guo_native,inn,msc)
    optimizers=[torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001) for net in nets]
    with np.load(folder/"train.npz") as data:
        clean=tensor(data["latent"])
        rgb=tensor(data["rgb"].transpose(0,3,1,2)).float()/255
        assert len(clean)==len(rgb) and not np.any(data["ids"]<100)
    fragment=(torch.arange(8192,device=DEV)//150).reshape(8,32,32).repeat_interleave(2,dim=0)
    rng=torch.Generator(device=DEV).manual_seed(SEED+12)
    for step in range(STEPS):
        idx=torch.randint(len(clean),(16,),generator=rng,device=DEV)
        rate=.04+.81*torch.rand(16,1,device=DEV,generator=rng)
        rate[:4]=0  # include intact digital transmissions in the fixed training mixture
        mask=(torch.rand(16,55,device=DEV,generator=rng)>=rate)[:,fragment].float()
        x=clean[idx]
        z=x*mask
        level=level_from_mask(mask)
        obs=decode(codec,z).detach()*2-1
        pred,_=inn(rgb[idx]*2-1,commin.condition(level,obs))
        losses=(guo_native.loss(x,z,mask,level),F.mse_loss(pred,obs),F.mse_loss(msc(z,mask),rgb[idx]))
        for opt,loss in zip(optimizers,losses):
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (step+1)%200==0:
            print("capture image adaptation",step+1,[float(v.detach()) for v in losses],flush=True)
    for net in nets:
        net.eval().requires_grad_(False)
    return nets


@torch.no_grad()
def evaluate_images(folder,rows,codec,nets,models,radio):
    guo_native,inn,msc=nets
    metric=lpips_model()
    rng=torch.Generator(device=DEV).manual_seed(SEED+20)
    refs=np.load(folder/"references.npy",mmap_mode="r")
    with np.load(folder/"payload.npz") as payload:
        received,valid=payload["z"],payload["keep"]
    output=[]
    for start in range(0,len(rows),24):
        batch=rows[start:start+24]
        sl=slice(start,start+len(batch))
        z=tensor(received[sl])
        mask=tensor(valid[sl]).float()
        partial=mask.flatten(1).amin(1)==0
        np.testing.assert_array_equal(partial.cpu().numpy(),[r["partial"] for r in batch])
        coarse=decode(codec,z)
        predictions={"Guo":coarse.clone(),"CommIN":coarse.clone(),"MSCBAM-DDPM":msc(z,mask)}
        if partial.any():
            y,m=z[partial],mask[partial]
            level=level_from_mask(m)
            restored=guo_native.restore(y,m,level,rng)
            assert torch.equal(restored[m.bool()],y[m.bool()])
            predictions["Guo"][partial]=decode(codec,restored)
            predictions["CommIN"][partial]=commin.draw(coarse[partial],level,models,inn,32,.1,SEED+start)
        target=tensor(np.array(refs[sl].transpose(0,3,1,2))).float()/255
        for name,image in predictions.items():
            values={k:v.cpu().tolist() for k,v in quality(metric,image,target).items()}
            for i,r in enumerate(batch):
                scores={k:v[i] for k,v in values.items()}
                assert np.isfinite(list(scores.values())).all()
                flags=radio[name][r["id"]]
                ok=scores["mse"]<=10**(-CONFIG["capture_image_psnr_min_db"]/10)
                output.append(dict(method=name,**r,**flags,**scores,image=ok,joint=ok and flags["rf"]))
    return output


def summarize(rows):
    a=sum(x["image"] for x in rows)
    b=sum(x["rf"] for x in rows)
    j=sum(x["joint"] for x in rows)
    assert j<=min(a,b) and j>=a+b-len(rows)
    return dict(n=len(rows),image=a,rf=b,joint=j,image_given_rf=j/b if b else None,
                rf_given_image=j/a if a else None,joint_rate=j/len(rows),
                **{k:float(np.mean([x[k] for x in rows])) for k in ("psnr","ssim","lpips")})


def main(folder):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    rows=read_json(folder/"rounds.json")
    assert len(rows)==len({r["id"] for r in rows})==1254
    spec=read_json(HERE/"baselines.lock.json")
    for key,sha in spec["sha256"].items():
        if key.endswith(".pt"):
            assert hashlib.sha256((HERE/key).read_bytes()).hexdigest()==sha
    load=lambda path:torch.load(path,map_location=DEV,weights_only=True)
    models,_,pscale=load_models()
    gm=frozen(Models(),load(HERE/"semantic_guidance/weights.pt"))
    w=load(HERE/"iq_weights.pt")
    identity=frozen(ComplexInputID(),w["identity"])
    aug=frozen(EnvelopeDDPM(),w["aug"])
    radio=radio_scores(folder,rows,gm,models,pscale,identity,aug,w)
    print("Processed RF gallery and all legal queries",flush=True)
    codec=torch.jit.load(str(folder/"decoder.pt"),map_location=DEV).eval()
    for parameter in codec.parameters():
        parameter.requires_grad_(False)
    nets=fit_images(folder,codec,identity)
    output=evaluate_images(folder,rows,codec,nets,models,radio)
    assert len({(r["id"],r["method"]) for r in output})==len(output)==3*1254
    reference=read_json(CAP/"four_arm_local_match_results/table5_site_distance.json")
    assert reference["rf_cutoffs"]==site_lock()["capture"]["score_min_exclusive"]
    with np.load(folder/"train.npz") as data:
        training_ids=list(map(int,data["ids"]))
    result=dict(seed=SEED,training_steps=STEPS,training_source_indices=training_ids,
                psnr_min=CONFIG["capture_image_psnr_min_db"],rf_cutoffs=reference["rf_cutoffs"],
                preamble_review=False,real_refs_per_id=5,query_frames=1,mscbam_synthetic_per_reference=20,
                registration="per-method whitening on the six original development links; per-site 28 J3 background frames",
                image_policy="Guo/CommIN preserve complete digital payloads; MSCBAM always reconstructs solely from a 52-D embedding",
                methods={},trustsem=reference)
    for name in NAMES:
        batch=[r for r in output if r["method"]==name]
        result["methods"][name]={"all":summarize(batch),
            "by_rx":{str(rx):summarize([r for r in batch if r["rx"]==rx]) for rx in (5,6)},
            "by_payload":{k:summarize([r for r in batch if r["partial"]==partial]) for k,partial in (("intact",False),("partial",True))}}
    OUT.mkdir(exist_ok=True)
    torch.save({k:v.state_dict() for k,v in zip(NAMES,nets)},OUT/"capture_image_adapters.pt")
    with (OUT/"rounds.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    (OUT/"table5.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for name in NAMES:
        print(name,result["methods"][name]["all"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    with threadpool_limits(limits=2):
        main(parser.parse_args().inputs)
