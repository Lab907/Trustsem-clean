"""Receiver-only adaptations of Pei et al. EECD and Tong et al. SADM to the common waveform."""
import argparse
import copy
from collections import defaultdict
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fingerprint_readout import simulator_transmitter
from iq_check import paired
from train import DEV, HERE, SNRS, ImageDecoder, NoisePredictor, PilotFrontend, iq, latent, sweep, training_bank, waveform
from evaluate_yin import count, get_data, packet
from measurements import score_record


OUT = HERE / "semantic_2025"
NAMES = ("EECD", "SADM")
DOMAINS = ("payload", "preamble")
SEED = 41019
MIN_SIGMA = .01
GRID = (2, 8, 20)
OPTIONS = {"EECD": (1, 2), "SADM": (4, 8, 12, 18, 30)}


def save(name, obj, directory=OUT):
    (directory/name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def decode_model():
    m = ImageDecoder().to(DEV)
    # Independent baseline decoder from the same codeword experiment; no TrustSem receiver.
    w = torch.load(HERE/"weights.pt", weights_only=True, map_location=DEV)["weights"]
    m.load_state_dict({k.removeprefix("decoder."): v for k,v in w.items() if k.startswith("decoder.")})
    return m.eval().requires_grad_(False)


def consistency(net, x, t):
    return x - (t - MIN_SIGMA) * net(x, t)


def ssim_loss(a, b):
    def pool(x):
        return F.avg_pool2d(x, 7, stride=1)
    ma, mb = pool(a), pool(b)
    va, vb = pool(a*a)-ma*ma, pool(b*b)-mb*mb
    cov = pool(a*b)-ma*mb
    ssim = ((2*ma*mb+.0001)*(2*cov+.0009))/((ma.square()+mb.square()+.0001)*(va+vb+.0009))
    return (1-ssim).mean()


def model_pair():
    return nn.ModuleDict({d: NoisePredictor(8) for d in DOMAINS}).to(DEV)


def fit(tx):
    images, codes, bank = training_bank(tx)
    index, _, _, _, clean_pre, *_ = bank
    tr = index < 4500
    pscale = clean_pre[tr].square().mean().sqrt()
    clean = dict(payload=latent(codes[:4500]), preamble=clean_pre[tr]/pscale)
    decoder = decode_model()
    teacher = model_pair()
    opt = torch.optim.AdamW(teacher.parameters(), lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2600, eta_min=.0001)
    for step in range(2600):
        loss = 0.
        for d in DOMAINS:
            x = clean[d][torch.randint(len(clean[d]),(48,),device=DEV)]
            s = torch.empty((len(x),1,1,1),device=DEV).uniform_(math.log(MIN_SIGMA),math.log(6)).exp()
            eps = torch.randn_like(x)
            loss = loss + F.mse_loss(teacher[d](x+s*eps,s),eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    print("Paired epsilon priors trained",flush=True)
    student = copy.deepcopy(teacher)
    target = copy.deepcopy(teacher).eval().requires_grad_(False)
    teacher.eval().requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=.0003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1200, eta_min=.00003)
    # Adjacent teacher time levels, Heun transport, EMA targets, with image-space SSIM.
    times = torch.logspace(math.log10(MIN_SIGMA), math.log10(6), 32, device=DEV)
    for step in range(1200):
        loss = 0.
        for d in DOMAINS:
            x = clean[d][torch.randint(len(clean[d]),(48,),device=DEV)]
            j = torch.randint(1,len(times),(len(x),1,1,1),device=DEV)
            t,u = times[j], times[j-1]
            noisy = x+t*torch.randn_like(x)
            with torch.no_grad():
                first = teacher[d](noisy,t)
                second = teacher[d](noisy+(u-t)*first,u)
                transported = noisy+(u-t)*(first+second)/2
                desired = consistency(target[d],transported,u)
            pred = consistency(student[d],noisy,t)
            if d=="payload":
                loss = loss + ssim_loss(decoder(waveform(pred)),decoder(waveform(desired)))
            else:
                loss = loss + F.mse_loss(pred,desired)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for avg, current in zip(target.parameters(),student.parameters()):
                avg.lerp_(current,.01)
    torch.save(dict(teacher=teacher.state_dict(),student=target.state_dict(),pscale=pscale),OUT/"weights.pt")
    print("End-to-end distillation complete",flush=True)


def gaussian(x, rng):
    return torch.randn(x.shape,device=x.device,generator=rng)


def ancestral(model, observed, level, rng):
    # VP posterior written using x/sqrt(alpha_bar), with measured rather than pure-noise start.
    x = observed
    for i in range(8,0,-1):
        t, u = level*i/8, level*(i-1)/8
        x0 = x-t*model(x,t)
        ratio = ((i-1)/i)**2
        x = x0+ratio*(x-x0)
        if i>1:
            x = x+u*math.sqrt(1-ratio)*gaussian(x,rng)
    return x


class Receivers:
    def __init__(self, pilot):
        state = torch.load(OUT/"weights.pt",weights_only=True,map_location=DEV)
        self.teacher, self.student = model_pair().eval(), model_pair().eval()
        self.teacher.load_state_dict(state["teacher"])
        self.student.load_state_dict(state["student"])
        self.scale = state["pscale"]
        self.decoder = decode_model()
        self.front = PilotFrontend(pilot)

    def candidates(self, name, d, x, sigma, seed, options):
        rng = torch.Generator(device=DEV).manual_seed(seed)
        t = (sigma if d=="payload" else sigma/(math.sqrt(2)*self.scale)).clamp(.011,6)
        if name=="EECD":
            first = consistency(self.student[d],x,t)
            for n in options:
                if n==1:
                    yield n,first
                else:
                    u = (t/2).clamp_min(MIN_SIGMA)
                    yield n,consistency(self.student[d],first+u*gaussian(x,rng),u)
        else:
            den = ancestral(self.teacher[d],x,t,rng)
            estimated_snr = -20*torch.log10(sigma)
            for gate in options:
                yield gate,torch.where(estimated_snr<=gate,den,x)

    def run(self, enrollment, observation, seed, choices):
        pre, y, level = observation
        eq = self.front.equalize(y[:160],self.front.channel(pre[:160]),level[:160])
        samples = {"payload":latent(eq), "preamble":iq(torch.cat([enrollment[0],pre]),self.front)/self.scale}
        levels = {"payload":level[:160], "preamble":torch.cat([enrollment[2],level])}
        images, ranks = {}, {}
        for name in NAMES:
            for d in DOMAINS:
                options = OPTIONS[name] if choices is None else [choices[name][d]]
                for parameter, corrected in self.candidates(name,d,samples[d],levels[d],seed+int(d=="preamble"),options):
                    if d=="payload":
                        images[name,parameter] = self.decoder(waveform(corrected))
                    else:
                        feat = corrected.flatten(1)
                        for metric, scores in paired.match(feat[:25],feat[25:]).items():
                            ranks[name,parameter,metric]=scores
        return images,ranks


@torch.no_grad()
def evaluate(tx, receiver_type=Receivers, names=NAMES, directory=OUT):
    choices = None
    calibration = {}
    results = {}
    isolation = {}
    for phase in ("development","calibration","test"):
        mode = "test" if phase=="test" else "development"
        link, groups, sources = get_data(mode,tx)
        rx_indices = {"development":range(4),"calibration":range(4,8),"test":range(16)}[phase]
        grid = {"development":GRID,"calibration":(8,),"test":SNRS}[phase]
        isolation[phase]={
            "rx":{groups[i][0] for i in rx_indices},
            "tx":{v for i in rx_indices for v in groups[i][1].tolist()},
            "images":{int(v) for i in rx_indices for v in sources[i*37:(i+1)*37]}
        }
        arms = receiver_type(link.pilot)
        iq_stats, rf_stats = defaultdict(list),defaultdict(int)
        for snr in grid:
            chunks=defaultdict(list)
            for i in rx_indices:
                rx,ids,support,query,truth = groups[i]
                nonce=6000000+1000*rx+round(10*snr)//5
                sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
                sup=arms.front.observations(link.estimator.raw)
                sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
                obs=arms.front.observations(link.estimator.raw)
                imgs,ranks=arms.run(sup,obs,sweep.sampling_seed(rx,snr,1701),choices)
                source_ids=sources[i*37+5:(i+1)*37]
                if phase=="development":
                    for key,v in imgs.items():
                        mse=(v-truth).square().mean((1,2,3))
                        iq_stats[key].append((int((mse<=sweep.original.CUT).sum()),-float(mse.sum())))
                for key,scores in ranks.items():
                    n,p,m=key
                    if choices and m!=choices[n]["metric"]:
                        continue
                    rank=score_record(scores,ids,torch.isfinite(scores).all(1))
                    image=imgs[n,choices[n]["payload"]] if choices else None
                    chunks[key].append(packet(rx,ids,source_ids,rank,image,truth))
            for key,blocks in chunks.items():
                name=key[0]
                rows=np.concatenate(blocks)
                cut=float(paired.cutoff(rows,56 if phase=="test" else 14))
                passed=rows["valid"] & (rows["score"]>cut)
                legal=rows["image_ok"]>=0
                assert int((passed & ~legal).sum())==(56 if phase=="test" else 14)
                if phase=="development":
                    rf_stats[key]+=int((legal & passed & (rows["winner"]==rows["tx"])).sum())
                elif phase=="calibration":
                    calibration[name]=cut
                else:
                    with np.load(HERE/f"packets_{snr:g}.npz") as base:
                        for field in ("rx","tx","source"):
                            np.testing.assert_array_equal(rows[field],base["TrustSem"][field])
                    np.savez_compressed(directory/f"{name}_{snr:g}.npz",packets=rows)
                    entry=dict(metrics=count(rows,cut),threshold=cut)
                    if snr==8:
                        entry["frozen8"]=count(rows,calibration[name])
                    results.setdefault(str(snr),{})[name]=entry
            if phase=="test":
                print(snr,results[str(snr)],flush=True)
        if phase=="development":
            choices={}
            for name in names:
                im=max((k for k in iq_stats if k[0]==name),key=lambda k:tuple(map(sum,zip(*iq_stats[k]))))
                rank=max((k for k in rf_stats if k[0]==name),key=rf_stats.get)
                choices[name]=dict(payload=im[1],preamble=rank[1],metric=rank[2])
            save("development.json",dict(selected=choices,images={str(k):list(map(sum,zip(*v))) for k,v in iq_stats.items()},
                                          authentication={str(k):v for k,v in rf_stats.items()}), directory)
            print("Frozen choices",choices,flush=True)
    for field in ("rx","tx","images"):
        sets=[isolation[phase][field] for phase in isolation]
        assert all(sets[i].isdisjoint(sets[j]) for i,j in ((0,1),(0,2),(1,2)))
    save("results.json",dict(matched_far=56/4096,calibration_cuts=calibration,choices=choices,snr=results), directory)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only",action="store_true")
    args=parser.parse_args()
    sweep.e.seed(SEED)
    OUT.mkdir(exist_ok=True)
    tx=simulator_transmitter()
    if not args.evaluate_only:
        fit(tx)
    evaluate(tx)
