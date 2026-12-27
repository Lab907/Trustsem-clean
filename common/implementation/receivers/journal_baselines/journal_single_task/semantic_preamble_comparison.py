"""Evaluate the semantic baselines after restoring gallery and query preambles separately."""
import argparse
from collections import defaultdict
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt import load_models
from commin import Degradation, condition
from compare_composed import IMAGES, ROOT, OUT, collect, read_json
from semantic_guidance import Models, guo
from semantic_2025 import get_data, packet, paired, score_record, simulator_transmitter
from train import DEV, SNRS, PilotFrontend, iq, sweep, training_bank


DEST = OUT / "semantic_preamble"
DIRECT = OUT / "direct_preamble_matching"
SEED = 42943
NAMES = ("Guo", "CommIN")


def save(name, data, directory=DEST):
    (directory / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


class Reader(nn.Module):
    """Independent frozen fingerprint readout downstream of either restoration."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.LayerNorm(128),
                                    nn.SiLU(), nn.Linear(128, 64))

    def forward(self, x):
        return F.normalize(self.layers(x), dim=-1)


def fit(tx):
    _, _, (image, _, level, observed, high, _, emitter, rx) = training_bank(tx)
    train = torch.where(image < 4500)[0]
    val = torch.where(image >= 4500)[0][::5]
    _, _, scale = load_models()
    observed, high = observed/scale, high/scale
    noise = (level/(math.sqrt(2)*scale)).clamp(.012, 6.)
    limit = float(torch.quantile(high[train[::8]].abs().flatten(), .9995))
    inn = Degradation(8).to(DEV)
    reader = Reader().to(DEV)
    opt = torch.optim.AdamW(list(inn.parameters())+list(reader.parameters()), lr=.0007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3800, eta_min=.00005)
    cells = [[train[(rx[train]==r) & (emitter[train]==k)] for k in range(32)] for r in range(10,16)]
    target = torch.arange(8, device=DEV).repeat_interleave(5)
    trace = []
    for step in range(1,3801):
        indices = train[torch.randint(len(train),(40,),device=DEV)]
        h = high[indices]
        coarse, _ = inn(h, condition(noise[indices],h))
        obs_loss = F.mse_loss(coarse, observed[indices])
        ids = torch.randperm(32, device=DEV)[:8]
        local = cells[step % 6]
        subset = torch.stack([local[k][torch.randperm(len(local[k]), device=DEV)[:10]] for k in ids.tolist()])
        index = subset.flatten()
        clean = reader(high[index])
        noisy = reader(observed[index])
        proto = F.normalize(noisy.reshape(8,10,64)[:,:5].mean(1))
        query = noisy.reshape(8,10,64)[:,5:].reshape(-1,64)
        loss = obs_loss + F.cross_entropy(24*query@proto.T, target) + .25*(1-(clean*noisy).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 950 == 0:
            with torch.no_grad():
                errors, inversion_errors = [], []
                for sample in val.split(128):
                    z = high[sample]
                    cond = condition(noise[sample], z)
                    c, details = inn(z, cond)
                    inversion = inn.inverse(c, details, cond) - z
                    relative_rms = inversion.square().mean().sqrt() / z.square().mean().sqrt()
                    assert relative_rms.item() < 1e-3
                    inversion_errors.append(relative_rms.item())
                    errors.extend((c-observed[sample]).square().flatten(1).mean(1).tolist())
                trace.append(dict(step=step, degradation_mse=float(np.mean(errors)),
                                  max_batch_inverse_relative_rms=max(inversion_errors)))
            print("training",step,trace[-1],flush=True)
    torch.save(dict(inn=inn.state_dict(), reader=reader.state_dict(), limit=limit), DEST/"weights.pt")
    save("fit.json",dict(seed=SEED,steps=3800,tx=list(range(32)),rx=list(range(10,16)),
                         training_images=4500,validation_images=500,validation_degradation_mse=trace))


def guided_rf(y, level, prior, inn, steps, start_scale, strength, limit, seed):
    # Noise-matched initialization from the measured residual, as in the RF adaptation of the reference figure.
    rng = torch.Generator(device=DEV).manual_seed(seed)
    start = (start_scale*level).clamp(.04,5.)
    sigmas = [start*(.015/start)**(i/(steps-1)) for i in range(steps)]
    a = [(1+s.square()).reciprocal() for s in sigmas] + [torch.ones_like(start)]
    cond = condition(level, y)
    def gaussian():
        return torch.randn(y.shape, device=y.device, generator=rng)
    state = a[0].sqrt()*(y+start*gaussian())
    for i,s in enumerate(sigmas):
        ratio = a[i]/a[i+1]
        with torch.enable_grad():
            state = state.detach().requires_grad_(True)
            scaled = state/a[i].sqrt()
            clean = (scaled-s*prior(scaled,s)).clamp(-limit,limit)
            _, detail = inn(clean,cond)
            constrained = inn.inverse(y,detail,cond)
            grad, = torch.autograd.grad((clean-constrained).square().sum(), state)
        state = (ratio.sqrt()*(1-a[i+1])*state.detach()+a[i+1].sqrt()*(1-ratio)*clean.detach())/(1-a[i])
        if i+1 < steps:
            state += ((1-a[i+1])*(1-ratio)/(1-a[i])).clamp_min(0).sqrt()*gaussian()
        state -= strength*grad
    assert torch.isfinite(state).all()
    return state


@torch.no_grad()
def run(tx, use_reader):
    directory = DEST if use_reader else DIRECT
    directory.mkdir(parents=True, exist_ok=True)
    params = torch.load(DEST/"weights.pt",map_location=DEV,weights_only=True)
    inn = Degradation(8).to(DEV).eval().requires_grad_(False)
    inn.load_state_dict(params["inn"])
    reader = None
    if use_reader:
        reader = Reader().to(DEV).eval().requires_grad_(False)
        reader.load_state_dict(params["reader"])
    previous = DEST/"results.json"
    historical_reader = read_json(previous) if not use_reader and previous.exists() else None
    control8 = {}
    models, _, scale = load_models()
    gm = Models().to(DEV)
    gm.load_state_dict(torch.load(IMAGES/"weights.pt",map_location=DEV,weights_only=True))
    gm.eval().requires_grad_(False)
    options = {"Guo":[(4,1),(8,1),(16,1),(8,2)],
               "CommIN":[(steps,start,strength) for steps in (4,8,16)
                         for start in (.35,1.) for strength in (.1,.5)]}
    chosen, thresholds, summaries, partitions = {}, {}, {}, {}
    for phase in ("development","calibration","test"):
        link, groups, sources = get_data("test" if phase=="test" else "development", tx)
        front = PilotFrontend(link.pilot)
        indices = {"development":range(4), "calibration":range(4,8), "test":range(16)}[phase]
        partitions[phase] = {"rx": sorted(groups[i][0] for i in indices),
                             "tx":sorted({k for i in indices for k in groups[i][1].tolist()}),
                             "sources":sorted({int(v) for i in indices for v in sources[i*37:(i+1)*37]})}
        for prev in partitions:
            if prev != phase:
                for key in partitions[phase]:
                    assert set(partitions[phase][key]).isdisjoint(partitions[prev][key])
        grid = {"development":(2,8,20), "calibration":(8,), "test":SNRS}[phase]
        totals = defaultdict(int)
        for snr in grid:
            chunks = defaultdict(list)
            label = f"{snr:g}"
            for i in indices:
                rx,ids,support,query,truth = groups[i]
                nonce = 6000000 + 1000*rx + round(10*snr)//5
                sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
                sp,_,sl = front.observations(link.estimator.raw)
                sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
                qp,_,ql = front.observations(link.estimator.raw)
                signal = iq(torch.cat((sp,qp)),front)
                level = torch.cat((sl,ql))/math.sqrt(2)
                seed = sweep.sampling_seed(rx,snr,1701)+1
                for method in NAMES:
                    configs = list(options[method]) if phase=="development" else [chosen[method][0]]
                    control_key = None
                    if historical_reader and phase=="test" and snr==8:
                        former, control_metric = historical_reader["choices"][method]
                        control_config = tuple(former)
                        control_key = (control_config, control_metric)
                        if control_config not in configs:
                            configs.append(control_config)
                    for config in configs:
                        if method=="Guo":
                            guo_level = (level/gm.rf_scale if use_reader else
                                         torch.cat((sl,ql))/(math.sqrt(2)*gm.rf_scale))
                            restored = guo(gm,"preamble",signal/gm.rf_scale,guo_level.clamp(.012,6),
                                           *config,seed)
                            if use_reader:
                                restored = restored*gm.rf_scale/scale
                        else:
                            restored = guided_rf(signal/scale,(level/scale).clamp(.012,6),
                                                 models["rf_prior"],inn,*config,params["limit"],seed)
                        feat = reader(restored) if use_reader else restored.flatten(1)
                        for metric, scores in paired.match(feat[:25],feat[25:]).items():
                            if phase!="development" and (config,metric) not in (chosen[method],control_key):
                                continue
                            rank = score_record(scores,ids,torch.isfinite(scores).all(1))
                            chunks[method,config,metric].append(packet(rx,ids,sources[i*37+5:(i+1)*37],rank,None,truth))
            for key, blocks in chunks.items():
                method,config,metric = key
                records = np.concatenate(blocks)
                budget = 56 if phase=="test" else 14
                cut = float(paired.cutoff(records,budget))
                passed = records["valid"] & (records["score"] > cut)
                legal = records["image_ok"] >= 0
                assert (passed & ~legal).sum() == budget
                if phase=="development":
                    totals[key] += int((passed & legal & (records["tx"]==records["winner"])).sum())
                elif phase=="calibration":
                    thresholds[method] = cut
                else:
                    if method=="Guo":
                        with np.load(IMAGES/f"Guo_{label}.npz") as z:
                            images = z["packets"]
                    else:
                        images = records.copy()
                        with np.load(OUT/f"commin/packets_{label}.npz") as z:
                            for col in ("rx","tx","source"):
                                np.testing.assert_array_equal(z[col], records[col])
                            images["image_ok"] = z["CommIN"]
                    stats,_ = collect(images,records,cut)
                    if historical_reader and snr==8:
                        former, old_metric = historical_reader["choices"][method]
                        if config == tuple(former) and metric == old_metric:
                            control8[method] = dict(config=former, metric=metric, direct=stats,
                                                    supervised=historical_reader["snr"]["8"][method]["metrics"])
                    if (config,metric) != chosen[method]:
                        continue
                    entry = dict(metrics=stats, matched_cut=cut)
                    if snr==8:
                        entry["frozen8"],_ = collect(images,records,thresholds[method])
                    summaries.setdefault(label,{})[method] = entry
                    records["image_ok"] = images["image_ok"]
                    np.savez_compressed(directory/f"{method}_{label}.npz",packets=records)
            print(phase,snr,summaries.get(label,"done"),flush=True)
        if phase=="development":
            for method in NAMES:
                _, config, metric = max((k for k in totals if k[0]==method),key=totals.get)
                chosen[method] = (config,metric)
            save("selection.json",dict(chosen=chosen,development_correct={str(k):v for k,v in totals.items()}),directory)
        if phase=="calibration":
            save("calibration.json",dict(thresholds=thresholds,unknown=1024,accepted=14),directory)
    save("results.json",dict(snr=summaries,choices=chosen,thresholds=thresholds,partitions=partitions,
                             supervised_reader=use_reader, control8=control8),directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate-only",action="store_true")
    p.add_argument("--with-identity-reader",action="store_true",
                   help="Reproduce the additional identity-supervised readout comparison.")
    args = p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    sweep.e.seed(SEED)
    tx = simulator_transmitter()
    if not args.evaluate_only and (args.with_identity_reader or not (DEST/"weights.pt").exists()):
        fit(tx)
    run(tx,args.with_identity_reader)
