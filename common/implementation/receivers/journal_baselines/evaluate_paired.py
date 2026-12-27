"""Evaluate three paper-method adaptations on identically observed, labelled packets."""
import copy
import json
from itertools import product

import numpy as np
import torch

from semantic import DEV, HERE, WEIGHTS, NoisePredictor, denoise_code, guided_image, pilot_sigma, sweep
from snr_operating_point import preamble_distance_gate as gate
from snr_operating_point.pilot_review import load_reviewed

SNRS = (5., 7.9, 10., 15., 20., 25.)
METHODS = ("direct", "cddm", "hifi", "csi", "full")


def csi_extractor(link):
    # Each of 52 groups contributes its best-excited tone of the 256-point simulation pilot.
    p = link.pilot
    reference = torch.fft.fft(p)
    non_dc = torch.arange(1,len(p),device=DEV)
    k = torch.stack([a[reference[a].abs().argmax()] for a in torch.tensor_split(non_dc,52)])
    taps = torch.arange(-8,9,device=DEV)
    q = torch.linalg.qr(torch.exp(-2j*torch.pi*k[:,None]*taps/len(p)))[0]
    def extract(bands):
        aligned = sweep.e.inverse(bands[:,1]) + p
        h = torch.fft.fft(aligned)[:,k] / reference[k]
        spectrum = torch.zeros_like(aligned)
        spectrum[:,k] = h
        peak = torch.fft.ifft(spectrum).abs().argmax(1)
        h *= torch.exp(2j*torch.pi*peak[:,None]*k/len(p))
        h = h / h.mean(1,keepdim=True)
        smooth = (h @ q.conj()) @ q.T
        return h * smooth.conj() / smooth.abs().square().clamp_min(1e-12)
    return extract


def csi_fingerprint(repeats):
    mean = repeats.mean(1,keepdim=True)
    dist = (repeats-mean).abs()
    keep = dist <= dist.square().mean(1,keepdim=True).sqrt()+1e-7
    count = keep.sum(1)
    x = torch.where(count>0,(repeats*keep).sum(1)/count.clamp_min(1),mean[:,0])
    x = x-x.mean(1,keepdim=True)
    return x / x.abs().square().mean(1,keepdim=True).sqrt().clamp_min(1e-7)


def rank_csi(template,query):
    distances = (query[:,None]-template[None]).abs().square().mean(-1)
    best, idx = (-distances).topk(2)
    assert torch.isfinite(best).all()
    return dict(score=best[:,0],winner=idx[:,0],valid=best[:,0]>best[:,1])


def csi_scores(link, support, observed):
    extract = csi_extractor(link)
    template = csi_fingerprint(extract(support.bands).reshape(5,5,52))
    return rank_csi(template,csi_fingerprint(extract(observed.bands)[:,None]))


def guided(prior, net, link, obs, raw, seed, params, n):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    chunks = []
    for start in range(0,n,40):
        end = min(start+40,n)
        y = obs.payload[start:end]
        direct = net.codec.decode(y)
        chunks.append(guided_image(prior,net.codec,link.estimator.forward_channel,y,obs.taps[start:end],
                                   pilot_sigma(raw)[start:end],direct,generator,*params))
    return torch.cat(chunks)


@torch.no_grad()
def calibrate(net, prior, metric):
    data = sweep.encode_groups(sweep.fit_groups(),net)
    link, groups = data
    cut = {}
    for group in groups:
        sup, _, obs, direct, _ = sweep.observe(link,group,7.9,net)
        for name, scores in (("direct",direct),("csi",csi_scores(link,sup,obs))):
            unknown = scores["score"][160:][scores["valid"][160:]]
            cut[name] = max(cut.get(name,-float("inf")),unknown.topk(6).values[-1].item())
    # Select warm-start scale and guidance on historical receivers, before opening test data.
    values = {key:[] for key in product((.06,.15,.35,.65), (.25,1.,4.,12.,32.))}
    for snr in (5.,15.,25.):
        for group in groups[:2]:
            _, _, obs, _, _ = sweep.observe(link,group,snr,net)
            for params, losses in values.items():
                reconstruction = guided(prior,net,link,obs,link.estimator.raw,4119,params,32)
                losses.append(float(metric(reconstruction,group[-1][:32],normalize=True).mean()))
    selected = min(values,key=lambda k: np.mean(values[k]))
    return cut, selected, {str(k):float(np.mean(v)) for k,v in values.items()}


@torch.no_grad()
def main():
    sweep.e.seed(72)
    net = load_reviewed(1701)
    weights = torch.load(WEIGHTS,map_location=DEV,weights_only=True)
    cddm, prior = [NoisePredictor(c).to(DEV).eval().requires_grad_(False) for c in (8,3)]
    cddm.load_state_dict(weights["cddm"])
    prior.load_state_dict(weights["prior"])
    decoder = copy.deepcopy(net.codec)
    decoder.decoder.load_state_dict(weights["decoder"])
    metric = sweep.e.lpips_model()
    cuts, params, grid = calibrate(net,prior,metric)
    cuts["full"] = net.thresholds[7.9]
    print("calibration",cuts,params,flush=True)
    pics, image_ids = gate.new_images()
    link, groups = gate.simulated_groups(net,range(33000,33016),350000,2026121503,pics)
    report = dict(snr=SNRS, seed=1701, test_receivers=[g[0] for g in groups], image_ids=image_ids,
                  cut=cuts, reviewed_max_d2=net.review_limit, quality_mse=sweep.original.CUT,
                  hifi_params=params, historical_lpips=grid, methods=METHODS, results=[])
    packets = {key: [] for key in ("snr","rx","tx","source","query_index","method","score","winner",
                                    "pass_gate","psnr","ssim","lpips","image_ok")}
    archive = json.loads((gate.OUT / "results.json").read_text())["stages"]["fresh_hardware"]["7.9"]["cells"]
    for snr in SNRS:
        for group_idx, group in enumerate(groups):
            rx, ids, _, _, truth = group
            sup, sup_raw, obs, direct, _ = sweep.observe(link,group,snr,net)
            raw = link.estimator.raw
            csi = csi_scores(link,sup,obs)
            background = net.enrollment_background(sup,sup_raw)
            sampler_seed = sweep.sampling_seed(rx,snr,1701)
            ans = net.receive(obs,sup.bands,ids[:5].tolist(),7.9,sampler_seed,background)
            images = dict(direct=net.codec.decode(sweep.e.inverse(obs.bands[:160,0])),
                          full=ans["image"][:160],
                          cddm=decoder.decode(denoise_code(cddm,obs.payload[:160],pilot_sigma(raw)[:160])),
                          hifi=guided(prior,net,link,obs,raw,sampler_seed,params,160))
            qualities = {name:sweep.e.quality(metric,x,truth) for name,x in images.items()}
            targets = ids.repeat_interleave(32).cpu().numpy()
            indices = np.tile(np.arange(32),13)
            source = np.tile(image_ids[group_idx*37+5:(group_idx+1)*37],13)
            for name in METHODS:
                q = qualities["direct" if name=="csi" else name]
                if name=="full":
                    score, winner, accept = ans["score"],ans["winner_index"],ans["accepted"]
                else:
                    rf = csi if name=="csi" else direct
                    score, winner = rf["score"],rf["winner"]
                    accept = rf["valid"] & (score>cuts["csi" if name=="csi" else "direct"])
                image_ok = q["mse"] <= sweep.original.CUT
                auth = accept[:160] & (winner[:160]==sweep.LABELS)
                both = image_ok & auth
                if name=="full" and snr==7.9:
                    old = next(r for r in archive if r["rx"]==rx and r["seed"]==1701)
                    assert int(both.sum())==old["protected"] and int(accept[160:].sum())==old["unknown"]-old["rejected_unknown"]
                row = dict(method=name,snr=snr,rx=rx,legal=160,unknown=256,
                           image=int(image_ok.sum()),tar=int(auth.sum()),joint=int(both.sum()),
                           image_only=int((image_ok & ~auth).sum()),rf_only=int((auth & ~image_ok).sum()),
                           far=int(accept[160:].sum()),**{k:float(q[k].mean()) for k in ("psnr","ssim","lpips")})
                report["results"].append(row)
                def extend(key, arr):
                    packets[key].append(np.asarray(arr))
                for k,x in (("snr",snr),("rx",rx),("method",name)):
                    extend(k,np.repeat(x,416))
                for k,x in (("tx",targets),("source",source),("query_index",indices),
                            ("score",score.cpu()),("winner",ids[winner.long()].cpu()),("pass_gate",accept.cpu()),
                            ("image_ok",np.r_[image_ok.cpu().numpy().astype(int),np.full(256,-1)])):
                    extend(k,x)
                for k in ("psnr","ssim","lpips"):
                    extend(k,np.r_[q[k].cpu().numpy(),np.full(256,np.nan)])
        print("evaluated",snr,flush=True)
        sweep.original.save(HERE/"results.json",report)
    np.savez_compressed(HERE/"packets.npz", **{k:np.concatenate(v) for k,v in packets.items()})


if __name__ == "__main__":
    main()
