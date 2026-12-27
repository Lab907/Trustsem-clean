"""Prelocked 7.9-dB test on disjoint receivers, transmitters and CIFAR-100 images."""
import copy
import argparse
import hashlib
import os
import pickle
import tarfile
from pathlib import Path
import json

import numpy as np
import torch

from compare import DeepCRF, score_fused, save_json
from measurements import (BASE, DEV, HERE, Frontend, gate, load_reviewed, measure,
                          score_record, sweep, tally)
from restore_csi import scores
from evaluate_paired import csi_fingerprint, guided, rank_csi
from semantic import WEIGHTS, denoise_code, pilot_sigma
from evaluate import NoisePredictor, rf_arm


def new_images(seed):
    old = json.loads((BASE/"results.json").read_text())
    confirmation = json.loads((BASE/"dual_active/confirmation.json").read_text())
    excluded = np.r_[np.arange(256),old["image_ids"],confirmation["image_ids"]]
    path = Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(path) as archive:
        bank = pickle.load(archive.extractfile("cifar-100-python/test"),encoding="bytes")[b"data"]
    source = np.random.default_rng(seed).choice(np.setdiff1d(np.arange(len(bank)),excluded),592,replace=False)
    assert len(set(source) & set(excluded))==0
    images = torch.as_tensor(bank[source].reshape(-1,3,32,32),device=DEV).float()/255
    return list(images.split(37)), source


@torch.no_grad()
def main(snr):
    spec = json.loads((HERE/"selected.json").read_text())
    assert hashlib.sha256((HERE/"deepcrf.pt").read_bytes()).hexdigest()==spec["weights_sha256"]
    old = json.loads((BASE/"results.json").read_text())
    settings = json.loads((BASE/"dual_active/calibration.json").read_text())
    restored = json.loads((HERE/"csi_results.json").read_text())
    cuts = {**spec["companion_cutoffs"],"knn100":restored["thresholds"]["knn100"]}
    cuts.update({"deep"+n:v for n,v in spec["cutoffs"].items()})
    net = load_reviewed(1701)
    net.thresholds[7.9] = cuts["full"]
    deep = DeepCRF().to(DEV).eval()
    deep.load_state_dict(torch.load(HERE/"deepcrf.pt",map_location=DEV,weights_only=True))
    cddm,hifi,rf_prior = [NoisePredictor(c).to(DEV).eval().requires_grad_(False) for c in (8,3,8)]
    weights = torch.load(WEIGHTS,map_location=DEV,weights_only=True)
    cddm.load_state_dict(weights["cddm"])
    hifi.load_state_dict(weights["prior"])
    decoder = copy.deepcopy(net.codec)
    decoder.decoder.load_state_dict(weights["decoder"])
    rf = torch.load(BASE/"dual_active/rf_prior.pt",map_location=DEV,weights_only=True)
    rf_prior.load_state_dict(rf["state"])
    pictures, sources = new_images(spec["images_seed"])
    lo,hi = spec["future_receivers"]
    link,groups = gate.simulated_groups(net,range(lo,hi+1),spec["future_tx_start"],spec["hardware_seed"],pictures)
    front = Frontend(link)
    metric = sweep.e.lpips_model()
    packets = []
    for i,group in enumerate(groups):
        rx,ids,_,_,truth = group
        sup,sup_raw,obs,_,_ = sweep.observe(link,group,snr,net)
        raw = link.estimator.raw
        seed = sweep.sampling_seed(rx,snr,1701)
        ans = net.receive(obs,sup.bands,ids[:5].tolist(),7.9,seed,net.enrollment_background(sup,sup_raw))
        predictions = {"full":ans["image"][:160],
             "cddm":decoder.decode(denoise_code(cddm,obs.payload[:160],pilot_sigma(raw)[:160])),
             "hifi":guided(hifi,net,link,obs,raw,seed,old["hifi_params"],160),
             "csi":net.codec.decode(front.recover(obs,raw,settings["csi"]["mix"])[:160])}
        quality = {m:sweep.e.quality(metric,img,truth) for m,img in predictions.items()}
        outcomes = {"full":dict(score=ans["score"].cpu().numpy(),winner=ids[ans["winner_index"].long()].cpu().numpy(),
                                valid=ans["accepted"].cpu().numpy())}
        for m in ("cddm","hifi"):
            rank,_ = rf_arm(m,settings[m]["strength"],net,rf_prior,rf["scale"],group,snr,(sup,sup_raw,obs,raw))
            outcomes[m] = dict(score=rank["score"].cpu().numpy(),winner=ids[rank["winner"].long()].cpu().numpy(),
                               valid=rank["valid"].cpu().numpy())
        diagnostic = snr == spec["snr_db"]
        bank,q = measure(link,group,snr,net,front,support_count=2000 if diagnostic else 5,
                         query_count=20 if diagnostic else 4)
        for n in ((1,4,20) if diagnostic else (4,)):
            values = score_fused(deep,bank[:,:5,front.order],q[:,:n,front.order])
            outcomes["deep"+str(n)] = score_record(values,ids,torch.isfinite(values).all(1))
        if diagnostic:
            library,query = front.micro(bank),front.micro(q)
            outcomes["knn100"] = scores(library,query,ids,100,restored["historical_cutoff"])[0]
            baseline = rank_csi(csi_fingerprint(library[:,:20]),csi_fingerprint(query))
            outcomes["csi20"] = dict(score=baseline["score"].cpu().numpy(),winner=ids[baseline["winner"].long()].cpu().numpy(),
                                     valid=baseline["valid"].cpu().numpy())
        for m,batch in outcomes.items():
            val = quality[m if m in predictions else "csi"]
            good = np.r_[(val["mse"]<=sweep.original.CUT).int().cpu(),np.full(256,-1)]
            packets.append(np.rec.fromarrays([np.repeat(m,416),np.full(416,rx),ids.repeat_interleave(32).cpu(),
                   np.tile(sources[i*37+5:(i+1)*37],13),good,batch["winner"],batch["score"],
                   batch["valid"] & (batch["score"]>cuts[m]),
                   *[np.r_[val[k].cpu(),np.full(256,np.nan)] for k in ("psnr","ssim","lpips")]],
                   names="method,rx,tx,source,image_ok,winner,score,accepted,psnr,ssim,lpips"))
    all_events = np.concatenate(packets)
    totals = {}
    for m in np.unique(all_events["method"]):
        a = all_events[all_events["method"]==m]
        assert len(a)==16*416
        row,cells = tally(dict(score=a["score"],winner=a["winner"],valid=a["accepted"]),
                          cuts[m],a["image_ok"],a["tx"],a["rx"])
        row.update({k:a[k][a["image_ok"]>=0].mean().item() for k in ("psnr","ssim","lpips")})
        totals[m] = dict(total=row,receivers=cells)
    suffix = "" if snr==7.9 else "_"+format(snr,"g")+"db"
    np.savez_compressed(HERE/("holdout_packets"+suffix+".npz"),records=all_events)
    save_json(HERE/("holdout"+suffix+".json"),dict(snr=snr,image_ids=sources.tolist(),method_results=totals,thresholds=cuts))
    print("new hardware",snr,[(m,r["total"]["tar"],r["total"]["far"],r["total"]["joint"]) for m,r in totals.items()],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr",type=float,nargs="+",default=[7.9])
    for snr_db in parser.parse_args().snr:
        main(snr_db)
