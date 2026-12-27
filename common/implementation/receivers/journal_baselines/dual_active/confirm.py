"""Confirm the 7.9-dB common-risk thresholds on disjoint hardware and pictures."""
import copy
import json
import os
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch

from evaluate import BASE, OUT, DEV, NoisePredictor, CSIPayload, gate, load_reviewed, rf_arm, sweep
from evaluate_paired import guided
from multiple_csi import multiple
from semantic import WEIGHTS, denoise_code, pilot_sigma


def confirm_images(excluded):
    path = Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(path) as archive:
        bank = pickle.load(archive.extractfile("cifar-100-python/test"),encoding="bytes")[b"data"]
    pool = np.setdiff1d(np.arange(256, len(bank)), np.asarray(excluded))
    indices = np.random.default_rng(181547).choice(pool,16*37,replace=False)
    images = torch.as_tensor(bank[indices].reshape(-1,3,32,32),device=DEV).float()/255
    return list(images.split(37)), indices.tolist()


@torch.no_grad()
def main():
    old = json.loads((BASE/"results.json").read_text())
    settings = json.loads((OUT/"calibration.json").read_text())
    thresholds = {m:settings[m]["cut"] for m in ("cddm","hifi")}
    thresholds.update(csi20=json.loads((BASE/"multiple_csi.json").read_text())["cut"],full=old["cut"]["full"])
    with np.load(OUT/"paired.npz") as events:
        unknown = (events["snr"]==7.9) & (events["direct_image_ok"]<0)
        counts = {m:np.sort(events[m+"_score"][unknown & events[m+"_pass_gate"]])[::-1] for m in thresholds}
    budget = min(map(len,counts.values()))
    for m, scores in counts.items():
        if len(scores)>budget:
            thresholds[m] = max(thresholds[m],float(scores[budget]))
    print("locking cutoffs; calibration false accepts",budget,thresholds,flush=True)
    sweep.e.seed(72)
    net = load_reviewed(1701)
    models = [NoisePredictor(c).to(DEV).eval().requires_grad_(False) for c in (8,3,8)]
    cddm, hifi, rf_prior = models
    semantic = torch.load(WEIGHTS,map_location=DEV,weights_only=True)
    cddm.load_state_dict(semantic["cddm"])
    hifi.load_state_dict(semantic["prior"])
    decoder = copy.deepcopy(net.codec)
    decoder.decoder.load_state_dict(semantic["decoder"])
    weights = torch.load(OUT/"rf_prior.pt",map_location=DEV,weights_only=True)
    rf_prior.load_state_dict(weights["state"])
    pics, image_ids = confirm_images(old["image_ids"])
    link,groups = gate.simulated_groups(net,range(33100,33116),354000,181548,pics)
    equalize = CSIPayload(link)
    net.thresholds[7.9] = thresholds["full"]
    rows, records = [], []
    for i,group in enumerate(groups):
        rx, ids, _, _, truth = group
        sup,sup_raw,obs,_,_ = sweep.observe(link,group,7.9,net)
        raw = link.estimator.raw
        seed = sweep.sampling_seed(rx,7.9,1701)
        bg = net.enrollment_background(sup,sup_raw)
        # The adapted RF policy preserves the projected score and winner, so
        # tightening its threshold does not change either or the fingerprint review.
        ans = net.receive(obs,sup.bands,ids[:5].tolist(),7.9,seed,bg)
        images = {"full":ans["image"][:160],
                  "cddm":decoder.decode(denoise_code(cddm,obs.payload[:160],pilot_sigma(raw)[:160])),
                  "hifi":guided(hifi,net,link,obs,raw,seed,old["hifi_params"],160),
                  "csi20":net.codec.decode(equalize.recover(obs,raw,settings["csi"]["mix"])[:160])}
        # Use the previously frozen base policies plus the new score cutoffs.
        assert (ans["score"][ans["accepted"]]>thresholds["full"]).all()
        outcomes = {"full":(ans["winner_index"],ans["score"],ans["accepted"])}
        for m in ("cddm","hifi","csi20"):
            if m=="csi20":
                rf = multiple(link,group,7.9,net)
            else:
                rf,_ = rf_arm(m,settings[m]["strength"],net,rf_prior,weights["scale"],group,7.9,(sup,sup_raw,obs,raw))
            outcomes[m] = rf["winner"],rf["score"],rf["valid"] & (rf["score"]>thresholds[m])
        for m,(win,score,accept) in outcomes.items():
            good = (images[m]-truth).square().mean((1,2,3))<=sweep.original.CUT
            auth = (win[:160]==sweep.LABELS)&accept[:160]
            rows.append(dict(rx=rx,method=m,legal=160,unknown=256,image=int(good.sum()),tar=int(auth.sum()),
                             far=int(accept[160:].sum()),joint=int((auth&good).sum())))
            records.append(np.rec.fromarrays([np.full(416,m),np.full(416,rx),ids.repeat_interleave(32).cpu(),
                    np.tile(image_ids[i*37+5:(i+1)*37],13),ids[win.long()].cpu(),score.cpu(),accept.cpu(),
                    np.r_[good.cpu().numpy().astype(int),np.full(256,-1)]],
                    names="method,rx,tx,source,winner,score,accepted,image_ok"))
    records = np.concatenate(records)
    totals = {}
    for m in outcomes:
        a = records[records["method"]==m]
        legal = a["image_ok"]>=0
        auth = a["accepted"] & (a["winner"]==a["tx"]) & legal
        totals[m] = dict(image=int((a["image_ok"]==1).sum()),tar=int(auth.sum()),
                         joint=int((auth & (a["image_ok"]==1)).sum()),far=int(a["accepted"][~legal].sum()))
        assert (legal.sum(),(~legal).sum())==(2560,4096)
        assert all(v==sum(r[k] for r in rows if r["method"]==m) for k,v in totals[m].items())
    print("confirmed",totals,flush=True)
    np.savez_compressed(OUT/"confirmation_packets.npz",records=records)
    (OUT/"confirmation.json").write_text(json.dumps(dict(snr=7.9,thresholds=thresholds,fit_budget=budget,
            image_ids=image_ids,first_tx=354000,hardware_seed=181548,rows=rows,totals=totals),indent=2))


if __name__ == "__main__":
    main()
