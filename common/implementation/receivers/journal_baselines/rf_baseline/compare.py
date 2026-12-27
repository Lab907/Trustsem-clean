"""Evaluate open-set DeepCRF few-shot transfer and export the updated four receivers."""
import json

import numpy as np
import torch

from deepcrf import DeepCRF, score_fused
from measurements import (BASE, DEV, HERE, Frontend, cohort, cut_at_budget, image_flags,
                          load_reviewed, measure, score_record, tally)
from evaluate_paired import SNRS


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


@torch.no_grad()
def evaluate_fingerprints(model, net, link, groups, snr, repeats, good, truth, rx):
    raw = {n:[] for n in repeats}
    front = Frontend(link)
    for i,group in enumerate(groups):
        idx = slice(i*416,(i+1)*416)
        assert np.all(rx[idx]==group[0]) and np.array_equal(truth[idx],group[1].repeat_interleave(32).cpu())
        bank,q = measure(link,group,snr,net,front,support_count=5,query_count=max(repeats))
        for n in repeats:
            score = score_fused(model,bank[:, :,front.order],q[:,:n,front.order])
            raw[n].append(score_record(score,group[1],torch.isfinite(score).all(1)))
    return {n:{k:np.concatenate([r[k] for r in parts]) for k in parts[0]} for n,parts in raw.items()}


@torch.no_grad()
def main():
    net = load_reviewed(1701)
    model = DeepCRF().to(DEV).eval()
    model.load_state_dict(torch.load(HERE/"deepcrf.pt",map_location=DEV,weights_only=True))
    previous = json.loads((BASE/"dual_active/confirmation.json").read_text())
    cuts = {}
    for mode in ("development","confirmation"):
        link, groups = cohort(mode,net)
        snrs = (7.9,5.,10.,15.,20.,25.) if mode=="development" else (7.9,)
        rows = []
        fields = []
        for snr in snrs:
            good,truth,rx,source = image_flags(mode,snr)
            repeats = (1,4,20) if snr==7.9 else (4,)
            raw = evaluate_fingerprints(model,net,link,groups,snr,repeats,good,truth,rx)
            if mode=="development" and snr==7.9:
                cuts = {n:cut_at_budget(v,good<0,56) for n,v in raw.items()}
                assert all(c is not None for c in cuts.values())
                save_json(HERE/"deepcrf_thresholds.json",cuts)
            for n,batch in raw.items():
                row,cells = tally(batch,cuts[n],good,truth,rx)
                rows.append(dict(method="deepcrf",queries=n,snr=snr,**row,receivers=cells))
                passed = batch["valid"] & (batch["score"]>cuts[n])
                fields.append(np.rec.fromarrays([rx,truth,source,np.full(len(rx),snr),np.full(len(rx),n),
                     good,batch["winner"],batch["score"],passed],names="rx,tx,source,snr,queries,image_ok,winner,score,accepted"))
            for m in ("cddm","hifi","full"):
                if mode=="development":
                    with np.load(BASE/"dual_active/paired.npz") as all_data:
                        mask = all_data["snr"]==snr
                        a = {k:all_data[m+"_"+k][mask] for k in ("pass_gate","score","winner","image_ok")}
                    accept = a["pass_gate"] & (a["score"]>previous["thresholds"][m])
                    correct = accept & (a["winner"] == truth) & (good>=0)
                    r = dict(image=int((a["image_ok"]==1).sum()),tar=int(correct.sum()),
                             far=int(accept[good<0].sum()),joint=int((correct & (a["image_ok"]==1)).sum()))
                else:
                    r = previous["totals"][m]
                rows.append(dict(method=m,snr=snr,**r))
            print(mode,snr,[(r.get("queries"),r["tar"],r["far"]) for r in rows if r["snr"]==snr and r["method"]=="deepcrf"],flush=True)
        save_json(HERE/(mode+"_deepcrf.json"),rows)
        np.savez_compressed(HERE/(mode+"_deepcrf.npz"),records=np.concatenate(fields))


if __name__ == "__main__":
    main()
