"""CSI-RFF Algorithm 1 and Manhattan KNN on the project's single-chain waveform."""
import json
import math

import numpy as np
import torch

from measurements import (BASE, DEV, HERE, Frontend, cohort, cut_at_budget, image_flags,
                          load_reviewed, measure, score_record, tally)


def roughness(x):
    return x.diff(dim=-1).var(dim=-1)


def fingerprint(x, cutoff):
    use = roughness(x) < cutoff
    weight = use[...,None]
    count = weight.sum(-2).clamp_min(1)
    mean = (x*weight).sum(-2,keepdim=True) / count[...,None]
    deviation = (x-mean).abs()
    std = ((deviation.square()*weight).sum(-2,keepdim=True)/count[...,None]).sqrt()
    keep = weight & (deviation <= std + 1e-8)
    denoised = torch.where(keep.any(-2), (x*keep).sum(-2)/keep.sum(-2).clamp_min(1),mean.squeeze(-2))
    centered = denoised-denoised.mean(-1,keepdim=True)
    norm = centered.abs().square().mean(-1,keepdim=True).sqrt()
    return centered/norm.clamp_min(1e-8), use.any(-1) & (norm.squeeze(-1)>1e-8)


def scores(enroll, query, ids, num_templates, cutoff):
    library, valid_lib = fingerprint(enroll[:,:20*num_templates].reshape(5,num_templates,20,52),cutoff)
    sample, valid = fingerprint(query,cutoff)
    delta = (sample[:,None,None] - library[None]).abs().mean(-1)
    delta.masked_fill_(~valid_lib[None],float("inf"))
    k = math.isqrt(num_templates)
    winners = -delta.topk(k,largest=False).values.mean(-1)
    return score_record(winners,ids,valid), int(valid_lib.sum()), int(valid.sum())


def calibrated_library(enroll, query, ids, cutoff):
    library, lib_ok = fingerprint(enroll.reshape(5,100,20,52),cutoff)
    sample, valid = fingerprint(query,cutoff)
    assert lib_ok.all() and valid.all()
    # Compare each enrollment fingerprint with its ten closest OTHER templates.
    # A class with naturally wider dispersion should not inherit a tight class's scale.
    pair = (library[:,:,None]-library[:,None,:]).abs().mean(-1)
    pair.diagonal(dim1=1,dim2=2).fill_(torch.inf)
    same = pair.topk(10,largest=False).values.mean(-1)
    distances = (sample[:,None,None]-library[None]).abs().mean(-1)
    nearest = distances.topk(10,largest=False).values.mean(-1)
    values = -(nearest-same.mean(1))/same.std(1).clamp_min(1e-6)
    absolute = score_record(values,ids,valid)
    # Runner-up is observable. This optional rejection score preserves the
    # identity selected by the calibrated ten-neighbor matcher.
    top = values.topk(2).values
    margin = dict(absolute,score=(top[:,0]-top[:,1]).cpu().numpy())
    return absolute, margin


@torch.no_grad()
def main():
    net = load_reviewed(1701)
    target = 56
    # The absolute variance scale changes with the waveform and SNR. Determine the
    # cutoff only on historical support, and separately test the literal paper value.
    link, groups = cohort("history",net)
    front = Frontend(link)
    rough = []
    for group in groups:
        bank,_ = measure(link,group,7.9,net,front,support_count=2000,query_count=1)
        rough.append(roughness(front.micro(bank)).flatten())
    adapted = float(torch.quantile(torch.cat(rough),.99))
    arms = {"literal100":(100,.002),"knn1":(1,adapted),"knn5":(5,adapted),"knn100":(100,adapted)}
    report = {"snr":7.9,"angular_variance_quantile":.99,"historical_cutoff":adapted,
              "definitions":arms,"budget":target,"stages":{}}
    thresholds = {}
    for mode in ("development","confirmation"):
        good, truth, rx, source = image_flags(mode,7.9)
        link,groups = cohort(mode,net)
        front = Frontend(link)
        raw = {m:[] for m in [*arms,"class_normalized","class_margin"]}
        counts = {m:[0,0] for m in raw}
        for i,group in enumerate(groups):
            idx = slice(i*416,(i+1)*416)
            assert np.all(rx[idx]==group[0]) and np.array_equal(truth[idx],group[1].repeat_interleave(32).cpu())
            bank,q = measure(link,group,7.9,net,front)
            bank,q = front.micro(bank),front.micro(q)
            for m,(size,cutoff) in arms.items():
                value,nlib,nq = scores(bank,q,group[1],size,cutoff)
                raw[m].append(value)
                counts[m][0] += nlib
                counts[m][1] += nq
            for m,value in zip(("class_normalized","class_margin"),calibrated_library(bank,q,group[1],adapted)):
                raw[m].append(value)
                counts[m][0] += 500
                counts[m][1] += len(q)
        report["stages"][mode] = {}
        fields = dict(rx=rx,tx=truth,source=source,image_ok=good)
        for m,items in raw.items():
            batch = {k:np.concatenate([r[k] for r in items]) for k in items[0]}
            if mode=="development":
                thresholds[m] = cut_at_budget(batch,good<0,target)
            # With zero usable calibration fingerprints, this recipe abstains.
            cut = thresholds[m] if thresholds[m] is not None else float("inf")
            total, cells = tally(batch,cut,good,truth,rx)
            total.update(valid_query_fingerprints=counts[m][1],valid_library_fingerprints=counts[m][0])
            if counts[m][1]==0:
                total["id_correct"] = 0
                for cell in cells.values():
                    cell["id_correct"] = 0
            report["stages"][mode][m] = dict(total=total,receivers=cells)
            fields.update({m+"_"+k:v for k,v in batch.items()})
        report["thresholds"] = thresholds
        np.savez_compressed(HERE/(mode+"_csi.npz"),**fields)
        (HERE/"csi_results.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(mode,{k:v["total"] for k,v in report["stages"][mode].items()},flush=True)


if __name__ == "__main__":
    main()
