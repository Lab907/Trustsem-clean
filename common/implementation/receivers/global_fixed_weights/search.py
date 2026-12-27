"""Exact finite-set band search with the released two checkpoints on the original cohort.

Rank by matched-risk same-packet passes. A partial candidate is discarded only when
its measured passes plus all remaining RF-correct passes is strictly below the incumbent.
The public receiver generates images at full batch size with the original random stream.
"""
import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from compact_inputs import experiment as ex
from compact_inputs.factory import load_compact, sha, RELEASE
from projected_rf_diffusion import main_table as table

f, e = ex.f, ex.study.e
OUT = HERE / "results"
PLAN = f.read(table.BASE / "plan.json")
BANDS = tuple(itertools.combinations(range(8), 3))
BASE = ((1, 2, 4), (1, 2, 7))
SEEDS = tuple(PLAN["seeds"])
CUT = PLAN["quality_mse"]
LABELS = np.repeat(np.arange(5), 32)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def key(ids):
    return "".join(map(str, ids))


def load_cells(nets, stage):
    first = ex.first
    if stage == "original":
        receivers, hardware, tx = PLAN["test"], PLAN["hardware"], PLAN["tx"]
        with patch.multiple(first.previous.prev.prior, OUT=table.OLD, RX=receivers):
            pictures = first.previous.prev.prior.fresh_images()
    else:
        confirm = f.read(ex.OUT / "plan.json")
        receivers, hardware, tx = confirm["confirmation"], confirm["hardware"], confirm["tx"]
        folder = ex.OUT / "confirmation"
        with patch.multiple(first, HERE=folder, OUT=folder, NEW=receivers, IMAGE_SEED=confirm["image_seed"]):
            pictures = first.confirmation_images()
    link = f.common.get_link()
    first.previous.base.d.last.prev.paired.extend_link(link, hardware, tx + 16*len(receivers), receivers[-1]+1)
    net = nets[SEEDS[0]]
    cells = {}
    for group, rx in enumerate(receivers):
        packet_images = pictures[37*group:37*(group+1)]
        query = packet_images[5:].repeat(13,1,1,1)
        ids = torch.arange(13, device=e.DEV) + tx + 16*group
        for snr in PLAN["snrs"]:
            nonce = 6000000 + rx*1000 + 2*snr
            support, _ = e.acquire(link,net.codec.encode(packet_images[:5].repeat(5,1,1,1)),
                                   ids[:5].repeat_interleave(5),rx,snr,nonce)
            bg = net.enrollment_background(support,link.estimator.raw)
            obs, _ = e.acquire(link,net.codec.encode(query),ids.repeat_interleave(32),rx,snr,nonce+1)
            cells[rx,snr] = (obs,support.bands,ids[:5].tolist(),bg,query[:160])
    return cells


def score_flags(scores, threshold):
    score, winner, valid = (scores[k].cpu().numpy() for k in ("score","winner","valid"))
    unknown = score[160:][valid[160:]]
    risk_cut = float(np.sort(unknown)[::-1][5])
    def flags(t):
        accept = valid & (score > t)
        return (winner[:160] == LABELS) & accept[:160], int(accept[160:].sum())
    matched, far = flags(risk_cut)
    fixed, frozen_far = flags(threshold)
    assert far <= 5
    return matched, fixed, far, frozen_far


def make_auth(cells, net, stage):
    bank = {}
    summary = {}
    for rf in BANDS:
        bank[rf] = {}
        with patch.object(f.BANDS,"pick",[list(BASE[0]),list(rf)]):
            for (rx,snr),(obs,sup,_,_,_) in cells.items():
                extra = {}
                f.common.add_projection(extra,obs.bands,net.link)
                direction = extra["projection"].reshape(len(obs.bands),6,32)
                delta = f.BANDS.cap(obs.bands,torch.cat((torch.zeros_like(direction),direction),1))
                projected = f.BANDS.put(obs.bands,delta)
                scores = f.common.scores(net.rf,projected,net.rf(sup[:,1]).reshape(5,5,-1))
                bank[rf][rx,snr] = score_flags(scores, net.thresholds[snr])
        flags = list(bank[rf].values())
        summary[key(rf)] = {
            "joint_upper":len(SEEDS)*sum(int(row[0].sum()) for row in flags),
            "frozen_legal":len(SEEDS)*sum(int(row[1].sum()) for row in flags),
            "matched_unknown":len(SEEDS)*sum(row[2] for row in flags),
            "frozen_unknown":len(SEEDS)*sum(row[3] for row in flags)}
    save(OUT / (stage+"_rf_bounds.json"),summary)
    return bank,summary


def seed_args(rx, snr, seed):
    return seed*10000 + rx*100 + snr


def public_cell(nets, cells, auth, sem, rf, rx, snr, seed):
    obs, sup, roster, bg, images = cells[rx,snr]
    net = nets[seed]
    with patch.object(f.BANDS,"pick",[list(sem),list(rf)]):
        result = net.receive(obs,sup,roster,snr,seed_args(rx,snr,seed),bg)
    pred = {"score":result["score"],"winner":result["winner_index"],"valid":result["valid"]}
    matched,frozen,mu,fu = score_flags(pred,net.thresholds[snr])
    a,b,m,u = auth[rf][rx,snr]
    assert np.array_equal(matched,a) and np.array_equal(frozen,b) and (mu,fu)==(m,u)
    err = (result["image"][:160]-images).square().mean((1,2,3))
    if not torch.isfinite(err).all():
        raise ValueError("nonfinite image error")
    good = err.cpu().numpy() <= CUT
    return dict(rx=rx,snr=snr,seed=seed,joint=int((good&matched).sum()),
                frozen=int((good&frozen).sum()),images=int(good.sum()),
                hit=int(frozen.sum()),unknown=fu,matched_unknown=mu,
                missed=int((~good&matched).sum()))


def rank_key(data):
    return (-data["joint"],-data["worst_group"],-data["frozen"],data["unknown"],data["id"])


def complete(sem,rf,rows,lo):
    grouped=[sum(r["joint"] for r in rows if start<=r["rx"]<start+4) for start in range(lo,lo+16,4)]
    return dict(id=key(sem)+"_"+key(rf),semantic=sem,rf=rf,status="complete",
                **{k:sum(r[k] for r in rows) for k in ("joint","frozen","unknown","images","hit","matched_unknown")},
                worst_group=min(grouped),cells=len(rows))


def evaluate_pair(stage,sem,rf,cells,nets,auth,upper,incumbent):
    ident=key(sem)+"_"+key(rf)
    path=OUT/stage/(ident+".json")
    if path.exists():
        info=f.read(path)
        if info["status"]=="complete" or (info["status"]=="excluded" and info["upper"]<incumbent):
            return info
        rows=info["rows"]
    else:
        rows=[]
    evaluated={(r["rx"],r["snr"],r["seed"]) for r in rows}
    bound=upper-sum(r["missed"] for r in rows)
    order=sorted(((rx,snr,seed) for rx,snr in cells for seed in SEEDS),
                 key=lambda c:(c[1],c[0],c[2]))
    for rx,snr,seed in order:
        if bound<incumbent:
            data=dict(id=ident,status="excluded",upper=bound,cells=len(rows),rows=rows)
            save(path,data)
            return data
        if (rx,snr,seed) in evaluated:
            continue
        r=public_cell(nets,cells,auth,sem,rf,rx,snr,seed)
        rows.append(r)
        bound-=r["missed"]
        if len(rows)%4==0:
            save(path,dict(id=ident,status="partial",upper=bound,rows=rows))
    data=complete(sem,rf,rows,min(k[0] for k in cells))
    assert data["joint"]==bound and len(rows)==96
    data["rows"]=rows
    save(path,data)
    return data


def check_original(data):
    old = f.read(ex.OUT/"original_cohort_table.json")
    reference = {(r["rx"],r["snr"],r["seed"]):r for r in old["cells"]}
    for r in data["rows"]:
        archived = reference[r["rx"],r["snr"],r["seed"]]
        assert [r[k] for k in ("frozen","images","hit","unknown")]==[archived[k] for k in ("joint","images","hit","unknown")]
    assert data["frozen"] == old["compact"]["joint"] == 13940


@torch.no_grad()
def run(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    e.seed(72)
    nets = {s:load_compact(s) for s in SEEDS}
    assert f.BANDS is f.common.e.BANDS and f.BANDS is e.BANDS
    assert all(net.thresholds==nets[SEEDS[0]].thresholds for net in nets.values())
    assert all(net.candidates==2 and net.corrections==16 for net in nets.values())
    protocol=dict(release_sha256=sha(RELEASE),source=sha(Path(__file__)),reference=sha(ex.OUT/"original_cohort_table.json"),
                  selection=PLAN["test"],quality_mse=CUT,seeds=list(SEEDS),snrs=PLAN["snrs"],per_branch=56,total=3136,
                  inputs="Frozen compact weights; reorder slots by ascending band number; reference bands fixed at 4 and 1.",
                  ranking="Max matched-risk joint (<=5/256 per cell), worst consecutive group of four RX, frozen joint, fewer frozen unknowns, lexical band tuple.",
                  certification="Strict RF upper bound minus measured image failures; complete all primary ties. Keep release unchanged.")
    f.common.freeze(OUT/"protocol.json",protocol)
    cells=load_cells(nets,"original")
    auth,bounds=make_auth(cells,nets[SEEDS[0]],"original")
    print("RF bounds",sorted(bounds.items(),key=lambda x:-x[1]["joint_upper"])[:5],flush=True)
    baseline=evaluate_pair("original",*BASE,cells,nets,auth,bounds[key(BASE[1])]["joint_upper"],-1)
    check_original(baseline)
    print("Verified 96 original cells:",baseline["frozen"],"frozen,",baseline["joint"],"matched",flush=True)
    if mode=="baseline":
        return
    pairs=list(itertools.product(BANDS,repeat=2))
    assert len(set(pairs))==3136
    best=baseline
    done=[]
    for file in (OUT/"original").glob("*.json"):
        saved=f.read(file)
        if saved["status"]=="complete" and rank_key(saved)<rank_key(best):
            best=saved
    pairs.sort(key=lambda pair:(-bounds[key(pair[1])]["joint_upper"],pair[0] not in (BASE[0],(0,1,3),(0,1,2)),pair))
    start=time.monotonic()
    for sem,rf in pairs:
        data=evaluate_pair("original",sem,rf,cells,nets,auth,bounds[key(rf)]["joint_upper"],best["joint"])
        done.append({k:v for k,v in data.items() if k!="rows"})
        if data["status"]=="complete" and rank_key(data)<rank_key(best):
            best=data
        if len(done)%8==0 or data["status"]=="complete":
            print(f'{len(done)}/3136 best {best["id"]} {best["joint"]}; elapsed {time.monotonic()-start:.0f}s',flush=True)
            save(OUT/"progress.json",dict(visited=len(done),leader=best["id"],matched=best["joint"],scope="partial until winner.json exists"))
    assert len({r["id"] for r in done})==3136
    assert all(r["status"]=="complete" or r["upper"]<best["joint"] for r in done)
    winner={k:v for k,v in best.items() if k!="rows"}
    save(OUT/"coverage.json",done)
    save(OUT/"winner.json",winner)
    cells=load_cells(nets,"confirmation")
    auth,bounds=make_auth(cells,nets[SEEDS[0]],"confirmation")
    results=[]
    for sem,rf in {BASE,(tuple(best["semantic"]),tuple(best["rf"]))}:
        results.append(evaluate_pair("confirmation",sem,rf,cells,nets,auth,bounds[key(rf)]["joint_upper"],-1))
    save(OUT/"confirmation.json",[{k:v for k,v in r.items() if k!="rows"} for r in results])
    print("Verified global winner",winner,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("baseline","search"),default="search",nargs="?")
    run(parser.parse_args().mode)
