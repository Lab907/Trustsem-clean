"""Paired SNR sweep for the frozen model whose original total is 13,940."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from global_fixed_weights import search as original

e, f = original.e, original.f
OUT = HERE / "results.json"
GRID = [tick / 10 for tick in range(50, 251)]
LABELS = torch.arange(5, device=e.DEV).repeat_interleave(32)
LEGAL = 5120
UNKNOWN = 8192


def cohort(stage):
    first = original.ex.first
    if stage == "original":
        plan = original.PLAN
        receivers, tx, hardware = plan["test"], plan["tx"], plan["hardware"]
        with patch.multiple(first.previous.prev.prior, OUT=original.table.OLD, RX=receivers):
            images = first.previous.prev.prior.fresh_images()
    elif stage == "confirmation":
        plan = f.read(original.ex.OUT / "plan.json")
        receivers, tx, hardware = plan["confirmation"], plan["tx"], plan["hardware"]
        folder = original.ex.OUT / "confirmation"
        with patch.multiple(first, HERE=folder, OUT=folder, NEW=receivers, IMAGE_SEED=plan["image_seed"]):
            images = first.confirmation_images()
    else:
        receivers, tx, hardware = first.NEW, first.FIRST_TX, first.HARDWARE_SEED
        images = first.confirmation_images()
    link = f.common.get_link()
    first.previous.base.d.last.prev.paired.extend_link(link, hardware, tx + 16*len(receivers), receivers[-1]+1)
    groups = []
    for index, rx in enumerate(receivers):
        ids = torch.arange(13, device=e.DEV) + tx + 16*index
        groups.append((rx, images[37*index:37*(index+1)], ids))
    return link, groups


def fit_groups():
    bank, _ = e.images()
    fit = e.CFG["fit"]
    pics = torch.cat((bank[fit["support"]:fit["support"]+5], bank[fit["query"]:fit["query"]+32]))
    ids = torch.cat((torch.arange(5, device=e.DEV)+fit["known"], torch.arange(8, device=e.DEV)+fit["unknown"]))
    return f.common.get_link(), [(rx, pics, ids) for rx in f.FIT]


def encode_groups(data, net):
    link, groups = data
    encoded = []
    for rx, pics, ids in groups:
        queries = pics[5:].repeat(13,1,1,1)
        encoded.append((rx, ids, net.codec.encode(pics[:5].repeat(5,1,1,1)), net.codec.encode(queries), queries[:160]))
    return link, encoded


def observe(link, group, snr, net):
    rx, ids, registered, queries, images = group
    # Within each half-dB interval vary noise amplitude with a common link draw.
    nonce = 6000000 + rx*1000 + round(10*snr)//5
    support, _ = e.acquire(link, registered, ids[:5].repeat_interleave(5), rx, snr, nonce)
    raw = link.estimator.raw
    obs, _ = e.acquire(link, queries, ids.repeat_interleave(32), rx, snr, nonce+1)
    anchors = net.rf(support.bands[:,1]).reshape(5,5,-1)
    extra = {}
    f.common.add_projection(extra, obs.bands, net.link)
    delta = extra["projection"].reshape(len(obs.bands),6,32)
    fixed = f.BANDS.cap(obs.bands, torch.cat((torch.zeros_like(delta),delta),1))
    direct = f.common.scores(net.rf, obs.bands, anchors)
    projected = f.common.scores(net.rf, f.BANDS.put(obs.bands, fixed), anchors)
    return support, raw, obs, direct, projected


def calibrate(fit, snr, net):
    link, groups = fit
    cuts = {}
    for group in groups:
        *_, direct, projected = observe(link, group, snr, net)
        for name, scores in (("direct", direct), ("full", projected)):
            valid = scores["valid"][160:]
            cut = scores["score"][160:][valid].topk(6).values[-1].item()
            cuts[name] = max(cuts.get(name, -float("inf")), cut)
    return cuts


def flags(scores, cut):
    passed = scores["valid"] & (scores["score"] > cut)
    return passed[:160] & (scores["winner"][:160] == LABELS), int(passed[160:].sum())


def sampling_seed(rx, snr, sd):
    half_tick = round(10*snr)//5
    return sd*10000 + rx*100 + half_tick//2 + (10_000_000 if half_tick % 2 else 0)


def measure(data, nets, snr, cuts, complete):
    link, groups = data
    net = next(iter(nets.values()))
    rows = []
    for group in groups:
        rx, ids, _, _, images = group
        support, raw, obs, direct, projected = observe(link, group, snr, net)
        direct_ok, direct_unknown = flags(direct, cuts["direct"])
        full_ok, full_unknown = flags(projected, cuts["full"])
        img = net.codec.decode(e.inverse(obs.bands[:160,0]))
        direct_ok &= (img-images).square().mean((1,2,3)) <= original.CUT
        if complete:
            bg = net.enrollment_background(support,raw)
        for sd, model in nets.items():
            row = dict(rx=rx, seed=sd, direct=int(direct_ok.sum()), upper=int(full_ok.sum()),
                       direct_unknown=direct_unknown, full_unknown=full_unknown)
            if complete:
                model.thresholds[snr] = cuts["full"]
                out = model.receive(obs,support.bands,ids[:5].tolist(),snr,sampling_seed(rx,snr,sd),bg)
                assert torch.equal(out["score"],projected["score"])
                assert torch.equal(out["winner_index"],projected["winner"]) and torch.equal(out["valid"],projected["valid"])
                good = (out["image"][:160]-images).square().mean((1,2,3)) <= original.CUT
                accepted = good & full_ok
                row.update(full=int(accepted.sum()), gained=int((accepted & ~direct_ok).sum()),
                           lost=int((direct_ok & ~accepted).sum()))
            rows.append(row)
    keys = [k for k in rows[0] if k not in ("rx", "seed")]
    return {k:sum(r[k] for r in rows) for k in keys}, rows


@torch.no_grad()
def main():
    e.seed(72)
    nets = {s:original.load_compact(s) for s in original.SEEDS}
    net = next(iter(nets.values()))
    assert f.BANDS.pick == [[1,2,4], [1,2,7]] and net.candidates == 2 and net.corrections == 16
    fit = encode_groups(fit_groups(),net)
    data = encode_groups(cohort("original"),net)
    archive = f.read(original.OUT/"original/124_127.json")["rows"]
    controls = f.read(original.ex.first.OUT/"dual_control_table/summary.json")["cells"]
    old_cuts = f.read(original.table.OLD/"thresholds.json")
    report = dict(grid_db=GRID, legal=LEGAL, unknown=UNKNOWN, model="compact 124_127", historical_fit_rx=f.FIT,
                  calibration="Per method and SNR, maximum of the four historical sixth-largest valid unknown scores; strict >.",
                  selection="First maximize joint count subject to >90%, gain >=300 and fewer unknown accepts. If empty, maximize gain subject to >90% and fewer unknown accepts, then joint count.",
                  points={})
    for snr in GRID:
        cuts = calibrate(fit,snr,net)
        metrics, _ = measure(data,nets,snr,cuts,False)
        row = dict(snr=snr, cuts=cuts, **metrics)
        report["points"][snr] = row
        if snr in (5,15,25):
            for name, old in (("direct","direct"),("full","fixed")):
                assert abs(old_cuts[f"1701/{int(snr)}/{old}"]-cuts[name]) < 1e-6, (snr,cuts)
            a = [r for r in archive if r["snr"]==snr]
            b = [r["arms"]["direct"] for r in controls if r["snr"]==snr]
            assert (metrics["direct"],metrics["upper"],metrics["full_unknown"],metrics["direct_unknown"]) == (
                sum(r["joint"] for r in b),sum(r["hit"] for r in a),sum(r["unknown"] for r in a),sum(r["unknown"] for r in b))
            row["full"] = sum(r["frozen"] for r in a)
        original.save(OUT,report)
        print("screen", snr, row, flush=True)

    def rank(row,count):
        gain = count-row["direct"]
        if row["full_unknown"] >= row["direct_unknown"] or count <= .90*LEGAL:
            return (0,0,0)
        return (2,count,gain) if gain>=300 else (1,gain,count)

    def maximize(score):
        points = list(report["points"].values())
        known = [r for r in points if "full" in r]
        best = max(known,key=lambda r:score(r,r["full"]))
        for row in sorted(points,key=lambda r:score(r,r["upper"]),reverse=True):
            if score(row,row["upper"]) <= score(best,best["full"]):
                break
            if "full" not in row:
                measured, details = measure(data,nets,row["snr"],row["cuts"],True)
                assert all(row[k]==measured[k] for k in ("upper","direct","full_unknown","direct_unknown"))
                row.update(measured, cells=details)
                original.save(OUT,report)
                print("full",row["snr"],measured,flush=True)
            if score(row,row["full"]) > score(best,best["full"]):
                best = row
        return best
    best = maximize(rank)
    def rate_rank(row,count):
        if row["full_unknown"] >= row["direct_unknown"] or count<=row["direct"]:
            return (0,0)
        return (count,count-row["direct"])
    peak = maximize(rate_rank)
    report["selected_db"] = best["snr"]
    report["highest_rate_db"] = peak["snr"]
    original.save(OUT,report)
    for stage in ("confirmation","second_confirmation"):
        confirm = encode_groups(cohort(stage),net)
        report[stage] = {}
        for snr in sorted({best["snr"],peak["snr"]}):
            row = report["points"][snr]
            measured, details = measure(confirm,nets,snr,row["cuts"],True)
            report[stage][snr] = dict(snr=snr,**measured,cells=details)
            original.save(OUT,report)
            print(stage,snr,measured,flush=True)


if __name__ == "__main__":
    main()
