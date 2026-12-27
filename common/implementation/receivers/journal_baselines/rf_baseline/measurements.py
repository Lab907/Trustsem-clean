"""Capture matched CSI measurements and keep the original payload event."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "dual_active"))
sys.path.insert(0, str(BASE))
from confirm import confirm_images
from evaluate_paired import DEV, gate, load_reviewed, sweep
from receivers import CSIPayload


def cohort(mode, net):
    if mode == "history":
        return sweep.encode_groups(sweep.fit_groups(), net)
    original = json.loads((BASE / "results.json").read_text())
    if mode == "development":
        pics, indices = gate.new_images()
        assert indices == original["image_ids"]
        return gate.simulated_groups(net, range(33000,33016), 350000, 2026121503, pics)
    pics, indices = confirm_images(original["image_ids"])
    archived = json.loads((BASE / "dual_active/confirmation.json").read_text())
    assert indices == archived["image_ids"]
    return gate.simulated_groups(net, range(33100,33116), 354000, 181548, pics)


class Frontend(CSIPayload):
    def __init__(self, link):
        super().__init__(link)
        self.q = torch.linalg.qr(self.dictionary[self.k])[0]
        self.order = torch.argsort((self.k+128) % 256)

    def response(self, obs):
        aligned = sweep.e.inverse(obs.bands[:,1]) + self.pilot
        return torch.fft.fft(aligned)[:,self.k] / self.reference[self.k]

    def micro(self, h):
        shape = h.shape
        h = h.reshape(-1,52)
        packed = h.new_zeros((len(h),256))
        packed[:,self.k] = h
        peak = torch.fft.ifft(packed).abs().argmax(1)
        aligned = h * torch.exp(2j*torch.pi*peak[:,None]*self.k/256)
        aligned = aligned / aligned.mean(1,keepdim=True)
        smooth = (aligned @ self.q.conj()) @ self.q.T
        return (aligned * smooth.conj() / smooth.abs().square().clamp_min(1e-12))[:,self.order].reshape(shape)


def measure(link, group, snr, net, front, support_count=2000, query_count=20):
    rx, ids, reg, queries, _ = group
    support, _, obs, _, _ = sweep.observe(link, group, snr, net)
    base = 400000000 + rx * 10000 + round(snr*10)*32
    first_support = [front.response(support).reshape(5,5,52)]
    query = [front.response(obs)]
    for i in range(1,query_count):
        more = sweep.e.acquire(link,queries,ids.repeat_interleave(32),rx,snr,base+i)[0]
        query.append(front.response(more))
    if support_count >= 20:
        for i in range(1,4):
            more = sweep.e.acquire(link,reg,ids[:5].repeat_interleave(5),rx,snr,base+24+i)[0]
            first_support.append(front.response(more).reshape(5,5,52))
    # Each extra reception has independent channel/noise draws. All enrollment
    # measurements use only the five registered device IDs and their support codes.
    for start in range(20,support_count,100):
        count = min(100,support_count-start)
        z = reg.reshape(5,5,-1)[:,torch.arange(count,device=DEV)%5].reshape(5*count,-1)
        more = sweep.e.acquire(link,z,ids[:5].repeat_interleave(count),rx,snr,
                               700000000+rx*10000+round(snr*10)*40+start//100)[0]
        first_support.append(front.response(more).reshape(5,count,52))
    enrollment = torch.cat(first_support,dim=1)
    assert enrollment.shape == (5,support_count,52)
    return enrollment, torch.stack(query,dim=1)


def image_flags(mode, snr):
    root = BASE / "dual_active"
    if mode == "confirmation":
        assert snr == 7.9
        a = np.load(root/"confirmation_packets.npz")["records"]
        a = a[a["method"]=="csi20"]
        return a["image_ok"], a["tx"], a["rx"], a["source"]
    with np.load(root/"paired.npz") as a:
        take = a["snr"] == snr
        return tuple(a[k][take] for k in ("csi20_image_ok","tx","rx","source"))


def tally(scores, cut, good, truth, rx):
    accepted = scores["valid"] & (scores["score"] > cut)
    right = scores["winner"] == truth
    legal = good>=0
    decision = {
        "image": (good==1), "id_correct": legal & right, "tar": legal & right & accepted,
        "far": ~legal & accepted, "joint": (good==1) & right & accepted
    }
    assert (legal.sum(),(~legal).sum()) == (2560,4096)
    return {k:int(v.sum()) for k,v in decision.items()}, {
        str(int(i)):{k:int(v[rx==i].sum()) for k,v in decision.items()} for i in np.unique(rx)}


def cut_at_budget(scores, unknown, budget=56):
    values = np.sort(scores["score"][unknown & scores["valid"]])[::-1]
    if len(values) <= budget:
        return None
    return float(values[budget])


def score_record(values, ids, query_valid):
    best, index = values.topk(2,dim=1)
    valid = (best[:,0] > best[:,1]) & query_valid & torch.isfinite(best[:,0])
    return dict(score=best[:,0].cpu().numpy(), winner=ids[index[:,0]].cpu().numpy(),
                valid=valid.cpu().numpy())
