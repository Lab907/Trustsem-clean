"""Replay the public receiver, and independently rescore its emitted RF coefficients."""
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from receiver import CurrentReceiver, f, study
from projected_rf_diffusion import evaluate as first
from projected_rf_diffusion.calibrated_receiver import CalibratedProjectedReceiver
from projected_rf_diffusion.results_report import digest, save

OUT = first.OUT / "calibrated"


@torch.no_grad()
def verify_cell(stage, rx, snr, ids, pics, link, nets):
    e = study.e
    nonce = 6000000 + rx*1000 + snr*2
    codec = next(iter(nets.values())).codec
    sup, _ = e.acquire(link, codec.encode(pics[:5].repeat(5,1,1,1)),
                       ids[:5].repeat_interleave(5), rx, snr, nonce)
    raw = link.estimator.raw
    images = pics[5:].repeat(13,1,1,1)
    obs, truth = e.acquire(link, codec.encode(images), ids.repeat_interleave(32), rx, snr, nonce+1)
    selected = f.BANDS.pick[1]
    protected = [b for b in range(8) if b not in selected]
    for seed, net in nets.items():
        filename = f"{rx}_{snr}_{seed}.npz"
        dest = OUT/stage/filename
        if dest.exists():
            continue
        bg = net.enrollment_background(sup, raw)
        args = (obs,sup.bands,ids[:5].tolist(),snr,seed*10000+rx*100+snr,bg)
        out = net.receive(*args, diagnostics=True)
        anchors = net.rf(sup.bands[:,1]).reshape(5,5,-1)
        full = obs.bands.clone()
        full[:,1] = out["rf_bands"]
        scores = f.common.scores(net.rf, full, anchors)
        fixed = out["projected_rf"]
        changed = (full[:,1]!=fixed).flatten(1).any(1)
        assert torch.equal(full[:,1,protected],obs.bands[:,1,protected])
        assert not changed[out["rf_score_rounds"]==0].any()
        assert torch.equal(out["accepted"],scores["valid"] & (scores["score"]>out["threshold"]))
        assert out["matched_identity"] == [int(ids[i]) for i in scores["winner"].tolist()]
        fields = dict(score_rounds=out["rf_score_rounds"].cpu().numpy(),actual=changed.cpu().numpy())
        with np.load(first.OUT/stage/filename) as z:
            assert out["threshold"]==float(z["threshold"])
            for key, returned in (("score","score"),("winner","winner_index"),("valid","valid")):
                assert torch.equal(scores[key],out[returned])
                fields[key] = scores[key].cpu().numpy()
                np.testing.assert_array_equal(fields[key], z["projected_"+key])
            mse = (out["image"][:160]-images[:160]).square().mean((1,2,3)).cpu().numpy()
            np.testing.assert_array_equal(mse,z["image_mse"])
            def rf_error(coeffs):
                return (coeffs[:,selected]-truth[:,1,selected]).double().square().mean((1,2,3)).cpu().numpy()
            np.testing.assert_array_equal(rf_error(fixed),z["projected_rf_mse"])
            fields.update(rf_mse=rf_error(full[:,1]), image_mse=mse)
        if rx in (5200,7400) and snr==5 and seed==1701:
            original = CurrentReceiver.receive(net,*args)
            assert torch.equal(original["image"],out["image"])
            single = type(obs)(**{k:getattr(obs,k)[:1] for k in ("bands","taps","noise","payload")})
            one = (single,*args[1:])
            def sync():
                if single.bands.is_cuda:
                    torch.cuda.synchronize()
            times = {"projection_only":[],"calibrated":[]}
            for rep in range(6):
                for key in (list(times) if rep%2==0 else list(reversed(times))):
                    sync()
                    start = time.perf_counter()
                    if key=="calibrated":
                        with torch.inference_mode():
                            res = net.receive(*one)
                    else:
                        res = CurrentReceiver.receive(net,*one)
                    sync()
                    if rep:
                        times[key].append((time.perf_counter()-start)*1000)
                    if key=="calibrated":
                        one_rf = res["score"]
                    else:
                        original_score = res["score"]
                assert torch.equal(one_rf,original_score)
            fields.update({name+"_ms":np.array(values) for name,values in times.items()})
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**fields)
        os.replace(tmp,dest)


def main():
    e = study.e
    e.seed(72)
    previous = first.previous
    src = f.read(previous.OUT/"plan.json")
    for stage in ("replay","confirm"):
        (OUT/stage).mkdir(parents=True,exist_ok=True)
    sources = [Path(__file__), first.HERE/"calibrated_receiver.py",first.HERE/"receiver.py",
               first.OUT/"plan.json",first.OUT/"verification.json"]
    plan = dict(sources={str(p):digest(p) for p in sources},max_gradient_updates=10,
                acceptance="Recompute the frozen RF matcher on the actual corrected RF coefficients. Exact equality of score, winner and validity to fixed projection; fall back per packet.",
                eval="Reuse both cohorts of the first-stage evaluation. This second rule was designed after inspecting the first-stage ranking failure. No cohort or receiver tuning; no independent third cohort claimed.",
                rf_metric="Mean squared error to paired simulation RF reference in three target bands (legal and unknown reported separately).")
    f.common.freeze(OUT/"plan.json",plan)
    fresh = first.confirmation_images()
    with patch.multiple(previous.prev.prior,OUT=previous.OUT,RX=src["fresh"]):
        old = previous.prev.prior.fresh_images()
    nets = {sd:CalibratedProjectedReceiver(sd) for sd in f.SEEDS}
    for stage,receivers,images,tx,hw in (("replay",src["fresh"],old,src["new_tx"],src["hardware_seed"]),
                                        ("confirm",first.NEW,fresh,first.FIRST_TX,first.HARDWARE_SEED)):
        link = f.common.get_link()
        previous.base.d.last.prev.paired.extend_link(link,hw,tx+16*len(receivers),receivers[-1]+1)
        for i,rx in enumerate(receivers):
            ids = torch.arange(13,device=e.DEV)+tx+16*i
            for snr in f.SNRS:
                verify_cell(stage,rx,snr,ids,images[37*i:37*i+37],link,nets)
            print(stage,rx,flush=True)
    from projected_rf_diffusion.score_report import report
    report(OUT)


if __name__=="__main__":
    main()
