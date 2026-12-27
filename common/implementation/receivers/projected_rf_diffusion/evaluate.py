"""Run the shipping receiver and its projection-only predecessor on paired simulation packets."""
import hashlib
import json
import os
import pickle
import re
import tarfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from receiver import CurrentReceiver, ProjectedDiffusionReceiver, ROOT, STRENGTHS, f, study
from rf_projection_seven import experiment as previous

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
NEW = list(range(7400,7416))
HARDWARE_SEED = 2719611
FIRST_TX = 124800
IMAGE_SEED = 2719612
METHODS = ("projected","unconstrained","protected")


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(tmp,path)


def confirmation_images():
    path = OUT/"confirmation_images.json"
    raw_path = Path(os.environ.get("CIFAR100_TAR",Path.home()/"Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(raw_path) as dataset:
        data = pickle.load(dataset.extractfile("cifar-100-python/train"),encoding="bytes")[b"data"]
    if not path.exists():
        used = {hashlib.sha256(im.tobytes()).hexdigest() for im in data[:32000]}
        for root in [*ROOT.parent.glob("*3017*"),f.common.ROOT]:
            for manifest in root.rglob("*.json"):
                if HERE in manifest.parents or manifest.stat().st_size>8_000_000:
                    continue
                if any(s in manifest.stem.lower() for s in ("image","cohort","content","manifest")):
                    used.update(re.findall(r'"([a-f0-9]{64})"',manifest.read_text(encoding="utf8",errors="ignore")))
        rows = []
        for i in np.random.default_rng(IMAGE_SEED).permutation(np.arange(32000,len(data))):
            digest = hashlib.sha256(data[i].tobytes()).hexdigest()
            if digest not in used:
                rows.append(dict(id=int(i),sha256=digest))
                used.add(digest)
            if len(rows)==37*len(NEW):
                break
        assert len(rows)==37*len(NEW)
        atomic_json(path,rows)
    rows = f.read(path)
    assert len(rows)==len({v["sha256"] for v in rows})==37*len(NEW)
    assert all(hashlib.sha256(data[v["id"]].tobytes()).hexdigest()==v["sha256"] for v in rows)
    return torch.as_tensor(data[[v["id"] for v in rows]].reshape(-1,3,32,32),device=study.e.DEV).float()/255


def verify_edges():
    """Two identities, one-dimensional scores; include a tie, the exact cutoff, and NaN."""
    def score(_rf, coeffs, _anchors):
        signed = coeffs[:,1,0,0,0]
        return dict(score=signed.abs(),winner=(signed<0).byte(),valid=signed!=0)
    from receiver import choose_correction
    projected = torch.zeros(7,2,1,1,1)
    projected[:,1,0,0,0] = torch.tensor([.75,.75,.75,.50,-.75,0.,.75])
    proposed = torch.tensor([.90,.25,-.75,.80,-.80,.80,float("nan")]).reshape(-1,1,1,1)
    baseline = score(None,projected,None)
    with patch.object(f.common,"scores",score):
        selected,scores,steps = choose_correction(projected,proposed,None,None,.50,baseline)
    torch.testing.assert_close(steps,torch.tensor([1.,.25,.125,0.,1.,0.,0.]),atol=0,rtol=0)
    assert torch.isfinite(selected).all() and torch.equal(scores["winner"],baseline["winner"])
    assert torch.equal(scores["score"]>.50,baseline["score"]>.50)


@torch.no_grad()
def cell(stage, rx, snr, ids, pics, link, nets):
    e = study.e
    c0 = next(iter(nets.values())).codec
    nonce = 6000000+rx*1000+snr*2
    sup,_ = e.acquire(link,c0.encode(pics[:5].repeat(5,1,1,1)),ids[:5].repeat_interleave(5),rx,snr,nonce)
    support_raw = link.estimator.raw
    queries = pics[5:].repeat(13,1,1,1)
    obs,truth = e.acquire(link,c0.encode(queries),ids.repeat_interleave(32),rx,snr,nonce+1)
    for sd,net in nets.items():
        name = f"{rx}_{snr}_{sd}.npz"
        output = OUT/stage/name
        if output.exists():
            continue
        bg = net.enrollment_background(sup,support_raw)
        args = (obs,sup.bands,ids[:5].tolist(),snr,sd*10000+rx*100+snr,bg)
        result = net.receive(*args,diagnostics=True)
        fixed,raw,final = (result[k] for k in ("projected_rf","unguarded_rf","rf_bands"))
        anchors = net.rf(sup.bands[:,1]).reshape(5,5,-1)
        ref = CurrentReceiver.receive(net,*args)
        mse = (result["image"][:160]-queries[:160]).square().mean((1,2,3)).cpu().numpy()
        assert torch.equal(result["image"],ref["image"])
        assert torch.equal(result["accepted"],ref["accepted"])
        assert result["matched_identity"] == ref["matched_identity"]
        assert result["threshold"] == ref["threshold"]
        fields = dict(image_mse=mse,step=result["rf_step"].cpu().numpy(),threshold=result["threshold"])
        if stage=="replay":
            with np.load(previous.OUT/"fresh/test"/name) as z:
                fields["archived_image_mse"] = z["diffusion_frozen__mse"]
        fields["changed_coefficients"] = (fixed!=final).flatten(1).any(1).cpu().numpy()
        for tag,rf_coeffs in zip(METHODS,(fixed,raw,final)):
            coeffs = obs.bands.clone()
            coeffs[:,1] = rf_coeffs
            scores = f.common.scores(net.rf,coeffs,anchors)
            if tag=="protected":
                for key,out_name in (("score","score"),("winner","winner_index"),("valid","valid")):
                    assert torch.equal(scores[key],result[out_name])
            if stage=="replay" and tag!="protected":
                old_arm = "fixed" if tag=="projected" else "diffusion_frozen"
                with np.load(previous.OUT/"fresh/test"/name) as z:
                    for k,v in scores.items():
                        np.testing.assert_array_equal(z[old_arm+"__"+k],v.cpu().numpy())
            for k,v in scores.items():
                fields[tag+"_"+k] = v.cpu().numpy()
            picks = f.BANDS.pick[1]
            fields[tag+"_rf_mse"] = (rf_coeffs[:,picks]-truth[:,1,picks]).double().square().mean((1,2,3)).cpu().numpy()
        other = [b for b in range(8) if b not in f.BANDS.pick[1]]
        assert torch.equal(final[:,other],obs.bands[:,1,other])
        tmp = output.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**fields)
        os.replace(tmp,output)


def main():
    verify_edges()
    e = study.e
    e.seed(72)
    for stage in ("replay","confirm"):
        (OUT/stage).mkdir(parents=True,exist_ok=True)
    fresh = confirmation_images()
    src = f.read(previous.OUT/"plan.json")
    with patch.multiple(previous.prev.prior,OUT=previous.OUT,RX=src["fresh"]):
        replay = previous.prev.prior.fresh_images()
    old_hashes = {v["sha256"] for v in f.read(previous.OUT/"images.json")}
    assert old_hashes.isdisjoint(v["sha256"] for v in f.read(OUT/"confirmation_images.json"))
    sources = [HERE/"receiver.py",HERE/"evaluate.py",ROOT/"current_receiver.py",ROOT/"current_receiver.json",
               ROOT/"active_receiver.py",ROOT/"active_method.json",f.OUT/"thresholds.json",previous.OUT/"images.json",
               OUT/"confirmation_images.json",*[study.OUT/f"weights_{sd}.pt" for sd in f.SEEDS]]
    plan = dict(replay=src["fresh"],confirm=NEW,seeds=list(f.SEEDS),snrs=list(f.SNRS),strengths=list(STRENGTHS),
                hardware_seed=HARDWARE_SEED,tx_start=FIRST_TX,content_seed=IMAGE_SEED,quality_mse=study.d.last.CUT,
                primary="Same frozen threshold, per cell: no lost correct legal accepts, no extra unknown accepts, same image and joint decisions. Check actual RF coefficient changes and RF MSE versus paired simulator reference.",
                secondary="Report empirical 5/256 frontier separately; this protocol does not protect a threshold chosen after evaluation.",
                image_verification="Compare production receivers at the same batch size (416); separately record legacy legal-only image MSE (160) on replay. Initial plan remains archived. No arm, weight, gate or cohort changed.",
                sources={str(p):e.sha(p) for p in sources})
    f.common.freeze(OUT/"plan.json",plan)
    nets = {sd:ProjectedDiffusionReceiver(sd) for sd in f.SEEDS}
    for stage,receivers,images,tx,hardware in (("replay",src["fresh"],replay,src["new_tx"],src["hardware_seed"]),
                                                ("confirm",NEW,fresh,FIRST_TX,HARDWARE_SEED)):
        link = f.common.get_link()
        previous.base.d.last.prev.paired.extend_link(link,hardware,tx+16*len(receivers),receivers[-1]+1)
        for i,rx in enumerate(receivers):
            ids = torch.arange(13,device=e.DEV)+tx+16*i
            for snr in f.SNRS:
                cell(stage,rx,snr,ids,images[37*i:37*i+37],link,nets)
            print(stage,rx,flush=True)
    from projected_rf_diffusion.results_report import report
    report(OUT,plan)


if __name__=="__main__":
    main()
