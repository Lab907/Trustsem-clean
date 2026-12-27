"""Paired single-frame captures. Only the TrustSem arm receives its own front-end products."""
import argparse
import json
import importlib.util
import numpy as np
import torch
from arms import BASE, HERE, IndependentArms
from measurements import DEV, cohort, gate, load_reviewed, score_record, sweep

_spec = importlib.util.spec_from_file_location("single_frame_holdout",BASE/"rf_baseline/holdout.py")
_holdout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_holdout)

SPEC = json.loads((BASE/"rf_baseline/selected.json").read_text())
SNRS = SPEC["snr_sweep"]
METHODS = ("full","cddm","hifi","deep")


@torch.no_grad()
def run(modes, snrs):
    net = load_reviewed(1701)
    net.thresholds[7.9] = SPEC["companion_cutoffs"]["full"]
    lp = sweep.e.lpips_model()
    for mode in modes:
        if mode == "test":
            pics,sources = _holdout.new_images(SPEC["images_seed"])
            lo,hi = SPEC["future_receivers"]
            link,groups = gate.simulated_groups(net,range(lo,hi+1),SPEC["future_tx_start"],SPEC["hardware_seed"],pics)
        else:
            sources = np.array(json.loads((BASE/"results.json").read_text())["image_ids"])
            link,groups = cohort("development",net)
        baselines = IndependentArms(link.pilot,net.codec.encode)
        for snr in snrs:
            path = HERE/f"{mode}_{snr:g}db.npz"
            if path.exists():
                continue
            records = []
            for i,(rx,ids,support,query,truth) in enumerate(groups):
                nonce = 6000000+rx*1000+round(10*snr)//5
                sup,_ = sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
                sup_raw = link.estimator.raw
                obs,_ = sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
                raw = link.estimator.raw
                seed = sweep.sampling_seed(rx,snr,1701)
                enrolled = baselines.front.observations(sup_raw)
                received = baselines.front.observations(raw)
                assert torch.allclose(received[1],obs.payload,atol=1e-6)
                ranks = {key:score_record(scores,ids,torch.isfinite(scores).all(1))
                         for key,scores in baselines.scores(enrolled,received,seed).items()}
                images = baselines.images(tuple(x[:160] for x in received),seed)
                ans = net.receive(obs,sup.bands,ids[:5].tolist(),7.9,seed,
                                  net.enrollment_background(sup,sup_raw),diagnostics=True)
                images["full"] = ans["image"][:160]
                valid = ans["valid"] & (ans["review_distance_squared"]<=net.review_limit)
                assert torch.equal(ans["accepted"],valid & (ans["score"]>net.thresholds[7.9]))
                ranks["full"] = dict(score=ans["score"].cpu().numpy(),winner=ids[ans["winner_index"].long()].cpu().numpy(),
                                     valid=valid.cpu().numpy())
                for method in METHODS:
                    val = sweep.e.quality(lp,images[method],truth)
                    ok = np.r_[(val["mse"]<=sweep.original.CUT).int().cpu().numpy(),np.full(256,-1)]
                    rank = ranks[method]
                    records.append(np.rec.fromarrays([np.repeat(method,416),np.full(416,rx),
                        ids.repeat_interleave(32).cpu().numpy(),np.tile(sources[i*37+5:(i+1)*37],13),ok,
                        rank["winner"],rank["score"],rank["valid"],
                        *[np.r_[val[k].cpu().numpy(),np.full(256,np.nan)] for k in ("psnr","ssim","lpips")]],
                        names="method,rx,tx,source,image_ok,winner,score,valid,psnr,ssim,lpips"))
            a = np.concatenate(records)
            assert np.isfinite(a["score"]).all()
            for key in ("rx","tx","source"):
                for method in METHODS[1:]:
                    assert np.array_equal(a[a["method"]=="full"][key],a[a["method"]==method][key])
            if mode=="test":
                suffix = "" if snr==7.9 else f"_{snr:g}db"
                old = np.load(BASE/"rf_baseline"/f"holdout_packets{suffix}.npz")["records"]
                saved = old[old["method"]=="full"]
                fresh = a[a["method"]=="full"]
                for key in ("rx","tx","source","image_ok","winner"):
                    assert np.array_equal(saved[key],fresh[key]),key
                assert np.allclose(saved["score"],fresh["score"],atol=2e-6)
                assert np.array_equal(saved["accepted"],fresh["valid"]&(fresh["score"]>net.thresholds[7.9]))
            np.savez_compressed(path,records=a)
            print(mode,snr,len(a),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",nargs="+",default=["cal","test"],choices=["cal","test"])
    p.add_argument("--snr",type=float,nargs="+",default=[7.9]+[s for s in SNRS if s!=7.9])
    args = p.parse_args()
    run(args.mode,args.snr)
