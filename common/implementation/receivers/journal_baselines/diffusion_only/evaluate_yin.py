"""Match the original 16-receiver event panel and strict per-method ROC thresholds."""
import json
import math
import sys

import numpy as np
import torch
from yin import BASE,DEV,HERE,Classifier,Predictor,RGB,PilotFrontend,match,sweep
from arms import IndependentArms
from measurements import cohort,gate,load_reviewed,score_record
from evaluate_locked import SPEC,_holdout

sys.path.insert(0,str(BASE/"direct_tasks"))
from task_models import DirectDiffusionRF

OLD = (5,7.9,10,15,20,25)
NEW = (0,2,4,6.7,8.5,12)
METHODS = ("cddm","hifi","yin_feature","yin_payload","full")
DTYPE = [("rx","i4"),("tx","i4"),("source","i4"),("image_ok","i1"),("score","f8"),("winner","i4"),("valid","?")]


def load(model,file):
    model.load_state_dict(torch.load(HERE/file,weights_only=True,map_location=DEV))
    return model.to(DEV).eval().requires_grad_(False)


def packet(rx,ids,sources,rank,image,truth):
    a = np.empty(416,dtype=DTYPE)
    a["rx"] = rx
    a["tx"] = ids.repeat_interleave(32).cpu().numpy()
    a["source"] = np.tile(sources,13)
    a["image_ok"] = np.r_[(image-truth).square().mean((1,2,3)).le(sweep.original.CUT).cpu().numpy()
                           if image is not None else np.zeros(160,bool),np.full(256,-1)]
    for field,v in rank.items():
        a[field] = v
    return a


def common_cuts(groups):
    eligible = {k:np.sort(a["score"][(a["image_ok"]<0)&a["valid"]])[::-1] for k,a in groups.items()}
    for budget in range(min(56,min(map(len,eligible.values()))),-1,-1):
        cuts={k:float(v[budget] if budget<len(v) else np.nextafter(v[-1],-np.inf) if len(v) else 0.)
              for k,v in eligible.items()}
        if all(np.sum(v>cuts[k])==budget for k,v in eligible.items()):
            return budget,cuts
    raise ValueError("No shared strict threshold")


def count(a,cut):
    passed = a["valid"] & (a["score"]>cut)
    legal = a["image_ok"]>=0
    hit = passed & legal & (a["winner"]==a["tx"])
    assert legal.sum()==2560 and (~legal).sum()==4096
    good = a["image_ok"]==1
    return dict(image=int(good.sum()),tar=int(hit.sum()),unknown=int((~legal&passed).sum()),joint=int((good&hit).sum()))


def get_data(mode,net):
    if mode=="development":
        link,groups = cohort(mode,net)
        src = np.array(json.loads((BASE/"results.json").read_text())["image_ids"])
    else:
        pics,src = _holdout.new_images(SPEC["images_seed"])
        lo,hi = SPEC["future_receivers"]
        link,groups = gate.simulated_groups(net,range(lo,hi+1),SPEC["future_tx_start"],SPEC["hardware_seed"],pics)
    return link,groups,src


@torch.no_grad()
def run(mode):
    dev = mode=="development"
    conf = {} if dev else json.loads((HERE/"selected.json").read_text())
    models={s:load(Classifier(),f"identity_{s}.pt") for s in ((1200,2400,3800) if dev else (conf["step"],))}
    rf = load(Predictor(),"rf_prior.pt")
    if not dev:
        prior = load(Predictor(),"payload_prior.pt")
        frozen = load(RGB(True),"frozen_readout.pt")
        rgb = load(RGB(),"image.pt")
    net = load_reviewed(1701)
    net.thresholds[7.9] = SPEC["companion_cutoffs"]["full"]
    link,groups,src = get_data(mode,net)
    front = PilotFrontend(link.pilot)
    if not dev:
        arms = IndependentArms(link.pilot,net.codec.encode)
        rf_sem = DirectDiffusionRF(link.pilot)
    summary={}
    for snr in ((7.9,) if dev else (7.9,)+tuple(sorted(set(OLD+NEW)-{7.9}))):
        # For 7.9 dB regenerate the three comparison methods and verify the archived output.
        replay = not dev and (snr in NEW or snr==7.9)
        chunk={}
        for i,(rx,ids,support,query,truth) in enumerate(groups):
            nonce = 6000000 + rx*1000 + round(10*snr)//5
            raw_enroll,_ = sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
            raw_sup = link.estimator.raw
            enroll = front.observations(raw_sup)
            obs,_ = sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
            observed = front.observations(link.estimator.raw)
            pre,y,sigma = observed
            s = rf.restore(enroll[0],enroll[2]/math.sqrt(2))
            q = torch.cat([rf.restore(v,n/math.sqrt(2)) for v,n in zip(pre.split(128),sigma.split(128))])
            source = src[i*37+5:(i+1)*37]
            for step,model in models.items():
                a,b = model(q),model(s)
                for metric in (("cosine","ratio") if dev else (conf["metric"],)):
                    scores = match(a,b,metric)
                    rank = score_record(scores,ids,torch.isfinite(scores).all(1))
                    if dev:
                        chunk.setdefault(f"{step}_{metric}",[]).append(packet(rx,ids,source,rank,None,truth))
                    else:
                        im1 = frozen(model(rf.restore(y[:160],sigma[:160])))
                        im2 = rgb(prior.restore(y[:160],sigma[:160]))
                        for name,image in (("yin_feature",im1),("yin_payload",im2)):
                            chunk.setdefault(name,[]).append(packet(rx,ids,source,rank,image,truth))
            if replay:
                seed=sweep.sampling_seed(rx,snr,1701)
                images=arms.images(tuple(v[:160] for v in observed),seed)
                for method in ("cddm","hifi"):
                    scores=rf_sem.scores(method,enroll,observed,seed)
                    rank=score_record(scores,ids,torch.isfinite(scores).all(1))
                    chunk.setdefault(method,[]).append(packet(rx,ids,source,rank,images[method],truth))
                ans=net.receive(obs,raw_enroll.bands,ids[:5].tolist(),7.9,seed,
                                net.enrollment_background(raw_enroll,raw_sup),diagnostics=True)
                valid=ans["valid"]&(ans["review_distance_squared"]<=net.review_limit)
                rank=dict(score=ans["score"].cpu().numpy(),winner=ids[ans["winner_index"].long()].cpu().numpy(),valid=valid.cpu().numpy())
                chunk.setdefault("full",[]).append(packet(rx,ids,source,rank,ans["image"][:160],truth))
        data={k:np.concatenate(v) for k,v in chunk.items()}
        if dev:
            budget,cuts=common_cuts(data)
            assert budget==56
            options={k:count(v,cuts[k])["tar"] for k,v in data.items()}
            best=max(options,key=options.get)
            st,metric=best.split("_")
            selected=dict(step=int(st),metric=metric,development_tar=options,unknown=budget,cut=cuts[best])
            (HERE/"selected.json").write_text(json.dumps(selected,indent=2))
            print("development",selected,flush=True)
            return
        if snr in OLD:
            with np.load(BASE/"direct_tasks"/f"test_{snr:g}.npz") as archive:
                old=archive["rf"]
            for k in ("cddm","hifi","full"):
                ref=old[old["method"]==k]
                if replay:
                    for field in ("rx","tx","source","image_ok","winner","valid"):
                        np.testing.assert_array_equal(data[k][field],ref[field])
                    np.testing.assert_allclose(data[k]["score"],ref["score"],atol=5e-5,rtol=2e-5)
                    # Check individual operating-point decisions, including near-threshold packets.
                    achieved, thresholds = common_cuts({"replay": data[k], "archive": ref})
                    assert achieved == 56
                    for records, name in ((data[k], "replay"), (ref, "archive")):
                        mask = records["valid"] & (records["score"] > thresholds[name])
                        if name == "replay":
                            replay_mask = mask
                        else:
                            np.testing.assert_array_equal(replay_mask, mask, err_msg=k)
                d=np.empty(len(ref),dtype=DTYPE)
                for field in d.dtype.names:
                    d[field]=ref[field]
                data[k]=d
        for k,d in data.items():
            for field in ("rx","tx","source"):
                np.testing.assert_array_equal(d[field],data["full"][field])
            assert np.isfinite(d["score"]).all()
        budget,cuts=common_cuts(data)
        rows={k:count(data[k],cuts[k]) for k in METHODS}
        assert all(v["unknown"]==budget for v in rows.values())
        assert rows["yin_feature"]["tar"]==rows["yin_payload"]["tar"]
        res=dict(matched_unknown=budget,methods=rows,cuts=cuts,
                 yin_frozen_operating_point=count(data["yin_payload"],conf["cut"]))
        np.savez_compressed(HERE/f"packets_{snr:g}db.npz",**data)
        summary[f"{snr:g}"]=res
        (HERE/"results.json").write_text(json.dumps(dict(legal=2560,unknown=4096,seed=1701,rx=[33700,33715],snr=summary),indent=2))
        print("test",snr,budget,[(k,v["joint"]) for k,v in rows.items()],flush=True)


if __name__=="__main__":
    run(sys.argv[1])
