"""Compare four frozen receivers with an 8 dB registration frozen across all query SNRs."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import joint_fit as fit
import local_distance_trial as site
import quality8 as paper
from common_thresholds import CONFIG, simulation_registry, site_lock, site_state, tally
from real_capture_compatibility.site_metric import template_distances, whiteners

OUT = fit.OUT / "four_method_site"
NAMES = ("Guo", "CommIN", "MSCBAM-DDPM", "TrustSem")
MSC = NAMES[2]
TRUST = NAMES[3]


def cpu(tensor):
    return tensor.detach().flatten(1).cpu().double().numpy()


class Readouts:
    def __init__(self, pilot):
        self.front = paper.PilotFrontend(pilot)
        self.models, _, self.pscale = paper.load_models()
        self.models.eval().requires_grad_(False)
        self.guo = paper.Models().to(paper.DEV)
        self.guo.load_state_dict(paper.weights(paper.J / "semantic_guidance/weights.pt"))
        self.iq = paper.weights(paper.J / "iq_weights.pt")
        self.identity = paper.ComplexInputID().to(paper.DEV)
        self.identity.load_state_dict(self.iq["identity"])
        self.augment = paper.EnvelopeDDPM().to(paper.DEV)
        self.augment.load_state_dict(self.iq["aug"])
        self.read = paper.ImageReadout().to(paper.DEV)
        self.read.load_state_dict(paper.weights(paper.J / "fingerprint_readout/readout.pt"))
        params = paper.weights(paper.DEST / "weights.pt")
        self.rf_inn = paper.Degradation(8).to(paper.DEV)
        self.rf_inn.load_state_dict(params["inn"])
        self.limit = params["limit"]
        self.image_inn = paper.Degradation().to(paper.DEV)
        self.image_inn.load_state_dict(paper.weights(paper.J / "composed_receivers/commin/inn.pt"))
        for model in (self.guo, self.identity, self.augment, self.read, self.rf_inn, self.image_inn):
            model.eval().requires_grad_(False)
        choices = json.loads((paper.DEST.parent / "direct_preamble_matching/selection.json").read_text())["chosen"]
        self.rf_guo = choices["Guo"][0]
        self.rf_commin = choices["CommIN"][0]
        self.image_opts = json.loads((paper.J / "composed_receivers/commin/selection.json").read_text())

    def radio(self, raw, seed):
        pre, _, level = self.front.observations(raw)
        x = paper.pilot_iq(pre, self.front)
        a = paper.guo(self.guo, "preamble", x/self.guo.rf_scale,
                      (level/(2**.5*self.guo.rf_scale)).clamp(.012,6), *self.rf_guo, seed)
        b = paper.guided_rf(x/self.pscale, (level/(2**.5*self.pscale)).clamp(.012,6),
                            self.models["rf_prior"], self.rf_inn, *self.rf_commin, self.limit, seed)
        return {NAMES[0]:cpu(a), NAMES[1]:cpu(b), MSC:cpu(self.identity(x/self.iq["input_scale"]))}

    def galleries(self, features, seed):
        f = torch.as_tensor(features[MSC], device=paper.DEV, dtype=torch.float32)
        changes = self.augment.draw(500,torch.Generator(device=paper.DEV).manual_seed(seed)).reshape(25,20,52)
        synthetic = F.normalize(f[:,None]+changes*self.iq["std"],dim=-1)
        banks = {k:v.reshape(5,5,1,-1) for k,v in features.items()}
        banks[MSC] = torch.cat((f[:,None],synthetic),1).reshape(5,5,21,52).cpu().double().numpy()
        return banks

    def images(self, raw, seed, n):
        pre, y, level = self.front.observations(raw)
        eq = self.front.equalize(y[:n],self.front.channel(pre[:n]),level[:n])
        opts = self.image_opts
        return {
            NAMES[0]:paper.guo(self.guo,"payload",paper.latent(eq),level[:n].clamp(.012,6),8,2,seed),
            NAMES[1]:paper.draw(self.models["decoder"](eq),level[:n],self.models,self.image_inn,
                                opts["steps"],opts["strength"],seed),
            MSC:self.read(paper.payload_features(self.identity,self.iq["input_scale"],self.front,raw)[:n])}


def distances(bank, bg, query, white):
    refs = [{"f": x.reshape(-1,x.shape[-1])} for x in bank]
    return template_distances(refs, {"f":bg}, {"f":query}, ("f",), {"f":white})


def calibration_distances(bank, bg, cal, white):
    # Hold out a real reference together with every synthetic descendant of it.
    own = []
    for i in range(5):
        keep = np.arange(5)!=i
        d = distances(bank[:,keep], bg[np.arange(len(bg))%5!=i], bank[:,i,0], white)
        own.extend(d.diagonal())
    scores = -distances(bank,bg,cal,white).min(1)
    return own,float(scores.max())


def calibrate(bank, bg, cal, white):
    own, background = calibration_distances(bank,bg,cal,white)
    return max(-float(np.quantile(own,.90)),background)


def acquire(link,codes,ids,rx,snr,nonce):
    obs = site.observe(link,codes,ids,rx,snr,nonce)
    return obs,link.estimator.raw


def fit_white(arms,net):
    link,groups,_ = fit.get_data("development",net)
    links = []
    for rx,ids,_,query,_ in groups:
        if rx not in range(33000,33004):
            continue
        nonce = 6000000+1000*rx+17
        _,raw = acquire(link,query,ids.repeat_interleave(32),rx,8,nonce)
        f = arms.radio(raw,nonce)
        links.extend([{k:v[i*32:(i+1)*32] for k,v in f.items()} for i in range(13)])
    assert len(links)==52
    return whiteners(links)


def roster_state(arms, net, projection, link, group, white):
    rx,ids,registered,_,_ = group
    nonce = 6000000+rx*1000+16
    sup,raw = acquire(link,registered,ids[:5].repeat_interleave(5),rx,8,nonce)
    model_bg = net.enrollment_background(sup,raw)
    feat = arms.radio(raw,nonce)
    banks = arms.galleries(feat,nonce+2)
    trust_banks = {k:v.reshape(5,5,1,-1) for k,v in site.views(net,sup.bands[:,1],projection).items()}
    def background(n,seed):
        tx = int(ids[-1])+1
        assert tx not in ids.tolist()
        codes = registered[torch.arange(n,device=ids.device)%5]
        obs,raw_bg = acquire(link,codes,torch.full((n,),tx,device=ids.device,dtype=ids.dtype),rx,8,seed)
        return arms.radio(raw_bg,seed),site.views(net,obs.bands[:,1],projection)
    bg,trust_bg = background(28,80000000+rx*100)
    cal,trust_cal = background(32,80000001+rx*100)
    cuts = {k:calibrate(banks[k],bg[k],cal[k],white[k]) for k in NAMES[:-1]}
    frozen = site_state("simulation")
    for k in trust_banks:
        np.testing.assert_allclose(trust_bg[k],frozen[f"bg_{rx}_{k}"],atol=2e-6,rtol=2e-5)
    own,background = calibration_distances(trust_banks["identity"],trust_bg["identity"],trust_cal["identity"],frozen["white_identity"])
    heat = {str(q):max(-float(np.quantile(own,q/100)),background) for q in range(90,100)}
    cuts[TRUST] = heat["90"]
    reference = site_lock()["simulation"]["score_min_exclusive"][str(rx)]
    np.testing.assert_allclose(cuts[TRUST],reference,atol=1e-5,rtol=1e-5)
    cuts[TRUST]=reference
    return sup,model_bg,banks,bg,trust_banks,trust_bg,heat,cuts


def write_json(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)


def summarize(rows):
    n=len(rows);a=int(rows["image"].sum());b=int(rows["rf"].sum());j=int(rows["joint"].sum())
    assert j<=min(a,b) and n==2560
    return dict(legal=n,image=a,rf=b,joint=j,image_rate=a/n,rf_rate=b/n,joint_rate=j/n,
                image_given_rf=j/b if b else None,rf_given_image=j/a if a else None,
                psnr=float(rows["psnr"].mean(dtype=np.float64)),ssim=float(rows["ssim"].mean(dtype=np.float64)),
                lpips=float(rows["lpips"].mean(dtype=np.float64)))


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    fit.t.seed(fit.SEED)
    net=fit.load_paper_simulation()
    bands = CONFIG["simulation_inference_bands"]
    legacy=paper.load_selected(fit.SEED)
    spec=site_lock()["simulation"]
    projection=paper.weights(fit.t.ROOT/spec["subband_projection"])
    link,groups,sources=fit.get_data("test",net)
    old_link,old_groups,old_sources=fit.get_data("test",legacy)
    np.testing.assert_array_equal(sources,old_sources)
    arms=Readouts(link.pilot)
    lp=fit.t.st.e.lpips_model()
    registry_dir = fit.t.ROOT / CONFIG["simulation_four_method_site"]
    if OUT.resolve() == registry_dir.resolve():
        raise ValueError("Choose an output directory separate from the archived registration")
    thresholds, registry = simulation_registry()
    frozen = site_state("simulation")
    heat_cutoffs = json.loads((registry_dir / "heatmap_cutoffs.json").read_text())
    white = {method: registry[f"white_{method}"] for method in NAMES[:-1]}
    states = {}
    for rx, ids, registered, _, _ in groups:
        nonce = 6000000 + rx * 1000 + 16
        sup, raw = acquire(link, registered, ids[:5].repeat_interleave(5), rx, 8, nonce)
        model_bg = net.enrollment_background(sup, raw)
        banks = {m: registry[f"gallery_{rx}_{m}"] for m in NAMES[:-1]}
        bg = {m: registry[f"bg_{rx}_{m}"] for m in NAMES[:-1]}
        trust_banks = {f: registry[f"trust_gallery_{rx}_{f}"] for f in spec["feature_fields"]}
        trust_bg = {f: frozen[f"bg_{rx}_{f}"] for f in spec["feature_fields"]}
        states[rx] = sup, model_bg, banks, bg, trust_banks, trust_bg
    for filename in ("registration.npz", "cutoffs.json", "heatmap_cutoffs.json"):
        shutil.copyfile(registry_dir / filename, OUT / filename)
    print("Loaded 8 dB registration and 64 frozen cutoffs", flush=True)
    archives=np.load(paper.OUT/"quality8.npz")
    dtype=[("rx","i4"),("tx","i4"),("source","i4"),("winner","i4"),("score","f8"),("valid","?"),
           ("mse","f4"),("psnr","f4"),("ssim","f4"),("lpips","f4"),("image","?"),("rf","?"),("joint","?")]
    protocol=dict(calibration_snr=8,registration_snr=8,training_seed=fit.SEED,inference_bands=bands,
                  cutoff_formula="max(-Q90(leave-one-real-reference-out own distance), max(background calibration score))",
                  gallery_real_per_id=5,background_model=28,background_calibration=32,
                  whiten_receivers=list(range(33000,33004)),image_min_db=CONFIG["image_psnr_min_db"],
                  registration_sha256=hashlib.sha256((OUT/"registration.npz").read_bytes()).hexdigest(),
                  cutoffs_sha256=hashlib.sha256((OUT/"cutoffs.json").read_bytes()).hexdigest())
    band_selection = json.loads((fit.OUT/"band_pair_search/table6_original_single_slot_optimum.json").read_text())
    pair = "/".join("".join(map(str, branch)) for branch in net.inference_bands.pick)
    if pair != band_selection["best_pair"]:
        raise ValueError("Frozen inference bands differ from the ordered pair selected in Table 6")
    summary={}
    for snr in [8]+[s for s in CONFIG["snr_grid_db"] if s!=8]:
        by_method={k:[] for k in NAMES}
        pilot_delta=0.0
        for i,(group,old_group) in enumerate(zip(groups,old_groups)):
            rx,ids,registered,query,truth=group
            old_rx,old_ids,_,old_query,old_truth=old_group
            assert old_rx==rx and torch.equal(ids,old_ids) and torch.equal(truth,old_truth)
            sup,model_bg,banks,bg,trust_banks,trust_bg=states[rx]
            cuts=thresholds[str(rx)]
            roster=ids[:5].cpu().numpy()
            nonce=6000000+rx*1000+round(10*snr)//5+1
            sample=fit.sweep.sampling_seed(rx,snr,fit.SEED)
            if snr!=8:
                # Replay the frozen semantic path using its original conditioning.
                image_ref,image_raw=acquire(link,registered,ids[:5].repeat_interleave(5),rx,snr,nonce-1)
                image_background=net.enrollment_background(image_ref,image_raw)
            obs,raw=acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce)
            _,old_raw=acquire(old_link,old_query,ids.repeat_interleave(32),rx,snr,nonce)
            pilot_delta=max(pilot_delta,max(float((a-b).abs().max()) for a,b in zip(raw[:2],old_raw[:2])))
            n=len(truth)
            assert n==160
            rf=arms.radio(raw,sample+1)
            o=fit.CalibratedProjectedReceiver.receive(net,obs,sup.bands,roster.tolist(),8,sample,model_bg,diagnostics=True)
            tf=site.views(net,o["rf_bands"],projection)
            low=(obs.normalized_noise>=10**(-spec["route_max_snr_db"]/10)).cpu().numpy()
            scores={k:-distances(banks[k],bg[k],rf[k][:n],white[k]) for k in NAMES[:-1]}
            d=np.empty((n,5))
            for field,route in (("identity",~low[:n]),("subband",low[:n])):
                if route.any():
                    d[route]=-distances(trust_banks[field],trust_bg[field],tf[field][:n][route],frozen["white_"+field])
            scores[TRUST]=d
            quality={}
            if snr==8:
                for method,short in zip(NAMES[:-1],("Guo","CommIN","MSCBAM")):
                    quality[method]={k:archives[f"{short}_{k}"][160*i:160*(i+1)] for k in ("psnr","ssim","lpips","mse")}
            else:
                for k,im in arms.images(old_raw,sample,n).items():
                    quality[k]={key:x.cpu().numpy() for key,x in fit.t.st.e.quality(lp,im,truth).items()}
            trust_image = o["image"] if snr==8 else fit.CalibratedProjectedReceiver.receive(
                net,obs,image_ref.bands,roster.tolist(),8,sample,image_background,diagnostics=True)["image"]
            quality[TRUST]={k:v.cpu().numpy() for k,v in fit.t.st.e.quality(lp,trust_image[:n],truth).items()}
            truth_ids=ids[:5].repeat_interleave(32).cpu().numpy()
            source=np.tile(sources[i*37+5:(i+1)*37],5)
            for k,values in scores.items():
                metrics=quality[k]
                flags=tally(values,roster,metrics["mse"],truth_ids,"simulation",cuts[k])
                rows=np.empty(n,dtype=dtype)
                rows["rx"],rows["tx"],rows["source"]=rx,truth_ids,source
                for key in metrics:rows[key]=metrics[key]
                for dst,src in (("score","score"),("winner","winner"),("valid","valid"),("image","image_ok"),("rf","rf_correct"),("joint","joint")):
                    rows[dst]=flags[src]
                by_method[k].append(rows)
        packets={k:np.concatenate(v) for k,v in by_method.items()}
        for k,a in packets.items():
            for field in ("rx","tx","source"):
                np.testing.assert_array_equal(a[field],packets[TRUST][field])
        summary[snr]={k:summarize(v) for k,v in packets.items()}
        if snr==8:
            assert [summary[8][TRUST][k] for k in band_selection["counts_order"]]==band_selection["counts"]
            with np.load(paper.OUT/"four_methods_8db.npz") as stored:
                for k,short in zip(NAMES,("Guo","CommIN","MSCBAM","TrustSem")):
                    old=stored[short]
                    for field in ("rx","tx","source"):
                        np.testing.assert_array_equal(packets[k][field],old[field][old["image_ok"]>=0])
        protocol.setdefault("image_replay_vs_shared_rf_preamble_max_delta",{})[snr]=pilot_delta
        np.savez_compressed(OUT/f"snr_{snr}.npz",**packets)
        print(snr,{k:v["joint"] for k,v in summary[snr].items()},flush=True)
    archives.close()
    grid=CONFIG["snr_grid_db"]
    with np.load(OUT/"snr_8.npz") as data:
        a=data[TRUST]
    heat=[]
    for q in range(90,100):
        threshold=np.array([heat_cutoffs[str(rx)][str(q)] for rx in a["rx"]])
        passed=a["valid"] & (a["winner"]==a["tx"]) & (a["score"]>threshold)
        heat.append([int((passed & (a["mse"].astype(float)<=10**(-p/10))).sum()) for p in (16,18,20,22)])
    assert heat[0][1]==summary[8][TRUST]["joint"]
    write_json(OUT/"heatmap.json",dict(psnr_db=[16,18,20,22],retention_pct=list(range(90,100)),
              joint_counts=heat,packets=len(a),definition="registered leave-one-out own-distance quantile; fixed background bound"))
    write_json(OUT/"results.json",dict(protocol=protocol,snr={s:summary[s] for s in grid}))
    with (OUT/"results.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["snr_db","method",*summary[8][TRUST]])
        writer.writeheader()
        for snr in grid:
            for name,row in summary[snr].items():
                writer.writerow(dict(snr_db=snr,method=name,**row))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT.parent / "four_method_site_replay",
                        help="Write a fresh replay separately from the paper's frozen registration")
    OUT = parser.parse_args().output
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()

