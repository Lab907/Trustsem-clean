"""Reproduce the frozen receiver, localize failures, and select one image-only noise correction on development receivers."""
import json
from unittest.mock import patch

import numpy as np
import torch
from iq_check import get_data
from train import DEV, HERE, load_selected, sweep
from evaluate_yin import _holdout, gate
from projected_rf_diffusion.receiver import f


OUT = HERE / "low_snr_check"
SNRS = (0, 1, 2, 8)
OPTIONS = ("full", "flat_all", "target_only", "bypass_only", "all_bands")
GATE_DB = 4.
METRIC = sweep.original.CUT


def write(name, obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def covariance_prior(codec):
    images = sweep.e.images()[0][:4500]
    clean = torch.cat([sweep.e.wave(codec.encode(x)) for x in images.split(128)]).flatten(2)
    mean = clean.mean(0)
    centered = (clean-mean).transpose(0,1).double()
    cov = centered.transpose(1,2)@centered/(len(images)-1)
    eigen, vectors = torch.linalg.eigh(cov)
    return mean, eigen.clamp_min(0).float(), vectors.float()


def filter_coeffs(bands, noise, prior):
    mean, eigen, vectors = prior
    values = bands.flatten(2)-mean
    energy = eigen[None,:,:]
    attenuation = energy/(energy+noise[:,None,None]*.5).clamp_min(1e-10)
    coordinates = torch.einsum("nbc,bcd->nbd",values,vectors)
    restored = torch.einsum("nbd,bcd->nbc",coordinates*attenuation,vectors)+mean
    return restored.reshape_as(bands)


def replay(net,link,rx,ids,support,query,truth,snr,prior):
    nonce = 6000000+1000*rx+round(10*snr)//5
    seed = sweep.sampling_seed(rx,snr,1701)
    sup,_ = sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
    bg = net.enrollment_background(sup,link.estimator.raw)
    obs,_ = sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
    r1,r2,_ = link.estimator.raw
    gain = ((r1*link.pilot.conj()).mean(1).abs()+(r2*link.pilot.conj()).mean(1).abs()).clamp_min(.1)*.5
    noise = (obs.noise/gain.square()).clamp_min(1e-8)
    db = -10*noise.log10()
    snaps = {0:[],4:[]}
    guide = f.e.observation_guide
    call = 0
    n = len(truth)
    def observe_guide(candidate,*args):
        nonlocal call
        step = call % net.corrections
        if step in snaps:
            snaps[step].append(candidate[:n,0].clone())
        call += 1
        return guide(candidate,*args)
    last = []
    def capture(_, args):
        last[:] = [args[0][:n].detach()]
    hook = net.codec.decoder.register_forward_pre_hook(capture)
    try:
        with patch.object(f.e,"observation_guide",observe_guide):
            ans = net.receive(obs,sup.bands,ids[:5].tolist(),8,seed,bg,diagnostics=True)
    finally:
        hook.remove()
    assert call == 32 and all(len(v)==2 for v in snaps.values())
    encoded = last[0].flatten(1)
    final = sweep.e.wave(torch.complex(encoded[:,:256],encoded[:,256:]))
    raw = obs.bands[:n,0]
    clean = sweep.e.wave(query[:n])
    target = net.inference_bands.pick[0]
    bypass = sorted(set(range(8))-set(target))
    torch.testing.assert_close(final[:,bypass],raw[:,bypass],atol=3e-6,rtol=1e-5)
    mses = {}
    def record(name, image):
        mses[name] = (image-truth).square().mean((1,2,3)).cpu().numpy()
    def decode(coeff):
        # Match the archived convolution batch shape to avoid a batch-dependent TF32 kernel.
        signal = sweep.e.inverse(coeff)
        payload = torch.cat((signal,signal[-1:].expand(len(query)-len(signal),-1)))
        return net.codec.decode(payload)[:n]
    record("clean_code",net.codec.decode(query[:n]))
    record("direct",decode(raw))
    for k,v in snaps.items():
        record("gdp"+str(k),decode(torch.stack(v).mean(0)))
    record("full",ans["image"][:n])
    torch.testing.assert_close(decode(final),ans["image"][:n],atol=2e-4,rtol=1e-5)
    corrected = filter_coeffs(final,noise[:n],prior)
    active = db[:n]<=GATE_DB
    mean = prior[0].reshape(8,2,32)
    flat = mean+(final-mean)/(1+noise[:n,None,None,None])
    for name,indices,estimate in (("flat_all",range(8),flat),("target_only",target,corrected),
                                  ("bypass_only",bypass,corrected),("all_bands",range(8),corrected)):
        variant = final.clone()
        variant[:,indices] = estimate[:,indices]
        mse = (decode(variant)-truth).square().mean((1,2,3))
        mses[name] = np.where(active.cpu().numpy(),mse.cpu().numpy(),mses["full"])
    dist = ans["review_distance_squared"]
    winner = ids[ans["winner_index"].long()]
    rf = dict(tx=ids.repeat_interleave(32),win=winner,score=ans["score"],valid=ans["valid"],
              distance=dist,review=dist<=net.review_limit)
    stats = dict(rx=np.full(len(query),rx),legal=np.arange(len(query))<n)
    stats.update({k:v.cpu().numpy() for k,v in rf.items()})
    errors = (final-clean).square()
    stats.update(est_snr=db[:n].cpu().numpy(),err_target=errors[:,target].sum((1,2,3)).cpu().numpy(),
                 err_bypass=errors[:,bypass].sum((1,2,3)).cpu().numpy())
    return {**stats,**mses}


def summarize(records, archive, snr, budget):
    legal = records["legal"]
    valid = records["valid"]
    review = records["review"]
    score = records["score"]
    win = records["win"]==records["tx"]
    candidates = np.sort(score[(~legal)&valid&review])[::-1]
    cutoff = float(candidates[budget]) if len(candidates)>budget else float(-np.finfo(float).max)
    passed = valid&review&(score>cutoff)
    assert (passed&~legal).sum()==budget
    hit = (win&passed)[legal]
    if archive is not None:
        for k,l in (("rx","rx"),("tx","tx"),("win","winner"),("score","score")):
            np.testing.assert_array_equal(records[k],archive[l])
        np.testing.assert_array_equal(valid&review, archive["valid"])
        np.testing.assert_array_equal(records["full"]<=METRIC,archive["image_ok"][legal]==1)
    variants = {}
    for name in ("direct","gdp0","gdp4","clean_code",*OPTIONS):
        mse = records[name]
        ok = mse<=METRIC
        variants[name] = dict(image=int(ok.sum()),joint=int((ok&hit).sum()),psnr=float((-10*np.log10(mse)).mean()))
    good = records["full"]<=METRIC
    failure = dict(image_only_fail=int((~good&hit).sum()),rf_only_fail=int((good&~hit).sum()),
                   both_fail=int((~good&~hit).sum()))
    rf = dict(wrong=int((~win&legal).sum()),invalid_winner=int((win&~valid&legal).sum()),
              correct_blocked_review=int((win&valid&~review&legal).sum()),
              correct_review_ok_below_score=int((win&valid&review&(score<=cutoff)&legal).sum()),
              correct_pass=int(hit.sum()),unknown_accept=int((passed&~legal).sum()))
    assert sum(list(rf.values())[:5])==int(legal.sum())
    return dict(legal=int(legal.sum()),unknown=int((~legal).sum()),threshold=cutoff,rf=rf,variants=variants,
                joint_failures=failure,noise_gate_count=int((records["est_snr"]<=GATE_DB).sum()),
                median_est_snr=float(np.median(records["est_snr"])),
                bypass_energy_fraction=float(records["err_bypass"].sum()/(records["err_bypass"].sum()+records["err_target"].sum())))


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    sweep.e.seed(41219)
    net = load_selected(1701, semantic_wiener=False)
    prior = covariance_prior(net.codec)
    test_link,test_groups,test_images = get_data("test",net)
    dev_link,dev_groups,dev_images = get_data("development",net)
    # Fresh panel with new transmitters, receivers, hardware seed and source images.
    pics,idx = _holdout.new_images(7759672)
    keep = ~np.isin(idx,np.r_[test_images,dev_images])
    fresh_images = torch.cat(pics)[torch.as_tensor(keep,device=DEV)][:296]
    fresh_ids = idx[keep][:296]
    assert len(fresh_ids)==296 and len(np.unique(fresh_ids))==296
    fresh_link,fresh_groups = gate.simulated_groups(net,range(44100,44108),480000,7759673,list(fresh_images.split(37)))
    tables = {}
    selected = None
    for phase,link,groups in (("development",dev_link,dev_groups[:4]),("original",test_link,test_groups),
                              ("fresh",fresh_link,fresh_groups)):
        tables[phase] = {}
        for snr in SNRS:
            chunks = [replay(net,link,*g,snr,prior) for g in groups]
            values = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
            archive = None
            if phase=="original" and snr in (0,2,8):
                with np.load(HERE/f"packets_{snr}.npz") as stored:
                    archive = stored["TrustSem"]
            summary = summarize(values,archive,snr,56*len(groups)//16)
            tables[phase][snr] = summary
            np.savez_compressed(OUT/f"{phase}_{snr}.npz",**values)
            print(phase,snr,{k:(v["image"],v["joint"]) for k,v in summary["variants"].items()},flush=True)
        if phase=="development":
            dev = tables[phase]
            # Choose once: preserve 8 dB image and joint counts; maximize 0/1/2 dB joint, then images.
            eligible = [n for n in OPTIONS if all(dev[8]["variants"][n][m]>=dev[8]["variants"]["full"][m]
                                                   for m in ("image","joint"))]
            selected = max(eligible,key=lambda n:tuple(sum(dev[s]["variants"][n][m] for s in (0,1,2))
                                                         for m in ("joint","image")))
            print("development selection",selected,flush=True)
            write("selection.json",dict(selected=selected,gate_db=GATE_DB,candidates=list(OPTIONS),
                  semantics="post-GDP image coefficients only; per-band prior fitted to first 4500 CIFAR-100 training images",
                  rx_development=[g[0] for g in groups]))
        write("results.json",dict(selected=selected,gate_db=GATE_DB,results=tables))
    write("fresh_panel.json",dict(image_ids=fresh_ids.tolist(),rx=[g[0] for g in fresh_groups],
          tx=[g[1].tolist() for g in fresh_groups],image_seed=7759672,hardware_seed=7759673))


if __name__=="__main__":
    main()
