"""Transfer the measured receiver's local RF distance to the frozen simulated receiver."""
import hashlib
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import joint_fit as fit
from common_thresholds import decisions, site_lock
from real_capture_compatibility.site_metric import template_distances, whiteners


def views(net, bands, projection):
    return {"identity": net.rf(bands).cpu().double().numpy(),
            "subband": (bands.flatten(1) @ projection).cpu().double().numpy()}


def observe(link, codes, senders, rx, snr, nonce):
    return fit.t.st.e.acquire(link, codes, senders, rx, snr, nonce)[0]


def development_whitening(net, projection):
    link, groups, _ = fit.get_data("development", net)
    by_link = []
    for rx, ids, _, query, _ in groups:
        if rx not in range(33000, 33004):
            continue
        obs = observe(link, query, ids.repeat_interleave(32), rx, 8, 6000000 + rx*1000 + 17)
        data = views(net, obs.bands[:, 1], projection)
        for idx in range(len(ids)):
            by_link.append({name: x[32*idx:32*(idx+1)] for name, x in data.items()})
    assert len(by_link) == 4*13
    return whiteners(by_link)


def split_gallery(features):
    return [{k: v[i*5:(i+1)*5] for k, v in features.items()} for i in range(5)]


def enroll_site(net, projection, white, link, group):
    rx, ids, registered, _, _ = group
    sup = observe(link, registered, ids[:5].repeat_interleave(5), rx, 8, 6000000 + rx*1000 + 16)
    refs = split_gallery(views(net, sup.bands[:, 1], projection))
    # The simulator reserves 16 IDs per receiver; the test roster uses only the first 13.
    background_id = int(ids[-1]) + 1
    assert background_id not in ids.tolist()
    def background(n, nonce):
        senders = torch.full((n,), background_id, device=ids.device, dtype=ids.dtype)
        codes = registered[torch.arange(n, device=ids.device) % 5]
        obs = observe(link, codes, senders, rx, 8, nonce)
        return views(net, obs.bands[:, 1], projection)
    bg = background(28, 80000000 + rx*100)
    cal = background(32, 80000001 + rx*100)
    # Use the normal operating-point feature for the 8 dB threshold. Keep one cutoff per site.
    field = ("identity",)
    own_distances = []
    for i in range(5):
        keep = np.arange(5) != i
        reference = [{k: v[keep] for k,v in r.items()} for r in refs]
        background_fold = {k: v[np.arange(len(v)) % 5 != i] for k,v in bg.items()}
        held = {k: np.stack([r[k][i] for r in refs]) for k in bg}
        own_distances.extend(template_distances(reference, background_fold, held, field, white).diagonal())
    cal_scores = -template_distances(refs, bg, cal, field, white).min(axis=1)
    # With 32 calibration packets the original capture rank rule picks the largest score.
    cutoff = max(-float(np.quantile(own_distances, .9)), float(cal_scores.max()))
    return bg, cutoff, background_id


def totals(image, correct_winner, correct_accept, legal):
    rf = legal & correct_accept
    joint = image & rf
    return dict(image=int(image.sum()), rank_correct=int((legal & correct_winner).sum()),
                rf=int(rf.sum()), joint=int(joint.sum()),
                joint_bits=np.packbits(joint[legal]).tobytes().hex())


def evaluate_site(net, projection, link, group, snr, perceptual):
    rx, ids, registered, query, originals = group
    nonce = 6000000 + rx*1000 + round(10*snr)//5
    sup = observe(link, registered, ids[:5].repeat_interleave(5), rx, snr, nonce)
    bg = net.enrollment_background(sup, link.estimator.raw)
    senders = ids.repeat_interleave(32)
    obs = observe(link, query, senders, rx, snr, nonce+1)
    result = fit.CalibratedProjectedReceiver.receive(net, obs, sup.bands, ids[:5].tolist(), 8,
        fit.sweep.sampling_seed(rx, snr, fit.SEED), bg, diagnostics=True)
    bank = views(net, sup.bands[:,1], projection)
    queries = views(net, result["rf_bands"], projection)
    gallery = {k: a.reshape(len(ids[:5]), 5, -1) for k, a in bank.items()}
    roster, truth = ids[:5].cpu().numpy(), senders.cpu().numpy()
    mse = np.full(len(truth), np.nan)
    quality = fit.t.st.e.quality(perceptual, result["image"][:len(originals)], originals)
    mse[:len(originals)] = quality["mse"].cpu().numpy()
    image = mse <= 10**(-fit.CONFIG["image_psnr_min_db"]/10)
    legal = np.isin(truth, roster)
    route_db = site_lock()["simulation"]["route_max_snr_db"]
    low = (obs.normalized_noise >= 10**(-route_db/10)).cpu().numpy()
    correct_winner = np.zeros(len(truth), dtype=bool)
    correct_accept = np.zeros(len(truth), dtype=bool)
    for field, use in (("identity", ~low),("subband", low)):
        if not np.any(use):
            continue
        flags = decisions(gallery, {field:queries[field][use]}, roster, mse[use], truth[use],
                          receiver_id=rx, field=field)
        correct_winner[use] = flags["valid"] & (flags["winner"] == truth[use])
        correct_accept[use] = flags["rf_correct"]
    means = {k: float(quality[k].double().mean()) for k in ("psnr","ssim","lpips")}
    counts = totals(image, correct_winner, correct_accept, legal)
    return dict(rx=rx, legal=int(legal.sum()), means=means, **counts)


@torch.no_grad()
def main():
    cfg = fit.CONFIG["simulation_joint_training"]
    spec = site_lock()["simulation"]
    path = fit.t.ROOT / cfg["checkpoint"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["checkpoint_sha256"] or cfg["checkpoint_sha256"] != spec["training_checkpoint_sha256"]:
        raise ValueError("Joint checkpoint differs from the local-distance release")
    fit.t.seed(fit.SEED)
    net = fit.load_arm(path.stem)
    projection_path = fit.t.ROOT / spec["subband_projection"]
    if hashlib.sha256(projection_path.read_bytes()).hexdigest() != spec["subband_projection_sha256"]:
        raise ValueError("Subband projection differs from the local-distance release")
    projection = torch.load(projection_path, map_location=fit.t.DEV, weights_only=True)
    perceptual = fit.t.st.e.lpips_model()
    link, groups, _ = fit.get_data("test", net)
    assert {str(g[0]) for g in groups} == set(spec["score_min_exclusive"])
    results = dict(protocol=fit.CONFIG["protocol"], rule=site_lock()["algorithm"],
                   thresholds=spec["score_min_exclusive"], psnr_min=fit.CONFIG["image_psnr_min_db"],
                   checkpoint=cfg["checkpoint_sha256"], simulation={})
    for snr in fit.CONFIG["snr_grid_db"]:
        rows = [evaluate_site(net, projection, link, group, snr, perceptual) for group in groups]
        totals_by_snr = {k: sum(r[k] for r in rows) for k in ("legal","image","rank_correct","rf","joint")}
        assert totals_by_snr["legal"] == 2560
        means = {k: float(np.mean([r["means"][k] for r in rows])) for k in ("psnr","ssim","lpips")}
        results["simulation"][snr] = dict(rows=rows, means=means, **totals_by_snr)
        print(snr, totals_by_snr, flush=True)
    fit.write("site_distance_simulation.json", results)



if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
