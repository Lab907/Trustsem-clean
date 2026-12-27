"""Paired dual-task comparison on the original journal-baseline test events."""
import json

import numpy as np
import torch

from receivers import CSIPayload, DEV, NoisePredictor, OUT, rank_restored, restore_rf, sweep
from evaluate_paired import SNRS, gate, load_reviewed

BASE = OUT.parent
GRID = {"cddm": (.5, 1., 1.5), "hifi": (.25, 1., 2.)}
CSI_MIX = (.25, .5, 1.)


def rf_arm(method, strength, net, prior, scale, group, snr, observations):
    sup, sup_raw, obs, raw = observations
    seed = sweep.sampling_seed(group[0], snr, 1701)
    support = restore_rf(method, sup, sup_raw, net, prior, scale, strength, seed)
    query = restore_rf(method, obs, raw, net, prior, scale, strength, seed + 1)
    delta = (query - obs.bands[:, 1]).square().flatten(1).mean(1).sqrt()
    return rank_restored(net, support, query, obs), delta


def historical_settings(net, prior, scale):
    link, groups = sweep.encode_groups(sweep.fit_groups(), net)
    equalizer = CSIPayload(link)
    scores = {method: {x: [] for x in grid} for method, grid in GRID.items()}
    distortion = {mix: [] for mix in CSI_MIX}
    for group in groups:
        sup, sup_raw, obs, _, _ = sweep.observe(link, group, 7.9, net)
        inputs = (sup, sup_raw, obs, link.estimator.raw)
        for method, grid in scores.items():
            for strength, history in grid.items():
                rf, _ = rf_arm(method, strength, net, prior, scale, group, 7.9, inputs)
                valid_unknown = rf["score"][160:][rf["valid"][160:]]
                history.append((rf, valid_unknown.topk(6).values[-1].item()))
        for mix in CSI_MIX:
            codes = equalizer.recover(obs, inputs[-1], mix)
            distortion[mix].append((net.codec.decode(codes[:160]) - group[-1]).square().mean().item())
    settings = {}
    for method, grid in scores.items():
        records = {}
        for strength, history in grid.items():
            # Leave one calibration receiver out when choosing strength. The historic
            # threshold is then refit on all four, exactly as in the other arms.
            tar = far = 0
            for i, (rf, _) in enumerate(history):
                cut = max(x[1] for j, x in enumerate(history) if j != i)
                correct, unknown = sweep.flags(rf, cut)
                tar += int(correct.sum())
                far += unknown
            records[str(strength)] = dict(legal_correct=tar, false_accept=far,
                                          cuts=[v[1] for v in history])
        # Equal prior weighting of legitimate and unknown trials.
        best = max(grid, key=lambda x: records[str(x)]["legal_correct"] / 640 -
                                        records[str(x)]["false_accept"] / 1024)
        settings[method] = dict(strength=best, cut=max(records[str(best)]["cuts"]), validation=records)
    settings["csi"] = dict(mix=min(distortion, key=lambda x: np.mean(distortion[x])),
                           validation_mse={str(m):np.mean(v) for m, v in distortion.items()})
    return settings


def old_events():
    with np.load(BASE / "packets.npz", allow_pickle=False) as data:
        columns = {k: data[k] for k in data.files}
    return {m: {k: v[columns["method"] == m] for k, v in columns.items() if k != "method"}
            for m in ("direct", "cddm", "hifi", "csi", "full")}


@torch.no_grad()
def main():
    sweep.e.seed(72)
    net = load_reviewed(1701)
    prior = NoisePredictor(8).to(DEV).eval().requires_grad_(False)
    weights = torch.load(OUT / "rf_prior.pt", map_location=DEV, weights_only=True)
    prior.load_state_dict(weights["state"])
    scale = weights["scale"]
    settings = historical_settings(net, prior, scale)
    (OUT / "calibration.json").write_text(json.dumps(settings, indent=2))
    print("frozen", {m: {k:v for k,v in r.items() if not k.startswith("validation")}
                      for m,r in settings.items()}, flush=True)
    metric = sweep.e.lpips_model()
    pics, image_ids = gate.new_images()
    link, groups = gate.simulated_groups(net, range(33000,33016), 350000, 2026121503, pics)
    equalizer = CSIPayload(link)
    arms = old_events()
    direct = arms["direct"]
    for arm in arms.values():
        assert all(np.array_equal(arm[k],direct[k]) for k in ("snr","rx","tx","source","query_index"))
    multi = np.load(BASE / "multiple_csi_packets.npz")["records"]
    assert np.array_equal(multi[:, :3], np.column_stack((direct["snr"],direct["rx"],np.arange(len(multi)) % 416)))
    audit = []
    for snr in SNRS:
        for i, group in enumerate(groups):
            rx, ids, _, _, truth = group
            pick = np.flatnonzero((direct["rx"] == rx) & (direct["snr"] == snr))
            assert len(pick) == 416 and np.array_equal(direct["tx"][pick], ids.repeat_interleave(32).cpu())
            assert np.array_equal(direct["source"][pick], np.tile(image_ids[i*37+5:(i+1)*37],13))
            sup, sup_raw, obs, direct_rf, _ = sweep.observe(link, group, snr, net)
            raw = link.estimator.raw
            np.testing.assert_allclose(direct_rf["score"].cpu(), direct["score"][pick], atol=2e-6, rtol=0)
            np.testing.assert_array_equal(ids[direct_rf["winner"].long()].cpu(),direct["winner"][pick])
            decoded = net.codec.decode(sweep.e.inverse(obs.bands[:160,0]))
            original_mse = (decoded - truth).square().mean((1,2,3))
            np.testing.assert_allclose((-10*original_mse.log10()).cpu(), direct["psnr"][pick[:160]], atol=2e-5)
            for method in GRID:
                params = settings[method]
                rf, delta = rf_arm(method, params["strength"], net, prior, scale, group, snr, (sup,sup_raw,obs,raw))
                arm = arms[method]
                arm["winner"][pick] = ids[rf["winner"].long()].cpu()
                arm["score"][pick] = rf["score"].cpu()
                arm["pass_gate"][pick] = (rf["valid"] & (rf["score"] > params["cut"])).cpu()
                assert torch.isfinite(delta).all() and (delta > 1e-8).all()
                audit.append(dict(snr=snr, rx=rx, method=method, changed_rf_inputs=int((delta>1e-8).sum()),
                                  mean_rf_coefficient_change_rms=float(delta.mean())))
            codes = equalizer.recover(obs, raw, settings["csi"]["mix"])
            result = net.codec.decode(codes[:160])
            change = (result - decoded).square().mean((1,2,3)).sqrt()
            assert torch.isfinite(change).all() and (change > 1e-8).all()
            audit.append(dict(snr=snr,rx=rx,method="csi",changed_images=int((change>1e-8).sum()),
                              mean_image_change_rms=float(change.mean())))
            q = sweep.e.quality(metric,result,truth)
            for k in ("psnr","ssim","lpips"):
                arms["csi"][k][pick[:160]] = q[k].cpu()
            arms["csi"]["image_ok"][pick[:160]] = (q["mse"]<=sweep.original.CUT).int().cpu()
        print("paired",snr,flush=True)
    arms["csi20"] = dict(arms["csi"],winner=multi[:,3].astype(direct["winner"].dtype),
                         score=multi[:,4],pass_gate=multi[:,5].astype(bool))
    common = ("snr","rx","tx","source","query_index")
    output = {k:direct[k] for k in common}
    for m, arm in arms.items():
        output.update({m+"_"+k:v for k,v in arm.items() if k not in common})
    np.savez_compressed(OUT / "paired.npz", **output)
    (OUT / "branch_audit.json").write_text(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
