"""Rebuild receiver scores from frozen weights on the original packet and enrollment schedule."""
import json
import numpy as np
import torch
from common import config as c
from _lib.receiver import Experiment, baseline_rank, e, fit, gate, pack, SPEC, _holdout


@torch.no_grad()
def replay(out, snrs, retest=False, receiver_limit=None):
    ex = Experiment()
    arms = e.Readouts(ex.link.pilot)
    baseline_sender = e.paper.load_selected(c.TRAIN_SEED)
    first_link, first_groups, first_sources = fit.get_data("test", baseline_sender)
    np.testing.assert_array_equal(first_sources, ex.sources)
    opts = json.loads(
        (e.paper.DEST.parent / "direct_preamble_matching/selection.json").read_text()
    )["chosen"]
    rules = {m: opts[m][1] for m in c.MODELS[:2]}
    rules[c.MODELS[2]] = json.loads((e.paper.J / "iq_choice.json").read_text())["selected"]
    seeds = c.DATA_SEEDS if retest else c.DATA_SEEDS[:1]
    if retest:
        lp = fit.t.st.e.lpips_model()
    dest = out / ("retest" if retest else "simulation")
    dest.mkdir(parents=True, exist_ok=True)
    for index, seed in enumerate(seeds):
        link, groups, sources = ex.link, ex.groups, ex.sources
        image_link, image_groups = first_link, first_groups
        if index:
            pics, sources = _holdout.new_images(seed)
            link, groups = gate.simulated_groups(
                ex.net, c.RECEIVERS, SPEC["future_tx_start"], c.HARDWARE_SEED, pics
            )
            image_link, image_groups = gate.simulated_groups(
                baseline_sender, c.RECEIVERS, SPEC["future_tx_start"], c.HARDWARE_SEED, pics
            )
        for snr in snrs:
            file = f"seed_{seed}_snr{snr}.npz" if retest else f"packets_snr{snr}.npz"
            blocks = {m: [] for m in c.MODELS}
            errors = []
            for i, (rx, ids, enroll, query, truth) in enumerate(groups[:receiver_limit]):
                tx = ids.repeat_interleave(c.QUERIES_PER_ID)
                roster = ids[: c.REGISTERED_IDS].cpu().numpy()
                nonce = 6000000 + index * 1000000 + rx * 1000 + round(10 * snr) // 5
                sample = fit.sweep.sampling_seed(rx, snr, c.TRAIN_SEED)
                obs, raw = e.acquire(link, query, tx, rx, snr, nonce + 1)
                ranks = baseline_rank(arms.radio(raw, sample + 1), rx, ids, ex.reg, rules)
                source = sources[i * 37 + 5 : (i + 1) * 37]
                image_rx, image_ids, _, image_query, reference = image_groups[i]
                assert (
                    image_rx == rx and torch.equal(image_ids, ids) and torch.equal(reference, truth)
                )
                _, image_raw = e.acquire(image_link, image_query, tx, rx, snr, nonce + 1)
                reconstructions = arms.images(image_raw, sample, len(reference))
                for method, reconstruction in reconstructions.items():
                    mse = (reconstruction - reference).square().mean((1, 2, 3)).cpu().numpy()
                    quality = (
                        {
                            k: v.cpu().numpy()
                            for k, v in fit.t.st.e.quality(lp, reconstruction, reference).items()
                        }
                        if retest
                        else None
                    )
                    blocks[method].append(
                        pack(
                            rx,
                            tx.cpu().numpy(),
                            source,
                            ranks[method],
                            mse <= 10 ** (-c.SIM_PSNR / 10),
                            quality,
                        )
                    )
                full = ex.receive(obs, ex.support[rx], roster, sample)
                image = full["image"]
                if snr != c.REFERENCE_DB:
                    ref, raw_ref = e.acquire(
                        ex.link,
                        ex.groups[i][2],
                        ids[: c.REGISTERED_IDS].repeat_interleave(c.ENROLLMENT),
                        rx,
                        snr,
                        nonce,
                    )
                    image = ex.receive(
                        obs, (ref, ex.net.enrollment_background(ref, raw_ref)), roster, sample
                    )["image"]
                mse = (
                    (image[: len(truth)] - truth)
                    .square()
                    .mean((1, 2, 3))
                    .cpu()
                    .numpy()
                    .astype(float)
                )
                metric = (
                    {
                        k: v.cpu().numpy()
                        for k, v in fit.t.st.e.quality(lp, image[: len(truth)], truth).items()
                    }
                    if retest
                    else None
                )
                scores = ex.trust_rank(rx, roster, full["rf_bands"], obs)
                blocks[c.MODELS[-1]].append(
                    pack(
                        rx,
                        tx.cpu().numpy(),
                        source,
                        scores,
                        mse <= 10 ** (-c.SIM_PSNR / 10),
                        metric,
                    )
                )
                errors.append(np.pad(mse, (0, len(tx) - len(mse)), constant_values=np.nan))
            arrays = {m: np.concatenate(v) for m, v in blocks.items()}
            if not retest:
                arrays["trust_mse"] = np.concatenate(errors)
            np.savez_compressed(dest / file, **arrays)
            print(seed, snr, "dB,", len(arrays[c.MODELS[-1]]), "records", flush=True)
