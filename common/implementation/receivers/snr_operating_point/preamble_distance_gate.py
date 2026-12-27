"""Reject extreme pilot-template mismatches after the frozen RF decision."""
import os
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import search as sweep
else:
    import search as sweep
from snr_operating_point.pilot_review import fingerprint_waveform, template_distances

OUT = sweep.HERE / "preamble_distance"
SNRS = (6.7, 7.9)
STAGES = ("original", "confirmation", "second_confirmation", "fresh_hardware")
DIMENSIONS = 12
SAFETY_FACTOR = 1.15  # On squared distance. Fixed before evaluating any test packet.


def simulated_groups(net, receivers, first_tx, hardware_seed, images):
    link = sweep.f.common.get_link()
    sweep.original.ex.first.previous.base.d.last.prev.paired.extend_link(
        link, hardware_seed, first_tx + 16 * len(receivers), receivers[-1] + 1)
    groups = []
    for i, rx in enumerate(receivers):
        ids = torch.arange(13, device=sweep.e.DEV) + first_tx + 16 * i
        groups.append((rx, images[i % len(images)], ids))
    return sweep.encode_groups((link, groups), net)


def waveform(batch):
    return fingerprint_waveform(batch.bands)


def pilot_batches(link, group, snr):
    rx, ids, support, query, _ = group
    nonce = 6000000 + rx * 1000 + round(10 * snr) // 5
    sup = sweep.e.acquire(link, support, ids[:5].repeat_interleave(5), rx, snr, nonce)[0]
    obs = sweep.e.acquire(link, query, ids.repeat_interleave(32), rx, snr, nonce + 1)[0]
    return waveform(sup), waveform(obs)


def fit_projection(dev):
    link, groups = dev
    within = torch.zeros((512, 512), device=sweep.e.DEV, dtype=torch.float64)
    between = torch.zeros_like(within)
    for snr in SNRS:
        for group in groups:
            _, queries = pilot_batches(link, group, snr)
            q = queries.double().reshape(13, 32, 512)
            prototypes = q.mean(1)
            deviations = (q - prototypes[:, None]).flatten(0, 1)
            centers = prototypes - prototypes.mean(0)
            within += deviations.T @ deviations / (13 * 31)
            between += centers.T @ centers / 12
    within /= len(groups) * len(SNRS)
    # Shrink the within-device covariance before solving the Fisher eigenproblem.
    eye = torch.eye(512, device=within.device, dtype=within.dtype)
    within = 0.9 * within + 0.1 * within.diag().mean() * eye
    inv = torch.linalg.solve_triangular(torch.linalg.cholesky(within), eye, upper=False)
    white_between = inv @ between @ inv.T
    _, vectors = torch.linalg.eigh((white_between + white_between.T) / 2)
    return (inv.T @ vectors[:, -DIMENSIONS:]).float()


def calibrate(dev, matrix):
    link, groups = dev
    cuts = {}
    for snr in SNRS:
        maxima = []
        for group in groups:
            support, query = pilot_batches(link, group, snr)
            d = template_distances(support, query[:160], matrix)
            maxima.append(d.gather(1, sweep.LABELS[:, None]).max().item())
        cuts[str(snr)] = max(maxima) * SAFETY_FACTOR
    return cuts


def new_images():
    path = Path(os.environ.get("CIFAR100_TAR", Path.home() / "Downloads/cifar-100-python.tar.gz"))
    with tarfile.open(path) as archive:
        pool = pickle.load(archive.extractfile("cifar-100-python/test"), encoding="bytes")[b"data"]
    indexes = np.random.default_rng(2026121504).choice(len(pool), 16 * 37, replace=False)
    images = torch.as_tensor(pool[indexes].reshape(-1, 3, 32, 32), device=sweep.e.DEV).float() / 255
    return list(images.split(37)), indexes.tolist()


def evaluate(data, nets, snr, matrix, limit, base_cut):
    link, groups = data
    net = next(iter(nets.values()))
    cells = []
    for group in groups:
        rx, ids, _, _, images = group
        sup, raw, obs, _, rf = sweep.observe(link, group, snr, net)
        discrepancy = template_distances(waveform(sup), waveform(obs), matrix)
        passed = discrepancy.gather(1, rf["winner"].long()[:, None]).squeeze(1) <= limit
        bg = net.enrollment_background(sup, raw)
        for seed, model in nets.items():
            model.thresholds[snr] = base_cut
            out = model.receive(obs, sup.bands, ids[:5].tolist(), snr, sweep.sampling_seed(rx, snr, seed), bg)
            assert torch.equal(out["winner_index"], rf["winner"])
            assert torch.equal(out["score"], rf["score"])
            ok = out["accepted"]
            right = ok[:160] & (out["winner_index"][:160] == sweep.LABELS)
            image_ok = (out["image"][:160] - images).square().mean((1, 2, 3)) <= sweep.original.CUT
            joint = right & image_ok
            cells.append(dict(rx=rx, seed=seed, full=int(joint.sum()),
                              protected=int((joint & passed[:160]).sum()),
                              lost=int((joint & ~passed[:160]).sum()), tar=int(right.sum()),
                              tar_lost=int((right & ~passed[:160]).sum()), unknown=int(ok[160:].sum()),
                              rejected_unknown=int((ok[160:] & ~passed[160:]).sum())))
    sums = {k: sum(row[k] for row in cells) for k in cells[0] if k not in ("rx", "seed")}
    assert sums["protected"] + sums["lost"] == sums["full"]
    return dict(totals=sums, cells=cells)


@torch.no_grad()
def main():
    sweep.e.seed(72)
    OUT.mkdir(parents=True, exist_ok=True)
    nets = {s: sweep.original.load_compact(s) for s in sweep.original.SEEDS}
    first = next(iter(nets.values()))
    pictures = [sweep.fit_groups()[1][0][1]]
    train = simulated_groups(first, range(32000, 32048), 340000, 2026121501, pictures)
    calibration = simulated_groups(first, range(32500, 32596), 345000, 2026121502, pictures)
    matrix = fit_projection(train)
    limits = calibrate(calibration, matrix)
    report = dict(dimensions=DIMENSIONS, distance_squared_safety_factor=SAFETY_FACTOR,
                  fit_rx=[32000, 32047], calibration_rx=[32500, 32595],
                  calibration_known_per_snr=96 * 160, limits=limits, legal_per_stage=5120,
                  unknown_per_stage=8192, seeds=list(nets), fresh_rx=[33000, 33015], stages={})
    torch.save(dict(projection=matrix.cpu(), limits=limits), OUT / "gate.pt")
    print("locked", limits, flush=True)
    baseline = sweep.f.read(sweep.HERE / "open_set_gates.json")
    for stage in STAGES:
        if stage == "fresh_hardware":
            pictures, indexes = new_images()
            data = simulated_groups(first, range(33000, 33016), 350000, 2026121503, pictures)
            report["fresh_cifar100_test_indices"] = indexes
        else:
            data = sweep.encode_groups(sweep.cohort(stage), first)
        report["stages"][stage] = {}
        for snr in SNRS:
            key = str(snr)
            res = evaluate(data, nets, snr, matrix, limits[key], baseline["cuts"][key]["full"])
            if stage != "fresh_hardware":
                prior = baseline["stages"][stage][key]["totals"]["full"]
                assert (res["totals"]["full"], res["totals"]["unknown"]) == (prior["joint"], prior["unknown"])
            report["stages"][stage][key] = res
            sweep.original.save(OUT / "results.json", report)
            print(stage, snr, res["totals"], flush=True)


if __name__ == "__main__":
    main()
