"""Load and replay the extended-weight 8 dB simulation with preamble distance review."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from compact_inputs.factory import verify
from loss_weights import release as weights
from . import pilot_review

HERE = Path(__file__).resolve().parent
LOCK = HERE / "selected_8db.lock.json"
HISTORICAL_LOCK = HERE / "historical_8db.lock.json"


def read_spec(*, historical_gate=False):
    spec = json.loads(LOCK.read_text(encoding="utf8"))
    if historical_gate:
        verify(HISTORICAL_LOCK, spec["historical_lock_sha256"])
        return json.loads(HISTORICAL_LOCK.read_text(encoding="utf8"))
    return spec


def load_selected(training_seed, *, historical_gate=False, semantic_wiener=True):
    verify(Path(__file__), read_spec()["loader_sha256"])
    spec = read_spec(historical_gate=historical_gate)
    verify(pilot_review.LOCK, spec["calibration_lock_sha256"])
    verify(weights.LOCK, spec["weight_lock_sha256"])
    score_file = HERE / spec["score_calibration_file"]
    verify(score_file, spec["score_calibration_sha256"])
    scores = json.loads(score_file.read_text(encoding="utf8"))
    calibration = json.loads(weights.LOCK.read_text(encoding="utf8"))
    receiver = pilot_review.load_reviewed(training_seed)
    review_snr = spec["calibration_snr_db"] if historical_gate else spec["review_calibration_snr_db"]
    if (receiver.snr_db != review_snr
            or receiver.review_limit != spec["distance_squared_max"]
            or calibration["steps"] != spec["steps"]):
        raise ValueError("Training steps or distance calibration differ from the 8 dB release")
    bands = copy.deepcopy(receiver.inference_bands)
    bands.pick = [spec["semantic_bands"], spec["rf_bands"]]
    receiver._inference_bands = bands
    weights.apply_selected(receiver, training_seed)
    cut = scores["thresholds" if historical_gate else "score_cuts"][str(training_seed)]["full"]
    if cut != spec["rf_score_threshold"] or scores["snr_db"] != spec["calibration_snr_db"]:
        raise ValueError("RF score calibration differs from the selected release")
    receiver.snr_db = spec["snr_db"]
    receiver.thresholds = {receiver.snr_db: cut}
    if semantic_wiener and not historical_gate:
        from .semantic_wiener import SemanticWiener
        from projected_rf_diffusion.receiver import f

        cfg = spec["semantic_wiener"]
        verify(HERE / "semantic_wiener.py", cfg["source_sha256"])
        verify(f.common.ROOT / "physical_route/receiver.py", spec["physical_source_transition"]["active"])
        prior = HERE / cfg["prior_file"]
        verify(prior, cfg["prior_sha256"])
        device = next(receiver.codec.parameters()).device
        receiver.semantic_wiener = SemanticWiener(torch.load(prior, map_location=device, weights_only=True),
                                                  cfg["estimated_snr_max_db"])
    return receiver


@torch.no_grad()
def check_selected(replay):
    from default_receiver import load_default

    spec = read_spec()
    results = HERE / spec["results_file"]
    packets = HERE / spec["packet_file"]
    verify(results, spec["results_sha256"])
    verify(packets, spec["packet_sha256"])
    report = json.loads(results.read_text(encoding="utf8"))
    snr = spec["snr_db"]
    models = {seed: load_default(seed) for seed in report["seeds"]}
    for seed, model in models.items():
        if (model.thresholds != {snr: report["calibration"]["score_cuts"][str(seed)]["full"]}
                or model.review_limit != report["calibration"]["trustsem_only_distance_squared_max"]):
            raise ValueError(f"8 dB RF thresholds differ for seed {seed}")
    if not replay:
        print(f"Verified the {snr} dB release, both seeds and frozen evaluation records.")
        return

    from loss_weights import replay_original_snr as simulation

    sweep = simulation.sweep
    simulation.e.seed(72)
    link, groups = sweep.cohort("original")
    reference = spec["paired_draw_reference_db"]
    first = next(iter(models.values()))
    if [group[0] for group in groups] != report["receivers"]:
        raise ValueError("Replay cohort differs from the frozen main table")
    counts = dict(image_ok=0, correct=0, unknown=0, joint=0)
    quality = {name: [] for name in ("psnr", "ssim", "lpips")}
    lp = simulation.e.lpips_model()
    with np.load(packets) as expected:
        for group in groups:
            rx, pictures, identities = group
            # Preserve the paired comparison's random draws while simulating the air link at 8 dB.
            nonce = 6000000 + 1000 * rx + round(10 * reference) // 5
            support, background, observed = simulation.signal_batch(link, first, group, snr, nonce)
            images = pictures[5:].repeat(5, 1, 1, 1)
            for seed, model in models.items():
                out = model.receive(observed, support.bands, identities[:5].tolist(), snr,
                                    sweep.sampling_seed(rx, reference, seed), background)
                accepted = out["accepted"]
                batch = simulation.e.quality(lp, out["image"][:len(images)], images)
                for name in quality:
                    quality[name].append(batch[name].cpu().numpy())
                image_ok = batch["mse"] <= report["quality_mse_max"]
                correct = accepted[:len(images)] & (out["winner_index"][:len(images)] == sweep.LABELS)
                flags = dict(image_ok=image_ok, correct=correct, unknown=accepted[len(images):], joint=image_ok & correct)
                for kind, value in flags.items():
                    key = f"{snr}_{rx}_{seed}_full_{kind}"
                    np.testing.assert_array_equal(value.cpu().numpy(), expected[key], err_msg=key)
                    counts[kind] += int(value.sum())
            print("Verified RX", rx, flush=True)
    published = report["methods"]["full"]
    if counts != dict(image_ok=published["images"], correct=published["hit"],
                      unknown=published["unknown"], joint=published["joint"]):
        raise ValueError("Replayed packet counts differ from the published totals")
    for name, batches in quality.items():
        np.testing.assert_allclose(np.concatenate(batches).mean(dtype=np.float64), published[name],
                                   atol=1e-6, rtol=0, err_msg=name)
    print(f"Verified {snr} dB packet decisions across {len(groups)} receivers and {len(models)} seeds. "
          f"Joint passes: {counts['joint']}/{report['legal_records']}, "
          f"unknown accepts: {counts['unknown']}/{report['unknown_records']}.", flush=True)
