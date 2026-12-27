"""The two backbone controls and paired subband/module interventions."""
import json
from time import perf_counter
from unittest.mock import patch
import torch
from common import config as c
from _lib.receiver import Experiment, e, fit, f, image_flags, pack, write_packets


@torch.no_grad()
def ablation(out):
    """Replay the six cumulative 8 dB states, pairing the projection and RF correction."""
    from contextlib import nullcontext
    from common.backbones import chain_controls, design_models, design_bands

    ex = Experiment()
    base = ex.net
    assert base.corrections == c.GDP_STEPS and base.candidates == c.CANDIDATES
    models = design_models(base, c.TRAIN_SEED)
    models.update(chain_controls(base, c.TRAIN_SEED))
    for group in ("backbones", "design-controls", "grouped-controls"):
        weights = torch.load(c.CHECKPOINTS / f"{group}-{c.ARCH_STEPS}.pt",
                             map_location=fit.t.DEV, weights_only=True)
        for arm, state in weights.items():
            models[arm].load_state_dict(state)
            models[arm].eval().requires_grad_(False)
    stages = (
        ("semantic_gdp", c.CHAIN_CONTROLS[0], False),
        ("task_bands", c.CHAIN_CONTROLS[1], False),
        ("shared_backbone", "tied_readout", False),
        ("rf_projection_diffusion", "tied_readout", True),
        ("task_heads", "shared", True),
    )
    assert c.CHAIN_STAGES == ("direct", *(stage for stage, _, _ in stages))
    blocks = {key: [] for key in c.CHAIN_STAGES}

    def disable_projection(extra, observed, link, *, bands):
        extra["projection"] = observed.new_zeros(len(observed), 6, c.BAND_SIZE)

    for i, (rx, ids, _, query, truth) in enumerate(ex.groups):
        tx = ids.repeat_interleave(c.QUERIES_PER_ID)
        roster = ids[:c.REGISTERED_IDS].cpu().numpy()
        sample = fit.sweep.sampling_seed(rx, c.REFERENCE_DB, fit.SEED)
        obs, _ = e.acquire(ex.link, query, tx, rx, c.REFERENCE_DB, 6000000 + rx * 1000 + 17)
        def record(stage, coeffs, image):
            rank = ex.trust_rank(rx, roster, coeffs, obs)
            sources = ex.sources[i*37+5:(i+1)*37]
            blocks[stage].append(pack(rx, tx.cpu().numpy(), sources, rank, image_flags(image, truth)))
        record("direct", obs.bands[:, 1], base.codec.decode(f.e.inverse(obs.bands[:, 0])))
        for stage, arm, rf_enabled in stages:
            base.inference_bands.pick = design_bands(arm)
            projection = nullcontext() if rf_enabled else patch.object(f.common, "add_projection", disable_projection)
            with patch.object(base, "model", models[arm]), projection:
                full = ex.receive(obs, ex.support[rx], roster, sample)
            if not rf_enabled:
                assert torch.equal(full["projected_rf"], obs.bands[:, 1])
            record(stage, full["rf_bands"] if rf_enabled else obs.bands[:, 1], full["image"])
        print("Grouped RF ablation, receiver", rx, flush=True)
    write_packets(out / "ablation-grouped.npz", blocks)


@torch.no_grad()
def architecture(out, design=False):
    from common.backbones import make_models, design_models, design_bands

    ex = Experiment()
    net = ex.net
    selected = c.ARCH_STEPS
    states = torch.load(
        c.CHECKPOINTS / f"backbones-{selected}.pt", map_location=fit.t.DEV, weights_only=True
    )
    nets = design_models(net, c.TRAIN_SEED) if design else make_models(net, c.TRAIN_SEED)
    if design:
        extra = torch.load(c.CHECKPOINTS / f"design-controls-{selected}.pt", map_location=fit.t.DEV, weights_only=True)
        states.update(extra)
    for k, v in nets.items():
        v.load_state_dict(states[k])
        v.eval().requires_grad_(False)
    blocks = {k: [] for k in nets}
    timing = {k: [] for k in c.ARCH}
    for i, (rx, ids, enroll, query, truth) in enumerate(ex.groups):
        tx = ids.repeat_interleave(c.QUERIES_PER_ID)
        roster = ids[: c.REGISTERED_IDS].cpu().numpy()
        obs, _ = e.acquire(ex.link, query, tx, rx, c.REFERENCE_DB, 6000000 + rx * 1000 + 17)
        sup = ex.support[rx]
        sample = fit.sweep.sampling_seed(rx, c.REFERENCE_DB, fit.SEED)
        for k in nets:
            if design:
                net.inference_bands.pick = design_bands(k)
            with patch.object(net, "model", nets[k]):
                full = ex.receive(obs, sup, roster, sample)
                rank = ex.trust_rank(rx, roster, full["rf_bands"], obs)
                blocks[k].append(
                    pack(
                        rx,
                        tx.cpu().numpy(),
                        ex.sources[i * 37 + 5 : (i + 1) * 37],
                        rank,
                        image_flags(full["image"], truth),
                    )
                )
        if not design and i in (0, 5, 10, 15):
            for trial in range(-2, 8):
                pos = (trial * 31 + i) % 416
                one = obs.batch(pos, pos + 1)
                for j in range(len(c.ARCH)):
                    k = c.ARCH[(j + trial + i) % len(c.ARCH)]
                    with patch.object(net, "model", nets[k]):
                        torch.cuda.synchronize()
                        start = perf_counter()
                        ans = ex.receive(one, sup, roster, sample + pos)
                        ex.trust_rank(rx, roster, ans["rf_bands"], one)
                        torch.cuda.synchronize()
                        ms = 1000 * (perf_counter() - start)
                    if trial >= 0:
                        timing[k].append(ms)
        print("backbone evaluation", rx, flush=True)
    if design:
        write_packets(out / "design.npz", blocks)
        (out / "design_sizes.json").write_text(json.dumps({k: sum(p.numel() for p in v.parameters()) for k,v in nets.items()}), encoding="utf8")
        return
    write_packets(out / "architecture.npz", blocks)
    (out / "timing.json").write_text(
        json.dumps(
            dict(
                step=selected,
                device=torch.cuda.get_device_name(),
                dtype="float32",
                batch=1,
                timed_per_arm=32,
                warmup_per_receiver=2,
                receivers=[33700, 33705, 33710, 33715],
                parameters={k: sum(p.numel() for p in v.parameters()) for k, v in nets.items()},
                ms=timing,
            ),
            indent=2,
        )
    )


@torch.no_grad()
def bands(out):
    ex = Experiment()
    center = [list(c.SEMANTIC_BANDS), list(c.RF_BANDS)]
    variants = [center]
    for side, group in enumerate(center):
        for slot in range(len(group)):
            for added in sorted(set(range(2**c.LEVELS)) - set(group)):
                pair = [x.copy() for x in center]
                pair[side][slot] = added
                variants.append(pair)
    blocks = {}
    for i, (rx, ids, enroll, query, truth) in enumerate(ex.groups):
        tx = ids.repeat_interleave(c.QUERIES_PER_ID)
        roster = ids[: c.REGISTERED_IDS].cpu().numpy()
        snr = c.REFERENCE_DB
        obs, _ = e.acquire(
            ex.link, query, tx, rx, snr, 6000000 + rx * 1000 + round(10 * snr) // 5 + 1
        )
        sample = fit.sweep.sampling_seed(rx, snr, c.TRAIN_SEED)
        for pair in variants:
            key = "/".join("".join(map(str, g)) for g in pair)
            ex.net.inference_bands.pick = pair
            full = ex.receive(obs, ex.support[rx], roster, sample)
            rank = ex.trust_rank(rx, roster, full["rf_bands"], obs)
            blocks.setdefault(key, []).append(
                pack(
                    rx,
                    tx.cpu().numpy(),
                    ex.sources[i * 37 + 5 : (i + 1) * 37],
                    rank,
                    image_flags(full["image"], truth),
                )
            )
    write_packets(out / "bands.npz", blocks)


def replay(stem, out):
    if stem.startswith("table3b"):
        architecture(out, design=True)
    elif stem.startswith("table3"):
        ablation(out)
    elif stem.startswith("table4"):
        architecture(out)
    else:
        bands(out)
