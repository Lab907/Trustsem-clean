"""Screen frozen semantic generators with equal GDP budgets, then test a locked variant."""
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from cost_selection import select_method as prev

f, e, B = prev.f, prev.e, prev.B
OUT = HERE / "results"
SCREEN = prev.NEW[:8]
FRESH = list(range(1180, 1196))
TX, HARDWARE, CONTENT = 19600, 91291180, 91291181
CUT = f.read(f.OUT / "plan.json")["quality_mse"]
MENU = list(f.VARIANTS)


def lock_plan():
    old = f.read(f.OUT / "lock.json")
    assert e.sha(f.OUT / "thresholds.json") == old["cuts"]
    assert all(e.sha(f.OUT / f"weights_{s}.pt") == old["weights"][str(s)] for s in f.SEEDS)
    f.common.freeze(OUT / "plan.json", dict(
        screen_rx=SCREEN, test_rx=FRESH, new_tx=TX, hw_seed=HARDWARE, image_seed=CONTENT,
        primary_snr=5, secondary_snr=[15, 25], variants=MENU, seeds=list(f.SEEDS),
        conditions="All read local I/Q, coarse RGB, channel, fixed RF projection and use their trained context. "
                   "channel_noise adds noise, channel_reference observed reference, channel_support registration background, full adds all three.",
        primary_readout="Average two corrected residuals; fixed RF; image MSE at or below frozen quality limit.",
        candidates="Two matched latent draws for Gaussian and diffusion; 16 terminal corrections each; deterministic 32. "
                   "Secondary: select lower re-encoding error per packet; best true image per packet is diagnostic only. "
                   "Zero latent diffusion with 32 corrections checks incremental value of stochastic path.",
        select="Maximize smaller of pooled paired joint gains over fixed32 and matched Gaussian mean at 5 dB. "
               "Break ties by fewer optional inputs, then menu order.",
        confirmation="5 dB primary: both contrasts positive for each seed and each eight-RX half, "
                     "and both lower endpoints of paired 95% receiver bootstrap above zero. 15/25 dB descriptive.",
        bootstrap="20000 whole-receiver resamples preserving both seeds, conditional on fitted weights, random seed 8124",
        quality_mse=CUT, model_hash=old["weights"], cuts_hash=old["cuts"],
        backbone=e.sha(f.common.ROOT / "results/receivers.pt"), archive_screen=e.sha(prev.OUT / "images.json"),
        inputs_code=e.sha(Path(f.__file__)), simulator=e.sha(f.common.ROOT / "physical_route/receiver.py"),
        guidance=e.sha(f.common.ROOT / "physical_route/model.py"), script=e.sha(Path(__file__))))


def fresh_images(raw):
    path = OUT / "images.json"
    used = set()
    bank, _ = e.images()
    for im in (bank.cpu().numpy()*255).round().astype(np.uint8):
        used.add(hashlib.sha256(im.tobytes()).hexdigest())
    for root in (ROOT, f.common.ROOT):
        for p in root.rglob("*.json"):
            if HERE in p.parents or p.stat().st_size > 8_000_000:
                continue
            if any(s in p.stem.lower() for s in ("image", "content", "cohort", "manifest")):
                used.update(re.findall(r'"([a-f0-9]{64})"', p.read_text(encoding="utf8", errors="ignore")))
    rows = []
    for i in np.random.default_rng(CONTENT).permutation(len(raw)):
        key = hashlib.sha256(raw[i].tobytes()).hexdigest()
        if i >= 256 and key not in used:
            rows.append(dict(id=int(i), sha256=key))
            used.add(key)
        if len(rows) == 37 * len(FRESH):
            break
    assert len(rows) == 37 * len(FRESH)
    f.common.freeze(path, rows)
    return prev.extract(raw, rows)


def networks():
    f.common.ARMS = {v: dict(start="full", factors=["channel", "projection", "t"]) for v in MENU}
    result = {}
    for sd in f.SEEDS:
        nets = f.common.new_models(sd)
        states = torch.load(f.OUT / f"weights_{sd}.pt", map_location=e.DEV, weights_only=True)
        for key, net in nets.items():
            net.load_state_dict(states[key])
            net.eval().requires_grad_(False)
        result[sd] = nets
    return result


def source_link():
    link = prev.link_for_screen()
    for study, start in ((prev.paired, prev.paired.FIRST_TX), (prev, prev.TX)):
        prev.paired.extend_link(link, study.HW_SEED, start + 16*len(study.NEW), max(study.NEW)+1)
    prev.paired.extend_link(link, HARDWARE, TX + 16*len(FRESH), FRESH[-1]+1)
    return link


def to_np(tensor):
    return tensor.detach().cpu().numpy()


@torch.no_grad()
def evaluate(rx, snr, tx, pics, nets, variants, link, codec, rf, cuts, stage):
    paths = {sd: OUT / stage / f"{rx}_{snr}_{sd}.npz" for sd in f.SEEDS}
    if all(p.exists() for p in paths.values()):
        return
    obs, sup, _ = prev.items((link, codec), rx, snr, pics, tx)
    raw = obs.bands
    anchors = rf(sup[:, 1]).reshape(5, 5, -1)
    extras = {}
    f.common.add_projection(extras, raw, link)
    direction = extras["projection"].reshape(len(raw), 6, 32)
    fixed = B.cap(raw, torch.cat((torch.zeros_like(direction), direction), 1))
    projected = B.put(raw, fixed)
    local, *background = e.features(obs, sup, B, codec)
    inputs = (local + fixed, *background)
    scores = f.common.scores(rf, projected, anchors)
    # Replay the deployed batch size even when image quality is reported only on legal records.
    orig = obs.bands
    ref = pics[5:].repeat(5, 1, 1, 1)
    frozen_rf = projected[:, 1]
    protected = sorted(set(range(8)) - set(B.pick[0]))

    def put(semantic):
        out = B.put(orig, B.cap(orig, torch.cat((semantic, fixed[:, 6:]), 1)))
        out[:, 1] = frozen_rf
        return out

    def delta(coeff):
        return B.gather(coeff-orig, B.pick)[:, :6]

    def correct(coeff, count):
        for _ in range(count):
            coeff, _ = e.observation_guide(coeff, obs, link.estimator, B, codec)
        return coeff

    def mse(coeff):
        assert torch.equal(coeff[:, 1], frozen_rf)
        assert torch.equal(coeff[:, 0, protected], orig[:, 0, protected])
        image = codec.decode(e.inverse(coeff[:, 0]))
        return to_np((image[:160]-ref).square().mean((1, 2, 3)))

    def measured_error(coeff):
        encoded = codec.encode(codec.decode(e.inverse(coeff[:, 0])))
        yhat = link.estimator.forward_channel(encoded, obs.taps)
        return to_np((yhat-obs.payload).abs().square().mean(1)[:160])

    fixed_mse = mse(correct(projected, 32))
    for sd, path in paths.items():
        if path.exists():
            continue
        threshold = cuts[f"{sd}/{snr}/fixed"]
        accepted = scores["valid"] & (scores["score"] > threshold)
        legal = accepted[:160] & (scores["winner"][:160] == torch.arange(5, device=e.DEV).repeat_interleave(32))
        out = dict(legal=to_np(legal), unknown=to_np(accepted[160:]), fixed32=fixed_mse)
        rng = torch.Generator(device=e.DEV).manual_seed(sd*10000+rx*100+snr)
        draws = torch.cat([torch.randn(2,min(64,len(raw)-i),12,32,device=e.DEV,generator=rng)
                           for i in range(0,len(raw),64)],1)
        for v in variants:
            for family in f.FAMILIES:
                name = v + "_" + family
                net = nets[sd][family, v]
                ctx = f.get_context(net, inputs, fixed, v)
                candidates = []
                for z in draws:
                    residual = net.read(ctx, z)[:, :6]
                    candidates.append(correct(put(residual), 16))
                errors = np.stack([mse(c) for c in candidates])
                observed = np.stack([measured_error(c) for c in candidates])
                out[name] = mse(put(torch.stack([delta(c) for c in candidates]).mean(0)))
                out[name+"_draws"] = errors
                out[name+"_obs"] = observed
                if stage == "confirmation" and family == "diffusion":
                    start = put(net.read(ctx, torch.zeros_like(draws[0]))[:, :6])
                    mid = correct(start, 16)
                    out["zero16"] = mse(mid)
                    out["zero32"] = mse(correct(mid, 16))
        if stage == "screen":
            with np.load(prev.OUT / "packets" / f"{sd}_{rx}_{snr}.npz") as prior:
                for arm, key in (("fixed32", "fixed32"), ("full_diffusion", "diff16")):
                    mask = (out[arm] <= CUT)
                    assert np.array_equal(mask, prior[key+"__mse"] <= CUT)
                    assert np.array_equal(out[arm], prior[key+"__mse"]), (arm, float(np.abs(out[arm]-prior[key+"__mse"]).max()))
                assert np.array_equal(out["unknown"], prior["fixed32__accepted"][160:])
                expected = prior["fixed32__accepted"][:160] & (prior["fixed32__winner_index"][:160] == np.repeat(np.arange(5),32))
                assert np.array_equal(out["legal"], expected)
        assert all(np.isfinite(x).all() for x in out.values())
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, path)


def select():
    totals = {}
    for v in MENU:
        count = np.zeros(3, dtype=int)
        for rx in SCREEN:
            for sd in f.SEEDS:
                with np.load(OUT / "screen" / f"{rx}_5_{sd}.npz") as z:
                    for i, arm in enumerate(("fixed32", v+"_gaussian", v+"_diffusion")):
                        count[i] += (z["legal"] & (z[arm] <= CUT)).sum()
        det, gaussian, diff = map(int, count)
        totals[v] = dict(fixed=det, gaussian=gaussian, diffusion=diff, worst_gain=min(diff-det, diff-gaussian))
    complexity = dict(channel=0, channel_noise=1, channel_reference=1, channel_support=1, full=3)
    winner = min(MENU, key=lambda v:(-totals[v]["worst_gain"],complexity[v],MENU.index(v)))
    f.common.freeze(OUT / "selection.json", dict(winner=winner, totals=totals, plan=e.sha(OUT/"plan.json")))
    return winner


def main():
    for stage in ("screen", "confirmation"):
        (OUT / stage).mkdir(parents=True, exist_ok=True)
    lock_plan()
    e.seed(72)
    raw = prev.read_raw()
    screen_imgs = prev.extract(raw, f.read(prev.OUT / "images.json"))
    link, nets = source_link(), networks()
    codec, rf = e.load_backbones()
    cuts = f.read(f.OUT/"thresholds.json")
    for i, rx in enumerate(SCREEN):
        evaluate(rx, 5, prev.TX+16*i, screen_imgs[37*i:37*i+37], nets, MENU, link, codec, rf, cuts, "screen")
        print("Screen", rx, flush=True)
    winner = select()
    imgs = fresh_images(raw)
    f.common.freeze(OUT/"holdout_lock.json", dict(selection=e.sha(OUT/"selection.json"), images=e.sha(OUT/"images.json")))
    print("Locked input variant", winner, flush=True)
    for i, rx in enumerate(FRESH):
        for snr in f.SNRS:
            evaluate(rx, snr, TX+16*i, imgs[37*i:37*i+37], nets, [winner], link, codec, rf, cuts, "confirmation")
        print("Confirmed", rx, flush=True)


if __name__ == "__main__":
    main()
