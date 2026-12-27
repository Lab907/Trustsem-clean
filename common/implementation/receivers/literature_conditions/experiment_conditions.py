"""Paired input trials on the frozen pilot-projected receiver; no change to its default."""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as nnf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FACTORIAL = ROOT / "factorial_inputs"
sys.path.insert(0, str(FACTORIAL))
import design_train as d

spec = importlib.util.spec_from_file_location("paired_evaluate", FACTORIAL / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
e, f, r = d.e, d.f, d.r
OUT = HERE / "results"
NEW_RX = list(range(2800, 2816))
TX = 48000
ARMS = {
    "base": ["t"], "background": ["background515", "t"],
    "noise_map": ["noise_map", "t"], "innovation": ["innovation", "t"],
    "both": ["noise_map", "innovation", "t"],
    "both_background": ["background515", "noise_map", "innovation", "t"],
    "base_no_t": [], "both_no_t": ["noise_map", "innovation"],
}
TRIALS = ("noise_map", "innovation", "both", "both_background")


@torch.no_grad()
def conditions(obs, raw, codec, link):
    first, second = raw[:2]
    g1, g2 = [(v * link.pilot.conj()).mean(1) for v in (first, second)]
    alignment = torch.exp(-1j * (g2 * g1.conj()).angle())
    gain = torch.polar(((g1.abs() + g2.abs()) / 2).clamp_min(.05), g1.angle())
    discrepancy = (first - second * alignment[:, None]) / (2**.5 * gain[:, None])
    bands = d.B.pick[0]
    power = e.wave(discrepancy)[:, bands].square().sum(2)
    # Five neighboring coefficients in the same band; taperless circular boundary.
    local_power = nnf.avg_pool1d(nnf.pad(power, (2, 2), mode="circular"), 5, stride=1)
    noise_map = (local_power + 1e-8).log10().clamp(-6, 3)
    coarse = codec.decode(obs.payload)
    predicted = link.estimator.forward_channel(codec.encode(coarse), obs.taps)
    residual = e.wave(obs.payload - predicted)[:, bands]
    assert torch.isfinite(noise_map).all() and torch.isfinite(residual).all()
    return {"noise_map": noise_map.flatten(1), "innovation": residual.flatten(1)}


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    r.WIDTH.update(noise_map=96, innovation=192)
    r.ARMS = {name: {"start": "full", "factors": keys} for name, keys in ARMS.items()}
    r.OUT = OUT
    r.freeze(OUT / "protocol.json", dict(
        arms=ARMS, seeds=list(f.SEEDS), historical_steps=r.PLAN["steps"], comparison_snr=5,
        discovery_rx=d.TEST_RX, fresh_rx=NEW_RX, fresh_tx=TX, image_seed=960912,
        fresh_hardware_seed=860912, quality_mse=d.last.CUT, cuts=e.sha(f.OUT / "thresholds.json"),
        sampler="2 draws, 8 reverse steps per draw, 16 terminal corrections. Common fixed RF. Fixed32 control.",
        select="Among four new time-visible conditions maximize min(Jdiff-Jgaussian, Jdiff-Jfixed32), "
               "then Jdiff, then fewer factors and arm name on RX1240-1255. Fresh primary is the locked winner.",
        confirmation="At 5 dB compare winner against same-condition Gaussian, fixed32, base diffusion, and "
                     "registered-background diffusion. Positive per seed and positive paired receiver 95% lower "
                     "bound for all four contrasts required to claim an expanded diffusion benefit. Also report "
                     "difference in diffusion-minus-Gaussian advantage vs both old diffusion arms. "
                     "Time ablation and other pairings are descriptive.",
        sources={"runner": e.sha(Path(__file__)), "train": e.sha(Path(r.__file__)),
                 "evaluation": e.sha(Path(ev.__file__)), "feature_history": e.sha(r.PREV / "full_context_results/historical_features.pt")}))


def train():
    original = e.make_features
    def with_new(codec, rf, seg, link, stat, obs, raw, *args):
        inp, extra, anchors = original(codec, rf, seg, link, stat, obs, raw, *args)
        extra.update(conditions(obs, raw, codec, link))
        return inp, extra, anchors
    bank, _ = e.images()
    codec, rf = e.load_backbones()
    link, seg, stat = r.get_link(), e.segmentation(), d.historical_features()
    models = {}
    with patch.object(e, "make_features", with_new):
        for sd in f.SEEDS:
            e.seed(sd)
            nets = r.new_models(sd)
            r.train(sd, nets, bank, link, codec, rf, seg, stat)
            models[sd] = {k: m.eval().requires_grad_(False) for k, m in nets.items()}
    return models, (codec, rf, seg, stat)


def fresh_images():
    path = OUT / "fresh_images.json"
    raw = d.last.prev.read_raw()
    if not path.exists():
        train_bank, _ = e.images()
        used = {hashlib.sha256(img.tobytes()).hexdigest() for img in
                (train_bank.cpu().numpy() * 255).round().astype(np.uint8)}
        for base in [*ROOT.parent.glob("*3017*"), r.ROOT]:
            for entry in base.rglob("*.json"):
                if (entry.stat().st_size <= 8_000_000 and
                    any(s in entry.stem.lower() for s in ("image", "content", "cohort", "manifest"))):
                    used.update(re.findall(r'"([a-f0-9]{64})"', entry.read_text(encoding="utf8", errors="ignore")))
        rows = []
        for idx in np.random.default_rng(960912).permutation(len(raw)):
            key = hashlib.sha256(raw[idx].tobytes()).hexdigest()
            if idx >= 256 and key not in used:
                rows.append(dict(id=int(idx), sha256=key))
                used.add(key)
            if len(rows) == 37 * len(NEW_RX):
                break
        assert len(rows) == 37 * len(NEW_RX), "Insufficient unused test images"
        r.freeze(path, rows)
    return d.last.prev.extract(raw, d.read(path))


def run_stage(stage, ids, imgs, tx, arms, models, box):
    (OUT / stage).mkdir(exist_ok=True)
    for i, rx in enumerate(ids):
        ev.cell(rx, 5, tx + 16 * i, imgs[i*37:(i+1)*37], arms, models, box, stage)
        print(stage, rx, flush=True)


def totals(stage, ids, arms):
    masks = {name + "_" + fam: [] for name in arms for fam in f.FAMILIES}
    masks["fixed32"] = []
    masks["direct"] = []
    image_stats = {name: [] for name in masks}
    rf_counts = []
    for rx in ids:
        for sd in f.SEEDS:
            file = f"{rx}_5_{sd}.npz"
            with np.load(OUT / stage / file) as z:
                rf_counts.append([int(z["fixed_legal"].sum()), int(z["fixed_unknown"].sum())])
                if stage == "discovery":
                    with np.load(d.OUT / "confirmation" / file) as original:
                        for key in ("fixed_legal", "fixed_unknown", "fixed32__mse", "direct__mse"):
                            np.testing.assert_array_equal(z[key], original[key])
                        for family in f.FAMILIES:
                            k = family + "__mse"
                            np.testing.assert_array_equal(z["base_" + k], original["grid00000_" + k])
                for name in masks:
                    mse = z[name + "__mse"]
                    legal = z["direct_legal"] if name == "direct" else z["fixed_legal"]
                    masks[name].append(legal & (mse <= d.last.CUT))
                    image_stats[name].append(float((-10 * np.log10(mse)).mean()))
    m = {k: np.stack(v).reshape(len(ids), len(f.SEEDS), 160) for k, v in masks.items()}
    return m, {k: float(np.mean(v)) for k, v in image_stats.items()}, np.sum(rf_counts, axis=0).tolist()


def contrast(test, base, draws):
    delta = (test.astype(int) - base).sum(axis=2)
    return dict(net=int(delta.sum()), gained=int((test & ~base).sum()), lost=int((~test & base).sum()),
                seeds=delta.sum(axis=0).tolist(),
                receiver_ci_pp=np.percentile(100 * delta.sum(1)[draws].mean(1) / (test.shape[1]*test.shape[2]),
                                             [2.5, 97.5]).tolist())


def main():
    protocol()
    models, (codec, rf, seg, stat) = train()
    e.seed(72)
    ev.OUT = OUT
    link = d.last.source_link()
    extend = d.last.prev.paired.extend_link
    extend(link, d.HW_SEED, d.TX + 16*len(d.TEST_RX), max(d.TEST_RX)+1)
    box = (link, codec, rf, seg, stat, e.lpips_model(), d.read(f.OUT / "thresholds.json"))
    received_features = ev.rx_features
    def with_new(obs, raw, sup, sraw, codec, rf, link, seg, stat):
        inp, extra, anchors = received_features(obs, raw, sup, sraw, codec, rf, link, seg, stat)
        extra.update(conditions(obs, raw, codec, link))
        return inp, extra, anchors
    with patch.object(ev, "rx_features", with_new):
        reused = d.last.prev.extract(d.last.prev.read_raw(), d.read(d.OUT / "images.json"))
        run_stage("discovery", d.TEST_RX, reused, d.TX, ARMS, models, box)
        m, psnr, rf_counts = totals("discovery", d.TEST_RX, ARMS)
        counts = {k: int(v.sum()) for k, v in m.items()}
        def ranking(a):
            joint = counts[a + "_diffusion"]
            return (-joint + max(counts["fixed32"], counts[a + "_gaussian"]), -joint, len(ARMS[a]), a)
        winner = min(TRIALS, key=ranking)
        primary = list(dict.fromkeys(["base", "background", winner, "base_no_t", "both", "both_no_t"]))
        r.freeze(OUT / "selection.json", {"winner": winner, "confirmation_arms": primary,
                 "discovery": counts, "psnr": psnr, "rf_counts": rf_counts, "protocol": e.sha(OUT / "protocol.json"),
                 "weights": {str(sd): e.sha(OUT / f"weights_{sd}.pt") for sd in f.SEEDS}})
        extend(link, 860912, TX+16*len(NEW_RX), NEW_RX[-1]+1)
        run_stage("confirmation", NEW_RX, fresh_images(), TX, primary, models, box)
        fresh, q, rf_new = totals("confirmation", NEW_RX, primary)
    draws = np.random.default_rng(960913).integers(0, len(NEW_RX), (20000, len(NEW_RX)))
    win = fresh[winner + "_diffusion"]
    contrasts = {k: contrast(win, v, draws) for k, v in fresh.items()}
    controls = ("base_diffusion", "background_diffusion", "fixed32", winner + "_gaussian")
    def time_pairs(mats):
        return {k:contrast(mats[k+"_diffusion"], mats[k+"_no_t_diffusion"], draws) for k in ("base", "both")}
    gap_change = {}
    for k in ("base", "background"):
        diff = ((win.astype(int) - fresh[winner+"_gaussian"]) -
                (fresh[k+"_diffusion"].astype(int) - fresh[k+"_gaussian"])).sum(2)
        gap_change[k] = dict(net=int(diff.sum()), seeds=diff.sum(0).tolist(),
             ci_pp=np.percentile(100*diff.sum(1)[draws].mean(1)/320,[2.5,97.5]).tolist())
    result = dict(winner=winner, count={k:int(v.sum()) for k,v in fresh.items()}, psnr=q, rf_counts=rf_new,
                  comparisons=contrasts, gap_change=gap_change,
                  time_discovery=time_pairs(m), time_fresh=time_pairs(fresh),
                  primary_pass=all(min(contrasts[k]["seeds"])>0 and contrasts[k]["receiver_ci_pp"][0]>0 for k in controls))
    r.freeze(OUT / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
