"""Train codec, identity network and compact denoiser with one backward pass per batch."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_steps as t
from compact_inputs.model import training_context
from common_thresholds import CONFIG, ratio_decisions as decisions
from projected_rf_diffusion import CalibratedProjectedReceiver
from snr_operating_point.release_8db import load_selected

sys.path.insert(0, str(t.ROOT / "chapter_no_review"))
from replay import get_data, sweep

OUT = HERE / "results"
SEED = 1701
STEPS = 3800
SNR = 8
SCALES = (0.08425626, 6.59003830, 1.00390816)
WEIGHTS = {
    "starting": (0.546424, 0.403576, 0.050000),
    "equal": (1 / 3, 1 / 3, 1 / 3),
    "image": (0.70, 0.20, 0.10),
    "rf": (0.25, 0.65, 0.10),
    "balanced": (0.45, 0.45, 0.10),
    "diffusion25": (0.40, 0.35, 0.25),
    "diffusion50": (0.25, 0.25, 0.50),
}
MODULES = ("codec", "rf", "model")
LR = (0.0015, 0.001, 0.00035)


def write(name, value):
    OUT.mkdir(exist_ok=True)
    dst = OUT / name
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(dst)


def fresh():
    net = load_selected(SEED, semantic_wiener=False)
    t.seed(t.P["base_seed"])
    net.codec = t.Codec().to(t.DEV)
    net.rf = t.Identity().to(t.DEV)
    net.model.load_state_dict(
        torch.load(t.OUT / "candidates" / f"model_{SEED}_0.pt", weights_only=True, map_location=t.DEV)
    )
    return net


def loss_batch(net, bank, index, validating=False):
    """Two receiver domains, a shared five-identity roster and 64 legal queries."""
    start = 16 if validating else 10
    rng = torch.Generator(device=t.DEV).manual_seed((920000 if validating else 870000) + index)
    rxs = torch.randperm(6, generator=rng, device=t.DEV)[:2] + start
    ids = torch.randperm(32, generator=rng, device=t.DEV)[:5]
    lo, hi = (5800, 6400) if validating else (0, 4500)
    indices = torch.randperm(hi - lo, generator=rng, device=t.DEV)[:74] + lo
    labels = torch.randint(5, (64,), generator=rng, device=t.DEV)
    times = torch.randint(60, (64,), generator=rng, device=t.DEV)
    noise = torch.randn((64, 12, 32), generator=rng, device=t.DEV)
    bands = net.inference_bands
    pic = bank[indices[10:]]
    code = net.codec.encode(pic)
    contexts = []
    fixeds = []
    seen = []
    targets = []
    anchors = []
    for i, rx in enumerate(rxs.tolist()):
        sl = slice(i * 32, (i + 1) * 32)
        nonce = (51800000 if validating else 51000000) + index * 4 + 2 * i
        with torch.no_grad():
            support_code = net.codec.encode(bank[indices[i * 5 : i * 5 + 5]].repeat(5, 1, 1, 1))
            sup, _ = t.st.e.acquire(net.link, support_code, ids.repeat_interleave(5), rx, SNR, nonce)
            bg = net.enrollment_background(sup, net.link.estimator.raw)
        obs, truth = t.st.e.acquire(net.link, code[sl], ids[labels[sl]], rx, SNR, nonce + 1)
        c = obs.bands
        # Reuse the inference features with autograd enabled for this training call.
        local, *rest = t.st.e.features.__wrapped__(obs, sup.bands, bands, net.codec)
        extra = {}
        t.st.r.add_projection(extra, c, net.link, bands=bands)
        direction = extra["projection"].reshape(32, 6, 32)
        fixed = bands.cap(c, torch.cat((torch.zeros_like(direction), direction), 1))
        contexts.append(training_context(net.model, (local + fixed, *rest), fixed, bg))
        anchors.append(net.rf(sup.bands[:, 1]).reshape(5, 5, -1))
        seen.append(c)
        targets.append(truth)
        fixeds.append(fixed)
    c, truth, fixed = map(torch.cat, (seen, targets, fixeds))
    codec_loss = F.mse_loss(net.codec.decode(t.inverse(c[:, 0])), pic) + 0.25 * F.mse_loss(
        net.codec.decode(code), pic
    )
    domain = F.one_hot((rxs - start).repeat_interleave(32), 6).float()
    rf_loss = t.identity_terms(net.rf, c[:, 1], truth[:, 1], ids[labels], domain)["total"]
    # The paired supervision is a target; the received inputs and both output heads are differentiable.
    desired = (bands.cap(c, bands.gather(truth - c, bands.pick)) - fixed).detach()
    velocity, pred = net.model.predict_training(
        desired / net.model.scale, torch.cat(contexts), times, noise
    )
    corrected = bands.put(c, bands.cap(c, fixed + pred * net.model.scale))
    image_mse = F.mse_loss(net.codec.decode(t.inverse(corrected[:, 0])), pic)
    logits = torch.einsum(
        "grd,gkad->grka", net.rf(corrected[:, 1]).reshape(2, 32, -1), torch.stack(anchors)
    ).mean(-1)
    identity_ce = F.cross_entropy(14 * logits.flatten(0, 1), labels)
    return torch.stack((codec_loss, rf_loss, velocity + 2 * image_mse + 0.12 * identity_ce))


@torch.no_grad()
def validation(net, bank):
    return torch.stack([loss_batch(net, bank, i, True) for i in range(8)]).mean(0)


@torch.no_grad()
def evaluate(net, mode, *, packet_rows=None, snr=SNR, test_data_seed=None):
    """Re-encode the prescribed source images with this candidate's own sender."""
    draw_offset = 0
    if test_data_seed is not None and mode != "test":
        raise ValueError("A test data seed only applies to the main test cohort")
    if mode == "transfer":
        from low_snr_check import _holdout, gate

        meta = json.loads(
            (t.ROOT / "chapter_no_review/rf_low_snr_results/confirmation_panel.json").read_text()
        )
        pool, indices = _holdout.new_images(meta["image_seed"])
        lookup = {int(idx): i for i, idx in enumerate(indices)}
        pics = torch.cat(pool)[[lookup[idx] for idx in meta["image_ids"]]]
        rx_range = range(44610, 44618)
        link, groups = gate.simulated_groups(
            net, rx_range, 610000, meta["hardware_seed"], list(pics.split(37))
        )
        assert [g[1].tolist() for g in groups] == meta["tx"]
    elif mode in ("development", "calibration", "test"):
        rx_range = {"development": range(33000, 33004), "calibration": range(33004, 33008),
                    "test": range(33700, 33716)}[mode]
        if test_data_seed is None:
            link, groups, _ = get_data("development" if mode == "calibration" else mode, net)
        else:
            from evaluate_yin import SPEC, _holdout, gate

            images, _ = _holdout.new_images(test_data_seed)
            link, groups = gate.simulated_groups(net, rx_range, SPEC["future_tx_start"], SPEC["hardware_seed"], images)
            draw_offset = (test_data_seed - SPEC["images_seed"]) * 1_000_000
    else:
        raise ValueError("Unknown evaluation cohort")
    folder = t.ROOT / "chapter_no_review/rf_low_snr_results"
    projection = torch.load(
        folder / json.loads((folder / "subband.json").read_text())["projection"],
        map_location=t.DEV,
        weights_only=True,
    )
    rows = []
    for rx, ids, registered, query, truth in groups:
        if rx not in rx_range:
            continue
        nonce = 6000000 + draw_offset + rx * 1000 + round(10 * snr) // 5
        sup, _ = t.st.e.acquire(link, registered, ids[:5].repeat_interleave(5), rx, snr, nonce)
        bg = net.enrollment_background(sup, link.estimator.raw)
        tx = ids.repeat_interleave(32)
        obs, _ = t.st.e.acquire(link, query, tx, rx, snr, nonce + 1)
        result = CalibratedProjectedReceiver.receive(
            net,
            obs,
            sup.bands,
            ids[:5].tolist(),
            SNR,
            sweep.sampling_seed(rx, snr, SEED),
            bg,
            diagnostics=True,
        )
        mse = np.full(len(tx), np.nan)
        mse[: len(truth)] = (result["image"][: len(truth)] - truth).square().mean((1, 2, 3)).cpu().numpy()

        def judge(s, q):
            return decisions(
                s.reshape(5, 5, -1).cpu().numpy(),
                q.cpu().numpy(),
                ids[:5].cpu().numpy(),
                mse,
                tx.cpu().numpy(),
            )

        q = result["rf_bands"]
        flags = judge(net.rf(sup.bands[:, 1]), net.rf(q))
        low = (obs.normalized_noise >= 10 ** (-6 / 10)).cpu().numpy()
        if low.any():
            other = judge(sup.bands[:, 1].flatten(1) @ projection, q.flatten(1) @ projection)
            for key in ("rf_correct", "joint", "accepted", "score", "winner", "valid"):
                flags[key][low] = other[key][low]
        assert flags["legal"].sum() == len(truth) == 160
        if packet_rows is not None:
            legal = flags["legal"]
            packet_rows.append(dict(rx=rx, mse=mse[legal], score=flags["score"][legal],
                                    correct=(flags["winner"] == tx.cpu().numpy())[legal] & flags["valid"][legal]))
        counts = {k: int(flags[k].sum()) for k in ("legal", "image_ok", "rf_correct", "joint")}
        rows.append(
            dict(
                rx=rx,
                **counts,
                joint_bits=np.packbits(flags["joint"][:160]).tobytes().hex(),
                psnr=float(np.mean(-10 * np.log10(mse[:160].clip(min=1e-16)))),
                unknown_accepted=int((~flags["legal"] & flags["accepted"]).sum()),
            )
        )
    assert [r["rx"] for r in rows] == list(rx_range)
    return dict(
        rows=rows,
        **{
            k: sum(r[k] for r in rows)
            for k in ("legal", "image_ok", "rf_correct", "joint", "unknown_accepted")
        },
        psnr=float(np.mean([r["psnr"] for r in rows])),
    )


def train_model(name, bank, end, on_validation=None, *, weights=None):
    net = fresh()
    models = [getattr(net, k).train().requires_grad_(True) for k in MODULES]
    opt = torch.optim.AdamW(
        [dict(params=m.parameters(), lr=lr) for m, lr in zip(models, LR)], fused=t.DEV.type == "cuda"
    )
    coeff = bank.new_tensor(WEIGHTS[name] if weights is None else weights) / bank.new_tensor(SCALES)
    trace = []
    audit = {}
    for step in range(end + 1):
        if step % 50 == 0 or step == end:
            v = validation(net, bank)
            trace.append(dict(step=step, losses=v.tolist(), total=float(v @ coeff)))
            if on_validation is not None:
                on_validation(step, net)
        if step == end:
            break
        if step == 0:
            before = [[p.detach().clone() for p in m.parameters()] for m in models]
        opt.zero_grad(set_to_none=True)
        total = loss_batch(net, bank, step) @ coeff
        total.backward()
        norms = [torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True) for m in models]
        opt.step()
        if step == 0:
            for k, m, old, g in zip(MODULES, models, before, norms):
                delta = max(float((p.detach() - q).abs().max()) for p, q in zip(m.parameters(), old))
                assert g > 0 and delta > 0
                audit[k] = dict(grad_norm=float(g), max_step=delta)
        if (step + 1) % 500 == 0:
            print(name, step + 1, flush=True)
    for m in models:
        m.eval().requires_grad_(False)
    return net, trace, audit


def run_arm(name, bank, smoke=False, *, weights=None):
    end = 2 if smoke else STEPS
    weights = WEIGHTS[name] if weights is None else weights
    net, trace, audit = train_model(name, bank, end, weights=weights)
    if smoke:
        print("smoke", audit, trace, flush=True)
        return
    dev = evaluate(net, "development")
    tmp = OUT / (name + ".pt.tmp")
    torch.save({k: getattr(net, k).state_dict() for k in MODULES}, tmp)
    tmp.replace(OUT / (name + ".pt"))
    write(
        name + ".json",
        dict(name=name, weights=weights, steps=end, audit=audit, trace=trace, development=dev),
    )
    print(name, "development", dev["joint"], "/", dev["legal"], flush=True)


def load_arm(arm):
    net = load_selected(SEED, semantic_wiener=False)
    if arm != "staged":
        state = torch.load(OUT / (arm + ".pt"), map_location=t.DEV, weights_only=True)
        for k in MODULES:
            getattr(net, k).load_state_dict(state[k])
    for k in MODULES:
        getattr(net, k).eval().requires_grad_(False)
    return net


def load_paper_simulation():
    """Load the frozen paper weights and ordered inference slots for the simulated link."""
    training = CONFIG["simulation_joint_training"]
    checkpoint = t.ROOT / training["checkpoint"]
    if checkpoint.parent != OUT or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != training["checkpoint_sha256"]:
        raise ValueError("Joint-training checkpoint differs from the paper configuration")
    net = load_arm(checkpoint.stem)
    bands = CONFIG["simulation_inference_bands"]
    ordered = [list(bands[key]) for key in ("semantic", "rf")]
    if any(len(branch) != 3 or len(set(branch)) != 3 or not set(branch) <= set(range(8)) for branch in ordered):
        raise ValueError("Each branch needs three distinct ordered Haar packet bands from 0 to 7")
    net.inference_bands.pick = ordered
    return net


def finish():
    candidates = [json.loads((OUT / (k + ".json")).read_text()) for k in WEIGHTS]
    # On a tie retain the starting formula, then prefer the nearest weights to it.
    chosen = max(
        candidates,
        key=lambda r: (
            r["development"]["joint"],
            -float(np.linalg.norm(np.array(r["weights"]) - WEIGHTS["starting"])),
        ),
    )
    write(
        "selection.json",
        dict(
            chosen=chosen["name"],
            criterion="8 dB development joint count, then distance to starting weights",
            steps=STEPS,
            seed=SEED,
            config=CONFIG["protocol"],
            dev_joint={r["name"]: r["development"]["joint"] for r in candidates},
        ),
    )
    results = {}
    for arm in dict.fromkeys(["staged", "starting", chosen["name"]]):
        results[arm] = evaluate(load_arm(arm), "test")
        print(arm, "confirmation", results[arm]["joint"], flush=True)
    write("confirmation.json", results)


def transfer():
    selection = json.loads((OUT / "selection.json").read_text())
    chosen = selection["chosen"]
    record = json.loads((OUT / (chosen + ".json")).read_text())
    net = load_arm(chosen)
    bank, _ = t.images()
    losses = validation(net, bank).cpu().numpy()
    np.testing.assert_allclose(losses, record["trace"][-1]["losses"], rtol=1e-5, atol=1e-7)
    replay = evaluate(net, "development")
    assert [row["joint_bits"] for row in replay["rows"]] == [
        row["joint_bits"] for row in record["development"]["rows"]
    ], "Reloaded model gives different paired development decisions"
    print("Verified reloaded validation losses and all development joint decisions", flush=True)
    del net, bank
    # Report any development ties without using confirmation data to change the selected arm.
    tied = [arm for arm, hits in selection["dev_joint"].items() if hits == selection["dev_joint"][chosen]]
    arms = dict.fromkeys(["staged", "starting", chosen, *tied])
    confirmation = json.loads((OUT / "confirmation.json").read_text())
    for arm in arms:
        if arm not in confirmation:
            confirmation[arm] = evaluate(load_arm(arm), "test")
    write("confirmation.json", confirmation)
    write("transfer.json", {arm: evaluate(load_arm(arm), "transfer") for arm in arms})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    mode.add_argument("--candidate", choices=WEIGHTS, help="Train one candidate without selecting on its results.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    t.seed(SEED)
    if args.transfer:
        transfer()
    else:
        bank, _ = t.images()
        if args.smoke:
            run_arm("starting", bank, True)
        else:
            for name in [args.candidate] if args.candidate else WEIGHTS:
                if not ((OUT / (name + ".json")).is_file() and (OUT / (name + ".pt")).is_file()):
                    run_arm(name, bank)
            if args.candidate is None:
                finish()
                transfer()
