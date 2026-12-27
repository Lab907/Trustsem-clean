import torch
from torch.nn import functional as F
from common import config as c
from common.runtime import prepare

prepare()
import joint_fit as fit
from common.backbones import make_models, design_models, design_bands, chain_controls
from compact_inputs.model import training_context


@torch.no_grad()
def training_batch(base, bank, step):
    device = fit.t.DEV
    rng = torch.Generator(device=device).manual_seed(870000 + step)
    receivers = torch.randperm(6, generator=rng, device=device)[:2] + 10
    roster = torch.randperm(32, generator=rng, device=device)[:5]
    samples = torch.randperm(4500, generator=rng, device=device)[:74]
    labels = torch.randint(5, (64,), generator=rng, device=device)
    times = torch.randint(60, (64,), generator=rng, device=device)
    noise = torch.randn((64, 12, 32), generator=rng, device=device)
    truth_images = bank[samples[10:]]
    code = base.codec.encode(truth_images)
    b = base.inference_bands
    context, fixed, observed, targets, anchors = [], [], [], [], []
    for i, rx in enumerate(receivers.tolist()):
        indices = slice(32 * i, 32 * (i + 1))
        nonce = 51000000 + 4 * step + 2 * i
        support = base.codec.encode(bank[samples[5 * i : 5 * i + 5]].repeat(5, 1, 1, 1))
        sup, _ = fit.t.st.e.acquire(
            base.link, support, roster.repeat_interleave(5), rx, c.REFERENCE_DB, nonce
        )
        bg = base.enrollment_background(sup, base.link.estimator.raw)
        obs, clean = fit.t.st.e.acquire(
            base.link, code[indices], roster[labels[indices]], rx, c.REFERENCE_DB, nonce + 1
        )
        local, *rest = fit.t.st.e.features(obs, sup.bands, b, base.codec)
        extra = {}
        fit.t.st.r.add_projection(extra, obs.bands, base.link, bands=b)
        direction = extra["projection"].reshape(32, 6, 32)
        prior = b.cap(obs.bands, torch.cat((torch.zeros_like(direction), direction), 1))
        context.append(training_context(base.model, (local + prior, *rest), prior, bg))
        fixed.append(prior)
        observed.append(obs.bands)
        targets.append(b.cap(obs.bands, b.gather(clean - obs.bands, b.pick)) - prior)
        anchors.append(base.rf(sup.bands[:, 1]).reshape(5, 5, -1))
    return (
        tuple(map(torch.cat, (context, fixed, observed, targets))),
        torch.stack(anchors),
        truth_images,
        labels,
        times,
        noise,
    )


def train(out, smoke=False, design=False, chain=False):
    fit.t.seed(c.TRAIN_SEED)
    base = fit.load_paper_simulation()
    base.inference_bands.pick = [list(c.SEMANTIC_BANDS), list(c.RF_BANDS)]
    if chain:
        nets = chain_controls(base, c.TRAIN_SEED)
        base.inference_bands.pick = design_bands(c.CHAIN_CONTROLS[0])
    elif design:
        all_models = design_models(base, c.TRAIN_SEED)
        nets = {k: all_models[k] for k in c.DESIGN_CONTROLS}
    else:
        nets = make_models(base, c.TRAIN_SEED)
    opts = {
        k: torch.optim.AdamW(v.parameters(), lr=0.00035, fused=fit.t.DEV.type == "cuda")
        for k, v in nets.items()
    }
    bank, _ = fit.t.images()
    trace = []
    for step in range(1 if smoke else c.ARCH_STEPS):
        shared_batch = None if (design or chain) else training_batch(base, bank, step)
        loss_row = {}
        for k, net in nets.items():
            base.inference_bands.pick = design_bands(k)
            batch = training_batch(base, bank, step) if (design or chain) else shared_batch
            (ctx, fixed, observed, target), anchors, truth, labels, times, noise = batch
            loss, prediction = net.predict_training(target / net.scale, ctx, times, noise)
            corrected = base.inference_bands.put(
                observed, base.inference_bands.cap(observed, fixed + prediction * net.scale)
            )
            image = base.codec.decode(fit.t.inverse(corrected[:, 0]))
            logits = torch.einsum(
                "grd,gkad->grka", base.rf(corrected[:, 1]).reshape(2, 32, -1), anchors
            ).mean(-1)
            loss = (
                loss
                + 2 * F.mse_loss(image, truth)
                + 0.12 * F.cross_entropy(14 * logits.flatten(0, 1), labels)
            )
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opts[k].step()
            loss_row[k] = float(loss.detach())
        if step == 0 or (step + 1) % 100 == 0:
            trace.append({"step": step + 1, **loss_row})
            print("paired architectures", step + 1, loss_row, flush=True)
    if not smoke:
        name = "grouped-controls" if chain else "design-controls" if design else "backbones"
        torch.save({k: v.state_dict() for k, v in nets.items()}, out / f"{name}-{c.ARCH_STEPS}.pt")
