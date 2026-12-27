"""Guide each clean semantic estimate, then propagate its correction to the next DDIM state."""
import torch


@torch.no_grad()
def unguided_path(net, ctx, initial, schedule):
    state = initial
    time = torch.zeros(len(state), device=state.device, dtype=torch.long)
    rf_path = []
    for i, step in enumerate(schedule):
        rf_path.append(state[:, 6:])
        a = net.alpha[step]
        v = net(state, time + step, ctx)
        clean = a.sqrt()*state - (1-a).sqrt()*v
        if i+1 < len(schedule):
            eps = (1-a).sqrt()*state + a.sqrt()*v
            nxt = net.alpha[schedule[i+1]]
            state = nxt.sqrt()*clean + (1-nxt).sqrt()*eps
    return clean*net.scale, rf_path


@torch.no_grad()
def guided_path(net, ctx, initial, schedule, rf_path, physical, correct, bands, obs):
    # The shared denoiser expects a 12-channel latent. Reuse the unguided auxiliary
    # RF channels at each time; all physical RF outputs come from the fixed projection.
    state = initial[:, :6]
    scale = net.scale[:, :6]
    time = torch.zeros(len(state), device=state.device, dtype=torch.long)
    stats = []
    for i, step in enumerate(schedule):
        a = net.alpha[step]
        v = net(torch.cat((state, rf_path[i]), 1), time+step, ctx)[:, :6]
        clean = a.sqrt()*state - (1-a).sqrt()*v
        candidate = physical(clean*scale)
        guided, took_step = correct(candidate)
        assert torch.equal(guided[:, 1], candidate[:, 1])
        delta = bands.gather(guided-candidate, bands.pick)[:, :6]
        changed = delta.abs().flatten(1).amax(1) > 0
        if i+1 < len(schedule):
            eps = (1-a).sqrt()*state + a.sqrt()*v
            nxt = net.alpha[schedule[i+1]]
            before = nxt.sqrt()*clean + (1-nxt).sqrt()*eps
            state = before + nxt.sqrt()*(delta/scale)
            propagated = (state != before).flatten(1).any(1)
        else:
            propagated = torch.zeros_like(changed)
        stats.append(torch.stack((took_step.sum(), changed.sum(), propagated.sum())))
    return bands.gather(guided-obs.bands, bands.pick)[:, :6], torch.stack(stats)
