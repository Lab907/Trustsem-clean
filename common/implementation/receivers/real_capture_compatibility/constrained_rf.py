"""Transfer the frozen RF generator to measured WLAN preambles with exact score protection."""
import hashlib
import math
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample

import evaluate as cap

sys.path.insert(0, str(cap.HERE.parent))
from projected_rf_diffusion.receiver import STRENGTHS, f
from snr_operating_point.compact_8db import load_selected


def paired(rf_bands):
    # Missing 256-point soft image payload. Zero denotes an unavailable condition.
    return torch.stack((torch.zeros_like(rf_bands), rf_bands), dim=1)


def same_rank(rank, baseline):
    return torch.stack([a == b for a,b in zip(rank,baseline)]).all(0)


@torch.no_grad()
def protect_measured_candidate(raw, projected, generated, bands, rf, anchors, threshold, baseline,
                               *, local_rank=None):
    """Protect the score, winner and validity of the active measured-data matcher."""
    score0, winner0, valid0 = baseline
    accept0 = valid0 & (score0 > threshold)
    strength = raw.new_zeros(len(raw))
    chosen = projected.clone()
    for step in STRENGTHS:
        trial = generated if step == 1 else torch.lerp(projected,generated,step)
        score, winner, valid = (local_rank(trial) if local_rank is not None
                                else cap.identity_scores(rf(trial),anchors,"satiq"))
        eligible = ((strength == 0) & (winner == winner0) & (valid == valid0)
                    & ((valid & (score > threshold)) == accept0))
        chosen[eligible] = trial[eligible]
        strength[eligible] = step
        if (strength > 0).all():
            break

    ids = bands.pick[1]
    anchors_unit = F.normalize(anchors,dim=-1) if local_rank is None else None
    corrected = projected.clone()
    updates = torch.zeros(len(raw),device=raw.device,dtype=torch.int16)
    pending = (chosen != projected).flatten(1).any(1)
    x = chosen[:,ids]
    for iteration in range(11):  # initial score, followed by up to ten gradient corrections
        if not pending.any():
            break
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            trial = projected.clone()
            trial[:,ids] = x
            if local_rank is None:
                embedding = rf(trial)
                rank = cap.identity_scores(embedding.detach(),anchors,"satiq")
            else:
                rank = local_rank(trial)
            match = same_rank(rank,baseline)
            corrected[pending & match] = trial.detach()[pending & match]
            pending = pending & ~match
            if iteration == 10 or not pending.any():
                break
            # SatIQ uses NumPy. Differentiate the equivalent mean cosine score for the
            # actual measured winner; only SatIQ itself decides equality and acceptance.
            if local_rank is None:
                cosines = (F.normalize(embedding,dim=-1)[:,None,:]*anchors_unit[rank[1]]).sum(-1)
                differentiable = -(1-cosines).clamp_min(0).mean(1)
            else:
                differentiable = rank[0]
            gradient = torch.autograd.grad(differentiable[pending].sum(),x)[0]
        norm2 = gradient.square().flatten(1).sum(1)
        pending = pending & torch.isfinite(norm2) & (norm2 > 1e-12)
        updates[pending] += 1
        factor = torch.where(pending,(score0-rank[0])/norm2.clamp_min(1e-12),0.)
        delta = (x.detach()-raw[:,ids]+gradient.nan_to_num()*factor.to(x.dtype)[:,None,None,None]).flatten(1,2)
        limited = bands.cap(paired(raw),torch.cat((torch.zeros_like(delta),delta),1))[:,6:]
        x = raw[:,ids] + limited.reshape_as(x)

    def score_final(coeff):
        return local_rank(coeff) if local_rank is not None else cap.identity_scores(rf(coeff),anchors,"satiq")
    final = score_final(corrected)
    mismatch = ~same_rank(final,baseline)
    if mismatch.any():
        corrected[mismatch] = projected[mismatch]
        final = score_final(corrected)
    if not same_rank(final,baseline).all():
        raise RuntimeError("Delivered RF coefficients failed measured score protection")
    return corrected, final, strength, updates


class MeasuredDiffusion:
    def __init__(self, seed, pilot, receiver=None):
        self.seed = seed
        self.receiver = load_selected(seed) if receiver is None else receiver
        self.pilot = pilot
        self.bands = self.receiver.inference_bands
        assert not self.receiver.model.keep_channel
        if receiver is None:
            assert self.bands.pick[1] == cap.LOCK["rf_bands"]

    def gallery_conditions(self, blocks, raw):
        """Use both real identities and all five registrations per identity."""
        aligned, _ = cap.aligned_symbols(blocks, self.pilot)
        def lift(x):
            return torch.as_tensor(resample(x, 256, axis=-1), device=raw.device, dtype=torch.complex64)
        first, second = lift(aligned).unbind(1)
        empty = torch.zeros_like(first)
        desc = f.e.descriptors(SimpleNamespace(bands=paired(raw)), (first,second,empty), lift(self.pilot))
        mean, scale = self.receiver.stat[:2]
        desc = ((desc-mean)/scale).clamp(-8, 8).reshape(-1, 5, 2, 128)
        desc[:, :, 0] = 0
        bg = torch.stack((desc.mean((0,1)), desc.var(1,unbiased=True).mean(0).sqrt()),dim=1).flatten()
        bg = torch.cat((bg, bg.new_tensor([math.log1p(len(raw)),math.log1p(len(desc)),1.])))
        support = raw[:,self.bands.pick[1]].flatten(1,2).mean(0,keepdim=True)
        return support, F.pad(bg, (0,29)).reshape(1,17,32)

    def initial_states(self, blocks):
        # The query's received bytes key its independent draws, irrespective of labels or batching.
        states = []
        for block in blocks:
            digest = hashlib.sha256(self.seed.to_bytes(4,"little") + block.tobytes()).digest()
            rng = torch.Generator().manual_seed(int.from_bytes(digest[:8],"little"))
            states.append(torch.randn(2,12,32,generator=rng))
        return torch.stack(states,1).to(cap.DEV)

    @torch.no_grad()
    def receive(self, blocks, raw, projected, gallery, anchors, threshold, measured_rank, *, coarse_rgb=None,
                local_rank=None, return_coefficients=False, generated_overrides=None):
        c, base = paired(raw), paired(projected)
        bands, model, rf = self.bands, self.receiver.model, self.receiver.rf
        aligned, gains = cap.aligned_symbols(blocks,self.pilot)
        relative_phase = np.angle(gains[:,1]*gains[:,0].conj())
        difference = aligned[:,0] - aligned[:,1]*np.exp(-1j*relative_phase[:,None])
        noise = raw.new_tensor(np.mean(abs(difference)**2,axis=1)/2)
        support, background = gallery
        fixed = bands.gather(base-c,bands.pick)
        rgb = raw.new_zeros(len(c),3,32) if coarse_rgb is None else coarse_rgb
        if rgb.shape != (len(c),3,32):
            raise ValueError("Expected three pooled coarse-image channels of length 32")
        inputs = (bands.gather(base,bands.pick), bands.references(c), support.expand(len(c),-1,-1),
                  rgb, None, noise)
        context = torch.cat((f.get_context(model,inputs,fixed,"full"),background.expand(len(c),-1,-1)),1)
        deltas = [bands.cap(c, fixed + model.read(context,state))[:,6:] for state in self.initial_states(blocks)]
        avg = torch.stack(deltas).mean(0)
        generated = bands.put(c,torch.cat((torch.zeros_like(avg),avg),1))[:,1]
        if generated_overrides is not None:
            indices, values = generated_overrides
            generated[indices] = values
        if not torch.isfinite(generated).all():
            raise ValueError("Nonfinite measured RF diffusion output")
        kept, rank, strength, updates = protect_measured_candidate(
            raw,projected,generated,bands,rf,anchors,threshold,measured_rank,local_rank=local_rank)
        generated_changed = (generated != projected).flatten(1).any(1)
        ids = bands.pick[1]
        other = [i for i in range(8) if i not in ids]
        assert torch.equal(kept[:,other],raw[:,other])
        def rms(x):
            return x.square().mean((2,3)).sqrt()
        assert (rms(kept[:,ids]-raw[:,ids]) <= cap.LOCK["relative_rms_cap"]*rms(raw[:,ids]) + 1e-6).all()
        change = (kept-projected).square().mean((1,2,3)).sqrt()
        trace = dict(generated_changed=generated_changed, tried_strength=strength,
                     score_gradient_updates=updates, delivered_change_rms=change)
        if return_coefficients:
            trace["coefficients"] = kept
        return rank, trace
