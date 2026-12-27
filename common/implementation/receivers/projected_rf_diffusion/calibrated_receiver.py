"""Constrain diffusion in RF coefficient space to the existing authentication score."""
import torch

from .receiver import ProjectedDiffusionReceiver, accepted, f


def same_authentication(candidate, reference):
    return ((candidate["score"] == reference["score"]) &
            (candidate["winner"] == reference["winner"]) &
            (candidate["valid"] == reference["valid"]))


@torch.no_grad()
def preserve_score(observed, proposed, projected, reference, anchors, rf, *, bands=None):
    """Keep nonzero RF corrections only after exact rescoring on the original verifier."""
    bands = f.BANDS if bands is None else bands
    indices = bands.pick[1]
    raw = observed[:,1,indices]
    x = proposed[:,indices].clone()
    selected = projected.clone()
    pending = (proposed != projected).flatten(1).any(1)
    rounds = torch.zeros_like(pending,dtype=torch.int16)
    for iteration in range(11):
        if not pending.any():
            break
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            trial = observed.clone()
            trial[:,1,indices] = x
            score = f.common.scores(rf,trial,anchors)
            match = same_authentication(score,reference)
            unresolved = pending & ~match
            if iteration < 10 and unresolved.any():
                gradient = torch.autograd.grad(score["score"][unresolved].sum(),x)[0]
        take = pending & match
        selected[take] = trial[take,1].detach()
        rounds[take] = iteration+1
        pending = unresolved
        if iteration == 10 or not pending.any():
            break
        # Minimum-norm linearized correction along the local authentication-score gradient.
        error = reference["score"] - score["score"].detach()
        norm_sq = gradient.square().flatten(1).sum(1)
        usable = torch.isfinite(norm_sq) & (norm_sq > 1e-12)
        pending = pending & usable
        factor = torch.where(pending,error/norm_sq.clamp_min(1e-12),0.)
        delta = x.detach()-raw + gradient.nan_to_num()*factor[:,None,None,None]
        delta = delta.flatten(1,2)
        limited = bands.cap(observed,torch.cat((torch.zeros_like(delta),delta),1))[:,6:]
        x = raw + limited.reshape_as(raw)

    final = observed.clone()
    final[:,1] = selected
    checked = f.common.scores(rf,final,anchors)
    # Verify the assembled batch through the same public scoring operation.
    mismatch = ~same_authentication(checked,reference)
    if mismatch.any():
        selected[mismatch] = projected[mismatch]
        rounds[mismatch] = 0
        final[:,1] = selected
        checked = f.common.scores(rf,final,anchors)
    if not same_authentication(checked,reference).all():
        raise RuntimeError("The frozen RF verifier failed its projection replay")
    return selected,checked,rounds


class CalibratedProjectedReceiver(ProjectedDiffusionReceiver):
    """Default dual-branch receiver. Report scores computed from the delivered RF bands."""

    @torch.no_grad()
    def receive(self, observed, support_bands, roster, snr_stratum, sampling_seed,
                registration_background, *, diagnostics=False):
        with torch.inference_mode(False):
            return self._receive_scored(observed,support_bands,roster,snr_stratum,sampling_seed,
                                        registration_background,diagnostics)

    def _receive_scored(self,observed,support_bands,roster,snr_stratum,sampling_seed,bg,diagnostics):
        # Observation guidance and RF score gradients need normal tensors even when the caller
        # captured the packet inside torch.inference_mode().
        if any(torch.is_inference(getattr(observed,k)) for k in ("bands","taps","noise","payload")):
            fields = {k:getattr(observed,k).clone() for k in ("bands","taps","noise","payload")}
            if getattr(observed, "normalized_noise", None) is not None:
                fields["normalized_noise"] = observed.normalized_noise.clone()
            observed = type(observed)(**fields)
        if torch.is_inference(support_bands):
            support_bands = support_bands.clone()
        if torch.is_inference(bg):
            bg = bg.clone()
        out = super().receive(observed,support_bands,roster,snr_stratum,sampling_seed,bg,diagnostics=True)
        anchors = self.rf(support_bands[:,1]).reshape(5,5,-1)
        selected,score,rounds = preserve_score(observed.bands,out["rf_bands"],out["projected_rf"],
                                               out["projection_scores"],anchors,self.rf,bands=self.inference_bands)
        if diagnostics:
            out["gate_only_rf"] = out["rf_bands"]
        else:
            for k in ("projected_rf","unguarded_rf","projection_scores"):
                del out[k]
        out.update(rf_bands=selected, rf_score_rounds=rounds,
                   score=score["score"], valid=score["valid"], winner_index=score["winner"],
                   matched_identity=[roster[i] for i in score["winner"].tolist()],
                   accepted=accepted(score,out["threshold"]))
        out["rf_step"] = torch.where(rounds>0,out["rf_step"],0.)
        return out
