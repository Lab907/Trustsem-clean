"""RF and semantic diffusion at the frozen 3017 projection operating point."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from current_receiver import CurrentReceiver, study

f = study.f
STRENGTHS = (1.0, 0.5, 0.25, 0.125)


def accepted(scores, threshold):
    return scores["valid"] & (scores["score"] > threshold)


def choose_correction(projected, generated, anchors, rf, threshold, baseline):
    """Select the largest tested step preserving the winner, validity and gate side."""
    original = projected[:, 1]
    selected = original.clone()
    scores = {key: value.clone() for key, value in baseline.items()}
    strength = original.new_zeros(len(original))
    finite = torch.isfinite(generated).flatten(1).all(1)
    pending = finite.clone()
    decision = accepted(baseline, threshold)
    for step in STRENGTHS:
        if not pending.any():
            break
        trial = projected.clone()
        candidate = generated if step == 1 else torch.lerp(original, generated, step)
        trial[:, 1] = torch.where(finite[:, None, None, None], candidate, original)
        prediction = f.common.scores(rf, trial, anchors)
        keep = (pending & (prediction["winner"] == baseline["winner"])
                & (prediction["valid"] == baseline["valid"]) & (accepted(prediction, threshold) == decision))
        selected[keep] = trial[keep, 1]
        for key in scores:
            scores[key][keep] = prediction[key][keep]
        strength[keep] = step
        pending = pending & ~keep
    return selected, scores, strength


class ProjectedDiffusionReceiver(CurrentReceiver):
    """Drop-in successor to CurrentReceiver; reuses both outputs of its two diffusion draws."""

    @property
    def inference_bands(self):
        return getattr(self, "_inference_bands", f.BANDS)

    @torch.no_grad()
    def receive(self, observed, support_bands, roster, snr_stratum, sampling_seed,
                registration_background, *, diagnostics=False):
        c = observed.bands
        if support_bands.shape != (25,2,8,2,32) or len(roster) != 5 or len(set(roster)) != 5:
            raise ValueError("Expected five registered identities with five support packets each")
        if not len(c) or snr_stratum not in self.thresholds:
            raise ValueError("Expected queries and a calibrated SNR stratum")
        if registration_background.shape != (515,) or not torch.isfinite(registration_background).all():
            raise ValueError("Expected enrollment_background(support, support_raw)")
        bands = self.inference_bands
        local, *other = f.e.features(observed, support_bands, bands, self.codec)
        extra = {}
        f.common.add_projection(extra,c,self.link,bands=bands)
        direction = extra["projection"].reshape(len(c),6,32)
        fixed = bands.cap(c,torch.cat((torch.zeros_like(direction),direction),1))
        projected = bands.put(c,fixed)
        native = f.get_context(self.model,(local+fixed,*other),fixed,"full")
        bg = F.pad(registration_background,(0,29)).reshape(1,17,32).expand(len(c),-1,-1)
        context = torch.cat((native,bg),1)
        generator = torch.Generator(device=c.device).manual_seed(sampling_seed)
        draws = torch.cat([torch.randn(self.candidates,min(64,len(c)-i),12,32,
                           generator=generator,device=c.device) for i in range(0,len(c),64)],1)

        def semantic_candidate(delta):
            candidate = bands.put(c,bands.cap(c,torch.cat((delta,fixed[:,6:]),1)))
            candidate[:,1] = projected[:,1]
            return candidate

        semantic_residuals, rf_residuals = [], []
        for noise in draws:
            residual = self.model.read(context,noise)
            rf_residuals.append(bands.cap(c,fixed+residual)[:,6:])
            candidate = semantic_candidate(residual[:,:6])
            for _ in range(self.corrections):
                candidate,_ = f.e.observation_guide(candidate,observed,self.link.estimator,bands,self.codec)
            semantic_residuals.append(bands.gather(candidate-c,bands.pick)[:,:6])
        sem = semantic_candidate(torch.stack(semantic_residuals).mean(0))
        averaged = torch.stack(rf_residuals).mean(0)
        generated = bands.put(c,torch.cat((torch.zeros_like(averaged),averaged),1))[:,1]
        anchors = self.rf(support_bands[:,1]).reshape(5,5,-1)
        baseline = f.common.scores(self.rf,projected,anchors)
        threshold = self.thresholds[snr_stratum]
        rf_bands,scores,strength = choose_correction(projected,generated,anchors,self.rf,threshold,baseline)
        code = f.e.inverse(sem[:,0])
        wiener = getattr(self, "semantic_wiener", None)
        noise_power = getattr(observed, "normalized_noise", None)
        if wiener is not None and noise_power is not None:
            code, active = wiener.apply(code, noise_power)
        answer = dict(image=self.codec.decode(code), score=scores["score"],
                      valid=scores["valid"], winner_index=scores["winner"], threshold=threshold,
                      matched_identity=[roster[i] for i in scores["winner"].tolist()],
                      accepted=accepted(scores,threshold), rf_bands=rf_bands, rf_step=strength)
        if diagnostics:
            answer.update(projected_rf=projected[:,1], unguarded_rf=generated, projection_scores=baseline)
            if wiener is not None:
                answer["semantic_wiener_active"] = active if noise_power is not None else None
        return answer
