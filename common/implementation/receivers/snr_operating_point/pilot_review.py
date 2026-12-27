"""The selected fixed-SNR receiver and its final RF acceptance rule."""
import json
from pathlib import Path

import torch

from compact_inputs.factory import RELEASE, load_compact, verify
from projected_rf_diffusion import CalibratedProjectedReceiver
from projected_rf_diffusion.receiver import f

HERE = Path(__file__).resolve().parent
LOCK = HERE / "selected.lock.json"


def fingerprint_waveform(bands):
    return torch.view_as_real(f.e.inverse(bands[:, 1])).flatten(1)


def template_distances(support, query, projection):
    templates = (support @ projection).reshape(5, 5, projection.shape[1]).mean(1)
    return torch.cdist(query @ projection, templates).square()


class ReviewedReceiver(CalibratedProjectedReceiver):
    @torch.no_grad()
    def receive(self, observed, support_bands, roster, snr_stratum, sampling_seed,
                registration_background, *, diagnostics=False):
        out = super().receive(observed, support_bands, roster, snr_stratum, sampling_seed,
                              registration_background, diagnostics=diagnostics)
        distances = template_distances(fingerprint_waveform(support_bands),
                                       fingerprint_waveform(observed.bands), self.review_projection)
        distance = distances.gather(1, out["winner_index"].long()[:, None]).squeeze(1)
        if diagnostics:
            out["accepted_before_review"] = out["accepted"]
            out["review_distance_squared"] = distance
        out["accepted"] = out["accepted"] & (distance <= self.review_limit)
        return out


def load_reviewed(training_seed):
    spec = json.loads(LOCK.read_text(encoding="utf8"))
    verify(RELEASE, spec["compact_release_sha256"])
    verify(Path(__file__), spec["review_source_sha256"])
    artifact = HERE / spec["gate_file"]
    verify(artifact, spec["gate_sha256"])
    receiver = load_compact(training_seed, ReviewedReceiver)
    device = next(receiver.codec.parameters()).device
    gate = torch.load(artifact, map_location=device, weights_only=True)
    snr = spec["snr_db"]
    limit = gate["limits"][str(snr)]
    if (limit != spec["distance_squared_max"] or gate["projection"].shape != (512, 12)
            or not torch.isfinite(gate["projection"]).all()
            or receiver.inference_bands.pick != [spec["semantic_bands"], spec["rf_bands"]]):
        raise ValueError("The pilot review or wavelet bands differ from the selected configuration")
    receiver.snr_db = snr
    receiver.thresholds = {snr: spec["rf_score_threshold"]}
    receiver.review_projection = gate["projection"]
    receiver.review_limit = limit
    return receiver
