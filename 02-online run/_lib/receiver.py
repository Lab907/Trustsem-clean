"""Paper receiver, 8 dB registration and native baseline score rules."""
import copy
import numpy as np
import torch
from common import config as c
from common.runtime import prepare

prepare()
import four_method_site as e
from evaluate_yin import SPEC, _holdout, gate
from projected_rf_diffusion.receiver import f

fit = e.fit
METRICS = ("psnr", "ssim", "lpips")
DTYPE = np.dtype(
    [
        ("rx", "i4"),
        ("tx", "i4"),
        ("source", "i4"),
        ("image_ok", "i1"),
        ("score", "f8"),
        ("winner", "i4"),
        ("valid", "?"),
        *[(name, "f4") for name in METRICS],
    ]
)


class Experiment:
    def __init__(self):
        fit.t.seed(c.TRAIN_SEED)
        self.net = fit.load_paper_simulation()
        self.net.inference_bands.pick = copy.deepcopy([list(c.SEMANTIC_BANDS), list(c.RF_BANDS)])
        self.spec = e.site_lock()["simulation"]
        self.proj = e.paper.weights(fit.t.ROOT / self.spec["subband_projection"])
        _, self.reg = e.simulation_registry()
        self.frozen = e.site_state("simulation")
        self.link, self.groups, self.sources = fit.get_data("test", self.net)
        self.support = {}
        for rx, ids, enroll, _, _ in self.groups:
            sup, raw = e.acquire(
                self.link,
                enroll,
                ids[: c.REGISTERED_IDS].repeat_interleave(c.ENROLLMENT),
                rx,
                c.REFERENCE_DB,
                6000000 + rx * 1000 + 16,
            )
            self.support[rx] = (sup, self.net.enrollment_background(sup, raw))

    def low_rf_mask(self, obs):
        return (obs.normalized_noise >= 10 ** (-self.spec["route_max_snr_db"] / 10)).cpu().numpy()

    def trust_rank(self, rx, roster, coeffs, obs, route=True):
        feat = e.site.views(self.net, coeffs, self.proj)
        low = self.low_rf_mask(obs)
        if not route:
            low[:] = False
        d = np.empty((len(low), len(roster)))
        for field, mask in (("identity", ~low), ("subband", low)):
            if mask.any():
                d[mask] = -e.distances(
                    self.reg[f"trust_gallery_{rx}_{field}"],
                    self.frozen[f"bg_{rx}_{field}"],
                    feat[field][mask],
                    self.frozen["white_" + field],
                )
        idx = d.argmax(1)
        score = d[np.arange(len(idx)), idx]
        return dict(
            score=score,
            winner=roster[idx],
            valid=np.isfinite(d).all(1) & ((d == score[:, None]).sum(1) == 1),
        )

    def receive(self, obs, enrollment, roster, sample):
        sup, bg = enrollment
        return fit.CalibratedProjectedReceiver.receive(
            self.net, obs, sup.bands, roster.tolist(), c.REFERENCE_DB, sample, bg, diagnostics=True
        )


def pack(rx, tx, sources, rank, image, metrics=None):
    a = np.empty(len(tx), dtype=DTYPE)
    a["rx"], a["tx"], a["source"] = rx, tx, np.tile(sources, c.REGISTERED_IDS + c.UNKNOWN_IDS)
    a["image_ok"] = -1
    a["image_ok"][: c.LEGAL_PER_RX] = image
    for k in ("score", "valid", "winner"):
        a[k] = rank[k]
    for k in METRICS:
        a[k] = np.nan
        if metrics is not None:
            a[k][: c.LEGAL_PER_RX] = metrics[k]
    return a


def image_flags(im, truth):
    return (im[: c.LEGAL_PER_RX] - truth).square().mean((1, 2, 3)).cpu().numpy().astype(
        float
    ) <= 10 ** (-c.SIM_PSNR / 10)


def write_packets(file, blocks):
    np.savez_compressed(file, **{k: np.concatenate(v) for k, v in blocks.items()})


def baseline_rank(features, rx, ids, registry, choices):
    result = {}
    for m in c.MODELS[:-1]:
        v = registry[f"gallery_{rx}_{m}"]
        gallery = torch.as_tensor(
            v.reshape(c.REGISTERED_IDS, -1, v.shape[-1]), device=e.paper.DEV, dtype=torch.float32
        )
        feats = torch.as_tensor(features[m], device=e.paper.DEV, dtype=torch.float32)
        scores = e.paper.paired.match(gallery, feats)[choices[m]]
        result[m] = e.paper.score_record(scores, ids, torch.isfinite(scores).all(1))
    return result
