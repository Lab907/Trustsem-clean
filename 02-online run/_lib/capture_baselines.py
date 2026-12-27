import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.signal import resample
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as c
from common.runtime import prepare, extended

prepare(capture=True)
BASE = extended(c.RESEARCH)
JOURNAL = BASE / "journal_baselines/journal_single_task"
REAL = BASE / "real_capture_compatibility"
ARCHIVE = c.DATA / "wifi/data.zip"
ARCHIVE_SHA = "0c96973c858aeefd29e170695ac5066615a28407cd085dca1923a40bf4eeabec"
sys.path[:0] = [str(JOURNAL), str(BASE)]

import commin  # noqa: E402
from adapt import load_models  # noqa: E402
from iq_check import ComplexInputID, EnvelopeDDPM  # noqa: E402
from semantic_guidance import Models, guo  # noqa: E402
from semantic_preamble_comparison import guided_rf  # noqa: E402
from train import DEV, latent  # noqa: E402

NAMES = c.MODELS[:3]
METRIC = {"Guo": "dratio", "CommIN": "dratio", "MSCBAM-DDPM": "distance"}
SEED = c.TRAIN_SEED


class Streams:
    """Same access pattern as wifi_contrastive_holdout.Streams."""

    def __init__(self, archive):
        self.archive, self.cache = archive, {}

    def link(self, rx, tx):
        if (rx, tx) not in self.cache:
            raw = self.archive.read(f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin")
            self.cache[rx, tx] = np.frombuffer(raw, "<c8").reshape(-1, 128)
        return self.cache[rx, tx]


def material(ds, rows):
    return np.stack([ds.link(r["rx"], r["tx"])[r["block"]] for r in rows])


def frozen_model(model, state):
    model.load_state_dict(state)
    return model.to(DEV).eval().requires_grad_(False)


def tensor(x):
    return torch.as_tensor(x, device=DEV)


def rf_input(raw, pilot):
    reps = raw.astype(np.complex128).reshape(-1, 2, 64)
    shifts = np.stack([np.roll(pilot, k) for k in range(64)])
    lag = (abs(reps @ shifts.conj().T) ** 2).sum(1).argmax(1)
    aligned = np.take_along_axis(reps, ((np.arange(64) + lag[:, None]) % 64)[:, None, :], axis=-1)
    gains = (aligned * pilot.conj()).mean(-1)
    scale = abs(gains).mean(1)
    assert np.all(scale > 1e-10)
    waves = aligned * np.exp(-1j * np.angle(gains))[:, :, None] / scale[:, None, None]
    residual = resample(waves.mean(1) - pilot, 256, axis=-1)
    noise = np.sqrt((abs(waves[:, 0] - waves[:, 1]) ** 2).mean(1) / 2)
    return (
        latent(tensor(residual.astype(np.complex64))),
        tensor(noise.astype(np.float32)).view(-1, 1, 1, 1),
    )


def match2(support, query):
    """evaluate.match() generalised to two registered identities."""
    center = support.mean(1)
    scale = (support - center[:, None]).square().mean((0, 1))
    scale = (0.5 * scale + 0.5 * scale.mean()).clamp_min(1e-8)
    d = ((query[:, None] - center).square() / scale).mean(-1)
    cos = F.normalize(query) @ F.normalize(center).T

    def ratio(dist):
        first, second = dist.topk(2, largest=False).values.unbind(1)
        return -dist / torch.where(
            dist == first[:, None], second[:, None], first[:, None]
        ).clamp_min(1e-7)

    return dict(cos=cos, ratio=ratio((1 - cos).clamp_min(0)), distance=-d, dratio=ratio(d))


def record(values, ids, query_valid):
    best, index = values.topk(2, dim=1)
    valid = (best[:, 0] > best[:, 1]) & query_valid & torch.isfinite(best[:, 0])
    return dict(
        score=best[:, 0].cpu().numpy(),
        winner=ids[index[:, 0]].cpu().numpy(),
        valid=valid.cpu().numpy(),
    )


@torch.no_grad()
def main(out):
    # Mirror capture_table5.main() exactly: CommIN is the only baseline whose feature path
    # back-propagates through convolutions (guided_rf uses autograd.grad), and cuDNN's conv
    # backward is non-deterministic unless these flags are set. Without them CommIN scores
    # drift by ~1e-3 between runs, which flips 1-2 decisions at the frozen cutoff.
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    assert digest.hexdigest() == ARCHIVE_SHA, "archive hash mismatch"
    print("archive verified", flush=True)

    rows = json.loads((c.DATA / "capture_inputs/rounds.json").read_text(encoding="utf8"))
    assert len(rows) == c.CAPTURE_LEGAL
    events = [
        r
        for r in csv.DictReader(
            (REAL / "four_arm_local_match_results/events.csv").open(encoding="utf-8-sig")
        )
        if r["arm"] == "full" and r["seed"] == str(SEED)
    ]
    unknown = [
        dict(id=r["id"], rx=int(r["rx"]), tx=int(r["tx"]), block=int(r["block"]))
        for r in events
        if r["tx"] not in ("1", "2")
    ]
    assert len(unknown) == c.CAPTURE_UNKNOWN and {r["rx"] for r in unknown} == {6}
    print("legal", len(rows), "unknown", len(unknown), flush=True)

    models, _, pscale = load_models()
    gm = frozen_model(
        Models(),
        torch.load(JOURNAL / "semantic_guidance/weights.pt", map_location=DEV, weights_only=True),
    )
    iq = torch.load(JOURNAL / "iq_weights.pt", map_location=DEV, weights_only=True)
    identity = frozen_model(ComplexInputID(), iq["identity"])
    aug = frozen_model(EnvelopeDDPM(), iq["aug"])
    hw = torch.load(
        JOURNAL / "composed_receivers/semantic_preamble/weights.pt",
        map_location=DEV,
        weights_only=True,
    )
    inn = frozen_model(commin.Degradation(8), hw["inn"])

    with np.load(c.DATA / "capture_inputs/radio.npz") as data:
        pilot = data["pilot"]
        gallery_raw = {rx: data[f"gallery_{rx}"] for rx in (5, 6)}
        query_raw = {rx: data[f"query_{rx}"] for rx in (5, 6)}

    with ZipFile(ARCHIVE) as archive:
        ds = Streams(archive)
        unknown_raw = material(ds, unknown)
    print("materialised unknown preambles", unknown_raw.shape, flush=True)

    def extract(raw, seed):
        x, level = rf_input(raw, pilot)
        buckets = {k: [] for k in NAMES}
        for start in range(0, len(raw), 48):
            w = x[start : start + 48]
            sigma = level[start : start + 48] / np.sqrt(2.0)
            seed_batch = seed + start
            a = guo(
                gm,
                "preamble",
                w / gm.rf_scale,
                (sigma / gm.rf_scale).clamp(0.012, 6),
                8,
                2,
                seed_batch,
            )
            b = guided_rf(
                w / pscale,
                (sigma / pscale).clamp(0.012, 6),
                models["rf_prior"],
                inn,
                4,
                1.0,
                0.1,
                hw["limit"],
                seed_batch,
            )
            for name, z in zip(NAMES, (a, b, identity(w / iq["input_scale"]))):
                buckets[name].append(z.flatten(1).cpu().double().numpy())
        return {k: np.concatenate(v) for k, v in buckets.items()}

    ids = np.array([1, 2])
    feats = {}
    for rx in (5, 6):
        feats[rx] = dict(
            gallery=extract(gallery_raw[rx], 30000 + rx), query=extract(query_raw[rx], 50000 + rx)
        )
    feats[6]["unknown"] = extract(unknown_raw, 60000 + 6)
    print("features extracted", flush=True)

    scores = {name: {} for name in NAMES}
    for name in NAMES:
        for rx in (5, 6):
            g = feats[rx]["gallery"][name].reshape(2, 5, -1)
            if name == NAMES[2]:
                h = tensor(feats[rx]["gallery"][name]).float()
                perturb = aug.draw(200, torch.Generator(device=DEV).manual_seed(SEED + rx))
                synth = F.normalize(h[:, None] + perturb.reshape(10, 20, 52) * iq["std"], dim=-1)
                g = torch.cat([h[:, None], synth], dim=1).reshape(2, 105, 52).cpu().double().numpy()
            for split in ("query", "unknown"):
                if split == "unknown" and rx == 5:
                    continue
                q = feats[rx][split][name]
                gallery_t = torch.as_tensor(g, device=DEV, dtype=torch.float32)
                q_t = torch.as_tensor(q, device=DEV, dtype=torch.float32)
                matrix = match2(gallery_t, q_t)[METRIC[name]]
                scores[name][(rx, split, "own")] = record(
                    matrix, torch.as_tensor(ids, device=DEV), torch.isfinite(matrix).all(1)
                )
    print("scores computed", flush=True)

    result = []
    for name in NAMES:
        for rx in (5, 6):
            for split, items in (
                ("query", [v for v in rows if v["rx"] == rx]),
                ("unknown", unknown if rx == 6 else []),
            ):
                if not items:
                    continue
                pred = scores[name][rx, split, "own"]
                for i, item in enumerate(items):
                    result.append(
                        dict(
                            method=name,
                            id=item["id"],
                            rx=rx,
                            tx=item["tx"],
                            valid=bool(pred["valid"][i]),
                            winner=int(pred["winner"][i]),
                            score=float(pred["score"][i]),
                        )
                    )
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
