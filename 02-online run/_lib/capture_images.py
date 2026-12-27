"""Replay frozen image adapters. Keep the original order of masked diffusion candidates."""
import csv
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as c
from common.runtime import prepare, extended


def baseline(rows):
    prepare(capture=True)
    journal = extended(c.RESEARCH / "journal_baselines/journal_single_task")
    sys.path.insert(0, str(journal))
    import capture_table5 as cap

    load = lambda path: torch.load(path, map_location=cap.DEV, weights_only=True)
    models, _, _ = cap.load_models()
    identity = cap.frozen(cap.ComplexInputID(), load(journal / "iq_weights.pt")["identity"])
    readout = cap.ImageReadout()
    readout.load_state_dict(load(journal / "fingerprint_readout/readout.pt"))
    nets = (cap.CaptureGuo(), cap.commin.Degradation(), cap.CaptureReadout(identity, readout))
    states = load(cap.OUT / "capture_image_adapters.pt")
    for name, net in zip(c.MODELS, nets):
        cap.frozen(net, states[name])
    folder = c.DATA / "capture_inputs"
    with (c.CHECKPOINTS / "wifi-decoder.pt").open("rb") as stream:
        codec = torch.jit.load(stream, map_location=cap.DEV).eval()
    # The image calculation is independent of the per-round RF acceptance flags.
    unused_rf = {m: {r["id"]: {"rf": False} for r in rows} for m in c.MODELS[:-1]}
    return cap.evaluate_images(folder, rows, codec, nets, models, unused_rf)


def trust(rows):
    prepare(capture=True)
    import measured_missing as mm
    from common.capture_codec import load_capture_codec

    codec, bank_dir = load_capture_codec(mm)
    bank = np.load(bank_dir / "selected_rgb_uint8.npy", mmap_mode="r")
    with (c.INPUT / "capture-reference.csv").open(encoding="utf-8-sig", newline="") as stream:
        references = list(csv.DictReader(stream))
    with ZipFile(c.DATA / "wifi/data.zip") as archive:
        examples, _, _ = mm.measured_layouts(archive, references)
    prior = mm.Denoiser().to(mm.m.DEV).eval()
    prior.load_state_dict(
        torch.load(mm.OUT / "measured_mask_denoiser.pt", map_location=mm.m.DEV, weights_only=True)[
            "weights"
        ]
    )
    prior.requires_grad_(False)
    rng = torch.Generator(device=mm.m.DEV).manual_seed(mm.SEED + 1)
    metric = mm.m.lpips_model()
    per_member = {}
    for start in range(0, len(examples), mm.BATCH):
        batch = examples[start : start + mm.BATCH]
        z = torch.from_numpy(np.stack([x[1] for x in batch])).to(mm.m.DEV)
        mask = torch.from_numpy(np.stack([x[2] for x in batch])).to(mm.m.DEV).float()
        with torch.no_grad():
            draws = mm.candidates(prior, codec, z, mask, rng)
        images = torch.stack(
            [mm.observation_refine(codec, x, z, mask, c.GDP_STEPS)[c.GDP_STEPS] for x in draws]
        ).mean(0)
        target = (
            torch.from_numpy(bank[[x[0]["source"] for x in batch]].transpose(0, 3, 1, 2).copy())
            .to(mm.m.DEV)
            .float()
            / 255
        )
        with torch.no_grad():
            q = mm.m.quality(metric, images, target)
        for i, (meta, _, _) in enumerate(batch):
            name = Path(meta["member"]).name
            image, attempt = map(int, re.match(r"(\d+)_round_(\d+)_of_", name).groups())
            key = (
                int(str(meta["rx"]).lstrip("J")),
                int(str(meta["tx"]).lstrip("J")),
                image,
                attempt,
            )
            per_member[key] = {k: float(q[k][i]) for k in ("psnr", "ssim", "lpips")}
    complete = {int(r["source_index"]): r for r in references}
    result = []
    for r in rows:
        image, attempt = map(int, re.search(r"/image-(\d+)/attempt-(\d+)", r["id"]).groups())
        q = (
            per_member[(r["rx"], r["tx"], image, attempt)]
            if r["partial"]
            else complete[r["source"]]
        )
        result.append(
            dict(id=r["id"], method="TrustSem", **{k: q[k] for k in ("psnr", "ssim", "lpips")})
        )
    return result


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    torch.manual_seed(c.TRAIN_SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    np.random.seed(c.TRAIN_SEED)
    rows = json.loads((c.DATA / "capture_inputs/rounds.json").read_text(encoding="utf8"))
    with threadpool_limits(limits=2):
        result = (trust if sys.argv[1] == "trust" else baseline)(rows)
    fields = ("method", "id", "psnr", "ssim", "lpips")
    with Path(sys.argv[2]).open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(result)
