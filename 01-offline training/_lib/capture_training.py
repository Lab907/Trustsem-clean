"""Train capture image adapters using the paper training partitions and initialization."""
import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as c
from common.runtime import extended, prepare


def baselines(out, smoke):
    journal = extended(c.RESEARCH / "journal_baselines/journal_single_task")
    sys.path.insert(0, str(journal))
    import capture_table5 as cap

    torch.manual_seed(cap.SEED)
    np.random.seed(cap.SEED)
    folder = c.DATA / "capture_inputs"
    rows = json.loads((folder / "rounds.json").read_text(encoding="utf8"))
    load = lambda path: torch.load(path, map_location=cap.DEV, weights_only=True)
    models, _, pscale = cap.load_models()
    gm = cap.frozen(cap.Models(), load(journal / "semantic_guidance/weights.pt"))
    w = load(journal / "iq_weights.pt")
    identity = cap.frozen(cap.ComplexInputID(), w["identity"])
    augment = cap.frozen(cap.EnvelopeDDPM(), w["aug"])
    cap.radio_scores(folder, rows, gm, models, pscale, identity, augment, w)
    with (c.CHECKPOINTS / "wifi-decoder.pt").open("rb") as stream:
        codec = torch.jit.load(stream, map_location=cap.DEV).eval()
    for parameter in codec.parameters():
        parameter.requires_grad_(False)
    with patch.object(cap, "STEPS", 1 if smoke else cap.STEPS):
        nets = cap.fit_images(folder, codec, identity)
    if not smoke:
        torch.save(
            {k: v.state_dict() for k, v in zip(c.MODELS, nets)}, out / "capture_image_adapters.pt"
        )


def trust(out, smoke):
    import measured_missing as mm
    from common.capture_codec import load_capture_codec

    torch.manual_seed(mm.SEED)
    codec, bank_dir = load_capture_codec(mm)
    bank = np.load(bank_dir / "selected_rgb_uint8.npy", mmap_mode="r")
    with (bank_dir / "images_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    with (c.INPUT / "capture-reference.csv").open(encoding="utf-8-sig", newline="") as f:
        excluded = {int(r["source_index"]) for r in csv.DictReader(f)}
    clean, indices = mm.training_latents(codec, bank, manifest, excluded)
    with patch.object(mm, "OUT", out), patch.object(mm, "STEPS", 1 if smoke else mm.STEPS):
        mm.train_prior(clean, indices)


if __name__ == "__main__":
    prepare(capture=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        (trust if sys.argv[1] == "trust" else baselines)(Path(sys.argv[2]), "--smoke" in sys.argv)
