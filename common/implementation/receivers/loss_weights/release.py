"""Load the three checkpoints and RF calibration belonging to one loss-weight release."""
import hashlib
import json
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent
LOCK=HERE/"weights.lock.json"


def artifact(spec,name):
    record=spec["files"][name]
    path=HERE.parent/record["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
        raise ValueError(f"Changed loss-weight artifact: {path}")
    return path


def apply_selected(receiver,seed):
    spec=json.loads(LOCK.read_text(encoding="utf8"))
    if seed not in spec["training_seeds"] or receiver.inference_bands.pick!=[[0,1,7],[4,5,7]]:
        raise ValueError("Unsupported training seed or wavelet bands for the loss-weight release")
    device=next(receiver.codec.parameters()).device
    for model,name in ((receiver.codec,"codec"),(receiver.rf,"rf"),(receiver.model,f"diffusion_{seed}")):
        model.load_state_dict(torch.load(artifact(spec,name),map_location=device,weights_only=True))
        model.eval().requires_grad_(False)
    cuts=json.loads(artifact(spec,"thresholds").read_text(encoding="utf8"))["thresholds"]
    receiver.thresholds={int(k):v for k,v in cuts.items()}
    return receiver
