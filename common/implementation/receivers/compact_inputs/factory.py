"""Load the frozen source model, or its compact successor."""
import hashlib
import json
from pathlib import Path

import torch

from projected_rf_diffusion import CalibratedProjectedReceiver
from projected_rf_diffusion.receiver import f
from .model import CompactGenerator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FULL_LOCK = ROOT / "dual_branch.lock.json"
RELEASE = HERE / "release.json"
BAND_LOCK = ROOT / "inference_bands.lock.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Hash mismatch for {path}")


def verify_receiver_file(path, expected):
    """Follow the pinned source revisions from the compact, band and training releases."""
    actual = sha(path)
    if actual == expected:
        return
    lock = json.loads(BAND_LOCK.read_text(encoding="utf8"))
    name = path.relative_to(ROOT).as_posix()
    transition = lock["runtime_source_transitions"].get(name)
    if transition and expected in (transition["archived"], transition["active"]):
        if actual == transition["active"]:
            return
        current = json.loads((ROOT/"snr_operating_point/selected_8db.lock.json").read_text(encoding="utf8"))
        if current["runtime_source_transitions"].get(name) == {"previous": transition["active"], "active": actual}:
            return
        training = json.loads((ROOT/"training_steps/steps.lock.json").read_text(encoding="utf8"))
        trained = training["runtime_source_transitions"].get(name, {})
        if trained.get("previous") == transition["active"]:
            if trained["active"] == actual:
                return
            selection = json.loads((ROOT/"snr_operating_point/selected.lock.json").read_text(encoding="utf8"))
            selected = selection["runtime_source_transitions"].get(name, {})
            if selected.get("previous") == trained["active"]:
                if selected["active"] == actual:
                    return
                if current["runtime_source_transitions"].get(name) == {"previous": selected["active"], "active": actual}:
                    return
    raise ValueError(f"Unrecognized receiver source revision for {path}")


def original(seed, receiver_type=CalibratedProjectedReceiver):
    cfg = json.loads(FULL_LOCK.read_text(encoding="utf8"))
    if seed not in cfg["training_seeds"]:
        raise ValueError(f"Unsupported training seed {seed}")
    for rel,expected in cfg["receiver_files"].items():
        path = HERE/"default_receiver_v1.source" if rel=="default_receiver.py" else ROOT/rel
        verify_receiver_file(path,expected)
    for rel,expected in cfg["physical_files"].items():
        if rel == "physical_route/receiver.py":
            current = json.loads((ROOT/"snr_operating_point/selected_8db.lock.json").read_text(encoding="utf8"))
            revision = current["physical_source_transition"]
            if revision["previous"] == expected and sha(f.common.ROOT/rel) == revision["active"]:
                continue
        verify(f.common.ROOT/rel,expected)
    net = receiver_type(seed)
    thresholds = {int(k):v for k,v in cfg["rf_thresholds"][str(seed)].items()}
    if (net.thresholds!=thresholds or net.corrections!=16 or net.candidates!=2 or not net.model.hide_time
            or f.BANDS.pick!=[cfg["semantic_bands"],cfg["rf_bands"]] or f.BANDS.stable!=cfg["reference_bands"]):
        raise ValueError("The archived receiver differs from its lock")
    return net


def load_compact(seed, receiver_type=CalibratedProjectedReceiver):
    release = json.loads(RELEASE.read_text(encoding="utf8"))
    for rel,expected in release["files"].items():
        verify_receiver_file(ROOT/rel,expected)
    net = original(seed, receiver_type)
    net.model = CompactGenerator(net.model,release["keep_channel"])
    if release["updates"]:
        path = HERE/"results"/f'{release["arm"]}_{seed}.pt'
        net.model.load_state_dict(torch.load(path,map_location=net.model.scale.device,weights_only=True))
    net.model.eval().requires_grad_(False)
    return net
