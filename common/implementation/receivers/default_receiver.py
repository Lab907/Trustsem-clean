"""Load the selected 512-real receiver or an explicitly archived version."""
import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0,str(HERE))
LOCK = HERE / "compact_inputs/release.json"


def verify_files(root, files):
    for name, expected in files.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen file has changed: {path}")


def _version():
    version = os.environ.get("TRUSTSEM_3017_RECEIVER_VERSION","current")
    if version not in ("current","7p9","loss_weights","presteps","3017","v1"):
        raise ValueError("Expected current, 7p9, loss_weights, presteps, 3017 or v1")
    return version


def load_step_baseline(training_seed):
    """Load the original 750/800/108 weights and the selected inference bands."""
    from compact_inputs.factory import BAND_LOCK, RELEASE, load_compact, verify, verify_receiver_file
    receiver = load_compact(training_seed)
    choice = json.loads(BAND_LOCK.read_text(encoding="utf8"))
    for name, revision in choice["runtime_source_transitions"].items():
        verify_receiver_file(HERE/name, revision["active"])
    verify(RELEASE, choice["compact_release_sha256"])
    winner = HERE / choice["winner_file"]
    verify(winner, choice["winner_sha256"])
    result = json.loads(winner.read_text(encoding="utf8"))
    targets = [result["semantic"], result["rf"]]
    bands = copy.deepcopy(receiver.inference_bands)
    if (bands.stable != choice["reference_bands"] or
            targets != [choice["semantic_bands"], choice["rf_bands"]]):
        raise ValueError("Inference bands differ from the selected configuration")
    bands.pick = targets
    receiver._inference_bands = bands
    return receiver


def load_loss_baseline(training_seed):
    from loss_weights.release import apply_selected
    return apply_selected(load_step_baseline(training_seed), training_seed)


def load_default(training_seed):
    from compact_inputs.factory import load_compact, original
    version = _version()
    if version == "current":
        from snr_operating_point.release_8db import load_selected
        return load_selected(training_seed)
    if version == "7p9":
        from snr_operating_point.pilot_review import load_reviewed
        return load_reviewed(training_seed)
    if version == "loss_weights":
        return load_loss_baseline(training_seed)
    if version == "v1":
        return original(training_seed)
    if version == "3017":
        return load_compact(training_seed)
    return load_step_baseline(training_seed)


def check(replay=False):
    from compact_inputs.factory import FULL_LOCK
    if _version() == "current":
        from snr_operating_point.release_8db import check_selected
        check_selected(replay)
        return
    if _version() == "7p9":
        from snr_operating_point.verify_selected import check_selected
        check_selected(replay)
        return
    archived = _version() == "v1"
    version_one = json.loads(FULL_LOCK.read_text(encoding="utf8"))
    if archived:
        verify_files(HERE,version_one["evidence_files"])
    else:
        record = json.loads((LOCK.parent/"results/verification.json").read_text(encoding="utf8"))
        verify_files(LOCK.parent/"results",record["packet_files"])
    if replay and _version() == "loss_weights":
        from loss_weights.verify import verify as verify_weights
        verify_weights()
        return
    receivers = {seed:load_default(seed) for seed in version_one["training_seeds"]}
    if replay and _version() == "presteps":
        from global_fixed_weights.replay_default import replay as replay_selected
        replay_selected(receivers, stage="confirmation", first_only=True)
    elif replay:
        from compact_inputs.verify import replay as replay_batch
        replay_batch(receivers,archived)
    print("Verified receiver version",_version(),"and both training seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",action="store_true",help="Replay the selected version on saved receiver packets for both seeds")
    parser.add_argument("--archived",action="store_true",help="Use the eight-input archived receiver")
    options = parser.parse_args()
    if options.archived:
        os.environ["TRUSTSEM_3017_RECEIVER_VERSION"] = "v1"
    check(options.replay)
