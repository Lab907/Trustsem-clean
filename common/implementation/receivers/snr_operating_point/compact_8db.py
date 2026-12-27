"""Reproduce the compact 8 dB reference used by the measured-data and paired studies."""
import json
from pathlib import Path

from compact_inputs.factory import verify
from . import pilot_review

LOCK = Path(__file__).with_name("compact_8db.lock.json")


def read_spec():
    return json.loads(LOCK.read_text(encoding="utf8"))


def load_selected(training_seed):
    spec = read_spec()
    verify(Path(__file__), spec["loader_sha256"])
    verify(pilot_review.LOCK, spec["calibration_lock_sha256"])
    receiver = pilot_review.load_reviewed(training_seed)
    if receiver.snr_db != spec["calibration_snr_db"]:
        raise ValueError("Unexpected calibration stratum for the archived receiver")
    cut = receiver.thresholds[receiver.snr_db]
    receiver.snr_db = spec["snr_db"]
    receiver.thresholds = {receiver.snr_db: cut}
    return receiver
