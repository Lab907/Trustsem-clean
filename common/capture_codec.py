from unittest.mock import patch
from common import config as c


def load_capture_codec(mm):
    original = mm.m.read_json

    def profile(path):
        data = original(path)
        if path.name == "20260919-215256-semantic-decoder.json":
            data["profiles"]["rgb"]["checkpoint"] = str(
                c.ENGINE / "capture_codec/model/full_rgb_snr20_awgn.pth"
            )
        return data

    with patch.object(mm.m, "read_json", profile):
        return mm.load_codec()
