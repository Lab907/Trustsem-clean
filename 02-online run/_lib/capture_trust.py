import csv
import copy
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.signal import resample
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as c
from common.runtime import prepare, extended

prepare(capture=True)
REAL = extended(c.RESEARCH / "real_capture_compatibility")
import four_arm_local_match as m
from unittest.mock import patch


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def measured_rf():
    cap, prior = m.cap, m.prior
    lock = cap.read_json(m.site.OUT / "site_frozen.json")
    assert cap.sha(m.site.OUT / "site_whiteners.npz") == lock["white_sha256"]
    with np.load(m.site.OUT / "site_whiteners.npz") as f:
        white = dict(f)
    meta = prior.read_target_meta()
    down = m.tensor(resample(np.eye(256, dtype=complex), 64, axis=1))
    old_rf = {
        r["id"]: r
        for r in read_csv(REAL / "four_arm_local_match_results/events.csv")
        if r["arm"] == "full" and r["seed"] == str(c.TRAIN_SEED)
    }
    final = []
    with ZipFile(prior.paired.transfer.ARCHIVE) as archive:
        stream, coarse = prior.Streams(archive), m.replay.RoundImages(archive)
        for rx in (5, 6):
            cfg = lock["sites"][str(rx)]
            gal = prior.material(stream, cfg["gallery"])
            bg = [
                r
                for r in meta[rx]
                if r["role"] == "local" and r["tx"] == 3 and r["block"] in cfg["fit_j3"]
            ]
            assert len(bg) == 28
            matcher = m.LocalMatcher(gal, prior.material(stream, bg), cfg["view"], white)
            full = m.replay.MeasuredDiffusion(c.TRAIN_SEED, m.PILOT)
            old_bands = list(full.bands.pick[1])
            full.bands = copy.copy(full.bands)
            full.bands.pick = [list(c.SEMANTIC_BANDS), list(c.RF_BANDS)]
            gal_raw = cap.native_features(
                gal, m.PILOT, prior.base.BASIS, rf_bands=full.bands.pick[1]
            )[0]
            bank = full.receiver.rf(gal_raw).reshape(2, 5, -1)
            support = full.gallery_conditions(gal, gal_raw)

            def review_features(raw):
                return (
                    torch.view_as_real(m.inverse(raw)).flatten(1) @ full.receiver.review_projection
                )

            centers = review_features(gal_raw).reshape(2, 5, -1).mean(1)
            rows = [
                r
                for r in meta[rx]
                if r["role"] in ("test", "extra_unknown") and r["tx"] in (1, 2, 5)
            ]
            for start in range(0, len(rows), 64):
                batch = rows[start : start + 64]
                x = prior.material(stream, batch)
                rgb = coarse.coarse(batch)
                raw, proj, _ = cap.native_features(
                    x, m.PILOT, prior.base.BASIS, rf_bands=full.bands.pick[1]
                )
                wave = m.WaveformUpdate(x, raw, down)

                def rank(c):
                    return matcher.rank(wave(c))

                _, old_proj, _ = cap.native_features(
                    x, m.PILOT, prior.base.BASIS, rf_bands=old_bands
                )
                old_score, old_win, old_unique = matcher.canonical(wave(old_proj).cpu().numpy())
                np.testing.assert_allclose(
                    old_score,
                    [float(old_rf[r["id"]]["score"]) for r in batch],
                    rtol=1e-7,
                    atol=1e-8,
                )
                np.testing.assert_array_equal(
                    old_win + 1, [int(old_rf[r["id"]]["winner"]) for r in batch]
                )
                _, trace = full.receive(
                    x,
                    raw,
                    proj,
                    support,
                    bank,
                    cfg["cuts"]["local"],
                    rank(proj),
                    coarse_rgb=rgb,
                    local_rank=rank,
                    return_coefficients=True,
                )
                kept = trace["coefficients"]
                basis = m.compare_reference(matcher, wave(proj), (rx, start, "projection"))
                candidate = m.compare_reference(matcher, wave(kept), (rx, start, "candidate"))
                same = np.logical_and.reduce([a == b for a, b in zip(basis, candidate)])
                kept[~m.tensor(same)] = proj[~m.tensor(same)]
                score, win, unique = m.compare_reference(
                    matcher, wave(kept), (rx, start, "delivered")
                )
                assert all(np.array_equal(a, b) for a, b in zip(basis, (score, win, unique)))
                review = (review_features(raw) - centers[m.tensor(win)]).square().sum(
                    1
                ) <= full.receiver.review_limit
                for j, r in enumerate(batch):
                    final.append(
                        dict(
                            id=r["id"],
                            rx=rx,
                            tx=r["tx"],
                            valid=bool(unique[j] and review[j].item()),
                            winner=int(win[j] + 1),
                            score=float(score[j]),
                        )
                    )
            print("capture receiver", rx, "rounds", len(rows), flush=True)
    assert len(final) == len(old_rf) == 1816 and len({v["id"] for v in final}) == 1816
    return final


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    original = m.cap.read_json

    def portable_profile(path):
        cfg = original(path)
        if path.name == "20260919-215256-semantic-decoder.json":
            cfg["profiles"]["rgb"]["checkpoint"] = str(
                c.ENGINE / "capture_codec/model/full_rgb_snr20_awgn.pth"
            )
        return cfg

    with threadpool_limits(limits=1), patch.object(m.cap, "read_json", portable_profile):
        write_csv(Path(sys.argv[1]), [dict(method="TrustSem", **r) for r in measured_rf()])
