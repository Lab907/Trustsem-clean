"""Single-frame Wi-Fi verification. Select the representation without J4/J5 transmissions."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import external_rf_verification as external
from site_metric import whiteners

prior = external.prior
OUT = Path(__file__).with_name("held_j4_pilot_match_results")
ACTIVE = np.r_[np.arange(-26, 0), np.arange(1, 27)]
PILOT = np.fft.fft(prior.cap.public_ltf())
VIEWS = {
    "mirror": ("mirror",), "guard": ("guard",), "shape": ("shape",),
    "repeat": ("repeat",), "distortion": ("mirror", "guard"),
    "shape_distortion": ("shape", "mirror", "guard"),
    "all": ("shape", "mirror", "guard", "repeat"),
}


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def realimag(x):
    return np.column_stack((x.real, x.imag))


def extract(frames):
    # The arbitrary phase and linear timing slope are nuisances, not identity inputs.
    frames = frames.astype(np.complex128)
    phase = np.angle(np.sum(frames[:, 64:] * frames[:, :64].conj(), axis=1))
    corrected = frames * np.exp(-1j * phase[:, None] * np.arange(128) / 64)
    fft = np.fft.fft(corrected.reshape(-1, 2, 64))
    h = fft.mean(1)[:, ACTIVE] / PILOT[ACTIVE]
    slope = np.angle((h[:, 1:] * h[:, :-1].conj())[:, np.diff(ACTIVE) == 1].sum(1))
    bins = np.fft.fftfreq(64) * 64
    fft *= np.exp(-1j * slope[:, None, None] * bins)
    gain = (fft.mean(1)[:, ACTIVE] / PILOT[ACTIVE]).mean(1)
    rms = np.sqrt(np.mean(abs(fft[:, :, ACTIVE])**2, axis=(1, 2)))
    fft *= np.exp(-1j * np.angle(gain))[:, None, None] / rms[:, None, None]
    mean = fft.mean(1)
    h = mean[:, ACTIVE] / np.sign(PILOT[ACTIVE].real)
    signs = np.sign((PILOT[-ACTIVE].conj() / PILOT[ACTIVE]).real)
    leakage = []
    # Fit local smooth channel plus the known mirrored-pilot pattern.
    for width, starts in [(13, (0, 6, 13, 26, 32, 39)), (26, (0, 26))]:
        t = np.linspace(-1, 1, width)
        for start in starts:
            s = signs[start:start+width]
            design = np.column_stack((np.ones(width), t, t*t, s, s*t))
            terms = h[:, start:start+width] @ np.linalg.pinv(design).T
            direct, mirror = terms[:, 0], terms[:, 3]
            leakage.append(mirror * direct.conj() / (abs(direct)**2 + .04))
    # Empty tones carry observed residual energy, which can include channel and receiver effects.
    guard = mean[:, [0, *range(27, 38)]]
    diff = ((fft[:, 1] - fft[:, 0]) / 2)[:, ACTIVE]
    repeat = np.column_stack((phase, np.log(np.maximum(
        np.mean(abs(diff.reshape(-1, 4, 13))**2, axis=2), 1e-10))))
    h4 = h.reshape(-1, 13, 4).mean(2)
    out = dict(mirror=realimag(np.column_stack(leakage)), shape=realimag(h4),
               guard=np.log(np.maximum(abs(guard), 1e-5)), repeat=repeat)
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def distances(bank, queries, whiten):
    result = {}
    for name, matrix in whiten.items():
        ref, q = bank[name] @ matrix, queries[name] @ matrix
        center = np.median(ref, axis=0)
        # Shrink the five-sample local scale toward the historical within-link scale.
        scatter = (1.4826 * np.median(abs(ref - center), axis=0))**2
        d = (q - center)**2 / (.4 + .6 * scatter)
        result[name] = np.log1p(d).mean(1)
    return result


def pooled(table, view):
    return np.mean([table[k] for k in VIEWS[view]], axis=0)


def calibration(scores):
    return float(np.sort(scores)[::-1][len(scores)//50])


def develop(streams):
    devices = (1, 2, 3)
    def sample(rx, tx, span, n):
        return extract(streams.sample(rx, tx, span, n))
    training = [sample(rx, tx, (.02, .53), 512) for rx in devices for tx in devices if rx != tx]
    whiten = whiteners(training)
    panels = []
    for rx in devices:
        a, b = (t for t in devices if t != rx)
        for tx, imp in ((a, b), (b, a)):
            bank = sample(rx, tx, (.55, .60), 5)
            chunks = [(tx, (.62, .74), 128), (imp, (.62, .74), 128),
                      (tx, (.77, .97), 192), (imp, (.77, .97), 192)]
            panels.append([distances(bank, sample(rx, t, span, n), whiten) for t, span, n in chunks])
    # Each pseudo-task represents one registered device and its same-RX impostor.
    # Learn the optional genuine-distance cap on OTHER receivers in cross-validation.
    trials = []
    for view in VIEWS:
        for quantile in (.90, .98, 1.0):
            readings = [[pooled(part, view) for part in panel] for panel in panels]
            def max_distance(refs):
                if quantile == 1:
                    return None
                return float(np.quantile(np.concatenate([a[0] for a in refs]), quantile))
            rates = []
            for i, (_, impostor, good, bad) in enumerate(readings):
                cap = max_distance([p for j, p in enumerate(readings) if i//2 != j//2])
                cut = calibration(-impostor)
                if cap is not None:
                    cut = max(cut, -cap)
                rates.append((float(np.mean(-good > cut)), float(np.mean(-bad > cut))))
            tar, far = np.array(rates).T
            trials.append(dict(view=view, quantile=quantile, cap=max_distance(readings), rates=rates,
                               worst_far=float(far.max()), worst_tar=float(tar.min()), mean_tar=float(tar.mean())))
    def rank(t):
        return (-max(0, t["worst_far"]-.02), t["worst_tar"], t["mean_tar"])
    winner = max(trials, key=rank)
    return whiten, winner, trials


def scores(whiten, gallery, x, view):
    templates = [extract(gallery[i:i+5]) for i in (0, 5)]
    q = extract(x)
    s = -np.column_stack([pooled(distances(t, q, whiten), view) for t in templates])
    return s.max(1), s.argmax(1), s[:, 0] != s[:, 1]


def counts(rows):
    tx = np.array([r["tx"] for r in rows])
    win = np.array([r["winner"] for r in rows])
    acc = np.array([r["accepted"] for r in rows], dtype=bool)
    score = np.array([r["score"] for r in rows])
    valid = np.array([r["unique"] for r in rows])
    out = {}
    for t in np.unique(tx):
        ix = tx == t
        out[int(t)] = dict(n=int(ix.sum()), winner_J2=int((ix & (win == 2)).sum()),
                           as_J1=int((ix & acc & (win == 1)).sum()), as_J2=int((ix & acc & (win == 2)).sum()))
    # A ranking diagnostic only. This cut must never be taken back into deployment.
    assert np.isfinite(score).all()
    threshold = prior.cut((score, win, valid), tx == 4)
    same_risk = valid if threshold is None else valid & (score > threshold)
    out["retrospective_at_2pct_J4"] = dict(J4_false=int((same_risk & (tx == 4)).sum()),
        J1_correct=int((same_risk & (tx == 1) & (win == 1)).sum()),
        J2_correct=int((same_risk & (tx == 2) & (win == 2)).sum()))
    return out


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    baseline = prior.cap.read_json(external.OUT / "frozen.json")
    fold = baseline["folds"]["4"]
    assert fold["training_tx_and_rx"] == [1, 2, 3]
    assert prior.cap.sha(prior.paired.LEDGER) == baseline["ledger_sha256"]
    assert prior.cap.sha(prior.paired.transfer.ARCHIVE) == baseline["archive_sha256"]
    states = {}
    for name, rec in fold["models"].items():
        path = external.OUT / rec["file"]
        assert prior.cap.sha(path) == rec["sha256"]
        states[name] = torch.load(path, weights_only=True)
    ledger = {(int(r["rx_id"][1:]), int(r["tx_id"][1:]), r["source_position_1based"], r["round"]): r
              for r in prior.paired.load_rows(prior.paired.LEDGER)}
    meta = prior.read_target_meta()
    with ZipFile(prior.paired.transfer.ARCHIVE) as archive:
        streams = prior.Streams(archive)
        whiten, selected, trials = develop(streams)
        np.savez(OUT / "historical_whiteners.npz", **whiten)
        plan = dict(train_tx_rx=[1,2,3], held_unknown=[4,5], archive=baseline["archive_sha256"],
                    ledger=baseline["ledger_sha256"], white_sha256=prior.cap.sha(OUT / "historical_whiteners.npz"),
                    selected=selected, development=trials, sites={})
        galleries = {}
        methods = ["selected", *states, *VIEWS]
        def predict(name, gallery, frames):
            if name in states:
                return external.predict(name, states[name], gallery, frames)
            return scores(whiten, gallery, frames, selected["view"] if name == "selected" else name)
        for rx in (5, 6):
            gallery, manifest = prior.previous.registration(ledger, streams, rx, "spread")
            galleries[rx] = gallery
            local = [r for r in meta[rx] if r["role"] == "local" and r["tx"] == 3]
            assert len(local) == 60 and max(r["source"] for r in local) <= 20
            site = dict(gallery=manifest, calibration=[r["block"] for r in local], cuts={})
            plan["sites"][rx] = site
            frames = prior.material(streams, local)
            for name in methods:
                s, _, valid = predict(name, gallery, frames)
                cut = prior.cut((s, None, valid), np.ones(len(s), bool))
                assert cut is not None
                if name == "selected" and selected["cap"] is not None:
                    cut = max(cut, -selected["cap"])
                accepted = int((valid & (s > cut)).sum())
                assert accepted <= 1
                site["cuts"][name] = dict(cut=cut, calibration_false=accepted)
        write("frozen.json", plan)
        lock = prior.cap.read_json(OUT / "frozen.json")
        results, events = {}, []
        for rx in (5, 6):
            site = lock["sites"][str(rx)]
            rows = [r for r in meta[rx] if r["role"] in ("test","extra_unknown") and r["tx"] in (1,2,3,4,5)]
            assert min(r["source"] for r in rows) > 20
            assert len({(r["tx"],r["block"]) for r in rows}) == len(rows)
            excluded = {(r["tx"], r["block"]) for r in site["gallery"]} | {(3,k) for k in site["calibration"]}
            assert all((r["tx"],r["block"]) not in excluded for r in rows)
            x = prior.material(streams, rows)
            results[rx] = {}
            for name in methods:
                s, w, valid = predict(name, galleries[rx], x)
                cut = site["cuts"][name]["cut"]
                decisions = [dict(rx=rx, tx=r["tx"], id=r["id"], block=r["block"], method=name,
                                  winner=int(i)+1, score=float(v), unique=bool(ok), accepted=bool(ok and v>cut))
                             for r, v, i, ok in zip(rows, s, w, valid)]
                results[rx][name] = counts(decisions)
                events.extend(decisions)
        with (OUT / "events.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)
        write("results.json", dict(frozen_sha256=prior.cap.sha(OUT / "frozen.json"), sites=results))
        print("Development selection", selected)
        for rx, table in results.items():
            for name in ("gabor", "ratio_triplet", "selected"):
                print(rx, name, table[name])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
