"""Five-shot, single-frame complex spectral template verification on recorded Wi-Fi preambles."""
import csv
import json
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d

import evaluate as cap
from measured_review import ARCHIVE
from paired_symbol_verifier import measure, threshold

OUT = Path(__file__).with_name("spectral_template_results")
K = np.r_[np.arange(-26, 0), np.arange(1, 27)]
P = np.fft.fft(cap.public_ltf())[K]
PROFILES = {
    "normalized": [("complex",), ("envelope",), ("detail",), ("complex", "detail"),
                   ("envelope", "detail"), ("complex", "imbalance"), ("complex", "envelope", "detail")],
    "link_quality": [("complex", "quality"), ("detail", "quality"), ("envelope", "quality"),
                     ("complex", "detail", "quality")],
    "link_power": [("complex", "level"), ("detail", "level"), ("complex", "quality", "level")],
}


def save(file, data):
    path = OUT / file
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def vectors(x):
    return np.column_stack((x.real, x.imag))


def features(frames):
    x = frames.astype(np.complex128).reshape(-1, 2, 64)
    lag_phase = np.angle((x[:, 1] * x[:, 0].conj()).sum(1))
    rot = np.exp(-1j * lag_phase[:, None] * np.arange(128) / 64)
    h = np.fft.fft(x * rot.reshape(-1, 2, 64))[:, :, K] / P
    avg = h.mean(1)
    adj = avg[:, 1:] * avg[:, :-1].conj()
    slope = np.angle(adj[:, np.diff(K) == 1].sum(1))
    corrected = avg * np.exp(-1j * slope[:, None] * K)
    gain = np.sqrt(np.mean(abs(corrected)**2, axis=1)).clip(1e-12)
    corrected /= gain[:, None]
    corrected *= np.exp(-1j * np.angle(corrected.mean(1, keepdims=True)))
    smooth = gaussian_filter1d(corrected.real, 3., axis=1) + 1j * gaussian_filter1d(corrected.imag, 3., axis=1)
    fine = (corrected - smooth) * smooth.conj() / (abs(smooth)**2 + .04)
    logamp = np.log(np.maximum(abs(corrected), .03))
    noise = np.mean(abs(h[:, 1] - h[:, 0])**2, axis=1) / 4
    ratio = np.log(np.maximum(noise / gain**2, 1e-10))
    iq = x.reshape(-1, 128)
    energy = np.mean(abs(iq)**2, axis=1)
    # Normalized moment magnitudes remove arbitrary packet phase.
    moment = np.column_stack((abs(np.mean(iq**2, 1)) / energy,
                              abs(np.mean(iq**3, 1)) / energy**1.5,
                              np.mean(abs(iq)**4, 1) / energy**2))
    return {"complex": vectors(corrected), "envelope": logamp, "detail": vectors(fine),
            "imbalance": moment, "quality": ratio[:, None], "level": np.log(energy[:, None])}


class Samples:
    def __init__(self, archive):
        self.archive = archive
        self.files = {}
        self.ready = {}

    def read(self, rx, tx, interval, n):
        key = (rx, tx, tuple(interval), n)
        if key not in self.ready:
            if (rx, tx) not in self.files:
                name = f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"
                self.files[rx, tx] = np.frombuffer(self.archive.read(name), "<c8").reshape(-1, 128)
            frames = self.files[rx, tx]
            indices = cap.positions(len(frames), interval, n)
            self.ready[key] = features(frames[indices]), indices
        return self.ready[key]


def learn_whitening(ds):
    # Within-link variability includes changes across historical time intervals.
    values = {}
    for rx, tx in product((3, 4), (1, 2)):
        blocks = [ds.read(rx, tx, span, 256)[0] for span in ((.13, .22), (.78, .96))]
        for key in blocks[0]:
            x = np.concatenate([b[key] for b in blocks])
            values.setdefault(key, []).append(x - np.median(x, axis=0))
    transforms = {}
    for key, groups in values.items():
        x = np.concatenate(groups)
        scale = np.maximum(np.median(abs(x), axis=0) * 1.4826, 1e-6)
        x = np.clip(x / scale, -4, 4)
        var, axes = np.linalg.eigh(x.T @ x / len(x))
        transforms[key] = (axes / np.sqrt(.85 * var.clip(0) + .15)) / scale[:, None]
    return transforms


def predictive_distances(bank, query):
    # Subtract the bank center, whiten three reproducible sources of variability:
    # historical within-link covariance, local total spread, local low-rank drift.
    center = bank.mean(0)
    delta = bank - center
    _, singular, axes = np.linalg.svd(delta, full_matrices=False)
    d = query - center
    local_var = (delta**2).sum() / ((len(bank)-1) * bank.shape[1])
    floor = .25 + .75 * local_var
    lam = singular**2 / (len(bank)-1)
    projected = d @ axes.T
    full = np.sum(d**2, axis=1)
    orth = np.maximum(full - (projected**2 * (lam / (lam + floor))).sum(1), 0)
    return orth / (floor * bank.shape[1])


def distances(bank, query):
    d = predictive_distances(bank, query)
    # Calibrate each template's predictive distance using its four-against-one
    # reference matches. Regularize the scale when five frames happen to be alike.
    leave_out = [predictive_distances(np.delete(bank, j, axis=0), bank[j:j+1])[0] for j in range(len(bank))]
    scale = .5 + .5 * np.median(leave_out)
    return np.log(np.maximum(d / scale, 1e-8))


def panel(ds, transform, receivers, roster, unknown, support, query):
    values = {key: [] for key in transform}
    meta = []
    for rx in receivers:
        anchors = [ds.read(rx, tx, support, 5) for tx in roster]
        queries = []
        for tx in list(roster) + unknown[rx]:
            row, idx = ds.read(rx, tx, query, 256)
            label = roster.index(tx) if tx in roster else -1
            if label >= 0:
                assert not np.intersect1d(anchors[label][1], idx).size
            queries.append(row)
            meta.extend((rx, tx, int(i), label) for i in idx)
        for key, mat in transform.items():
            q = np.concatenate([r[key] for r in queries]) @ mat
            values[key].append(np.column_stack([distances(a[key] @ mat, q) for a, _ in anchors]))
    return {k: np.concatenate(v) for k, v in values.items()}, np.array(meta)


def predict(data, view, mix):
    d = np.mean([data[v] for v in view], axis=0)
    best = d.min(1)
    gap = d.max(1) - best
    return -(1-mix) * best + mix * gap, np.where(gap > 0, d.argmin(1), -2)


def fit_rule(dev, cal, views):
    choices = []
    for view, mix in product(views, (0., .25, .5, .75, 1.)):
        predictions = [(predict(d, view, mix), y) for d, y in dev]
        cut = max(threshold(pr[0], y, .02) for pr, y in predictions)
        counts = [v["tar"] for pr,y in predictions for v in measure(pr,y,cut)["by_rx"].values()]
        choices.append(((min(counts), sum(counts)), view, mix))
    _, view, mix = max(choices, key=lambda x:x[0])
    pred = [(predict(d, view, mix), y) for d, y in cal]
    cut = max(threshold(pr[0], y, .02) for pr, y in pred)
    return dict(view=view, mix=mix, cut=cut, calibration=[measure(pr,y,cut) for pr,y in pred])


def main():
    p = cap.PLAN
    OUT.mkdir(exist_ok=True)
    assert cap.sha(ARCHIVE) == p["archive_sha256"]
    panels = cap.read_json(cap.HERE / "paired_symbol_results/frozen.json")["panels"]
    panels += [["new_roster", [2,5], [1,4], {"2":[3,5], "5":[2,3]}, [.76,.97]]]
    with ZipFile(ARCHIVE) as archive:
        ds = Samples(archive)
        transform = learn_whitening(ds)
        fit_support = p["rf_calibration_support_fraction"]
        def historical(q):
            return [panel(ds, transform, [3,4], pair,
                          {r: sorted({1,2,5}-set(pair)) for r in (3,4)}, fit_support, q)
                    for pair in combinations((1,2,5),2)]
        dev = historical((.52,.74))
        cal = historical(p["rf_calibration_query_fraction"])
        rules = {}
        for label, views in PROFILES.items():
            for count, variant in ((1, "standard"), (3, "rotated")):
                rules[f"{label}_{variant}"] = fit_rule(dev[:count], cal[:count], views)
        save("frozen.json", dict(rules=rules, panels=panels, enrollment=5, query=1,
             archive_sha256=p["archive_sha256"], calibration_target=.02,
             primary="normalized_standard", stress="normalized_rotated"))
        summary = {}
        with (OUT / "events.csv").open("w", newline="", encoding="utf8") as f:
            wr = csv.writer(f)
            wr.writerow(("panel","method","rx","tx","block","winner","score","accepted"))
            for name, receivers, roster, unknown, q in panels:
                d, y = panel(ds, transform, receivers, roster, {int(k):v for k,v in unknown.items()},
                             p["rf_evaluation_support_fraction"], q)
                summary[name] = {}
                for label, spec in rules.items():
                    pr = predict(d, spec["view"], spec["mix"])
                    summary[name][label] = measure(pr, y, spec["cut"])
                    for (rx,tx,i,_), s, w in zip(y, *pr):
                        wr.writerow((name,label,rx,tx,i,roster[w] if w >= 0 else 0,s,bool(s>spec["cut"] and w>=0)))
                print(name, {k:(v["total"]["tar"],v["total"]["far"]) for k,v in summary[name].items()},flush=True)
        save("results.json", summary)


if __name__ == "__main__":
    main()
