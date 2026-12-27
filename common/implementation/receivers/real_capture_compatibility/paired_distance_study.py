"""Paired, same-gallery distance and open-set analysis of the measured Wi-Fi rounds."""
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist
import torch
from threadpoolctl import threadpool_limits

import wavelet_transfer_trial as transfer
from round_joint import LEDGER
from section4.o2_session.units import WPT_CONFIG
from section4.rf.api import decompose, encode_coefficients


HERE = Path(__file__).resolve().parent
OUT = HERE / "paired_distance_results"
BASE = transfer.base
RISK = .02
ROSTER = (1, 2)
WIDTHS = (1, 3)


def load_rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def indices(row):
    first = {}
    for i, frame in enumerate(row["frame_ids_receive_order"]):
        first.setdefault(frame, i)
        if len(first) == max(WIDTHS):
            break
    assert len(first) == max(WIDTHS)
    return row["rf_block_start"] + np.array(list(first.values()))


def db4(frames):
    coeff, rep = decompose(frames, WPT_CONFIG)
    return encode_coefficients(coeff, rep)


def unit_rms(values):
    # For this linear, orthonormal transform the coefficient-vector norm
    # equals the input waveform norm. Divide by the waveform RMS.
    scale = np.linalg.norm(values, axis=-1, keepdims=True) / np.sqrt(128)
    assert np.all(scale > 0)
    return values / scale


def make_galleries(reader, rx, ledger):
    anchors, review_centers, reference_db4 = [], [], []
    for tx in ROSTER:
        first = ledger[f"J{tx}/J{rx}/image-1/attempt-1"]
        assert first["rf_block_start"] == 0 and first["frame_ids_receive_order"] == list(range(55))
        frames = reader.link(rx, tx)[BASE.FIRST]
        block = transfer.coefficients(reader, frames)
        anchors.append(transfer.embedding(reader, block, ()))
        review_centers.append(block["review"].mean(axis=0))
        reference_db4.append(db4(frames))
    return anchors, np.stack(review_centers), reference_db4


def cosine_distances(query, anchors):
    return np.stack([np.maximum(0, cdist(query, bank, "cosine")).mean(1) for bank in anchors], -1)


def record(rows, method, width, distances, review=None, limit=None):
    assert np.isfinite(distances).all() and distances.shape == (len(rows), 2)
    winner = distances.argmin(axis=1)
    valid = distances[:, 0] != distances[:, 1]
    if review is not None:
        valid &= review[np.arange(len(rows)), winner] <= limit
    returned = []
    for i, r in enumerate(rows):
        out = dict(id=r["attempt_id"], rx=int(r["rx_id"][1:]), tx=int(r["tx_id"][1:]),
                   source=r["source_position_1based"], method=method, query_frames=width,
                   blocks=indices(r)[:width].tolist(), d1=float(distances[i, 0]), d2=float(distances[i, 1]),
                   winner=ROSTER[winner[i]], valid=bool(valid[i]), best=float(distances[i, winner[i]]))
        if review is not None:
            out["review_d2"] = float(review[i, winner[i]])
        returned.append(out)
    return returned


def evaluate_link(reader, rx, tx, rows, gallery, band_sets):
    anchors, review_centers, reference_db4 = gallery
    stream = reader.link(rx, tx)
    starts = np.stack([indices(r) for r in rows])
    assert len(np.unique(starts)) == starts.size
    assert starts.min() >= (55 if tx in ROSTER else 0)
    frames = stream[starts.flatten()]
    blocks = transfer.coefficients(reader, frames)
    n = len(rows)
    review = cdist(blocks["review"], review_centers, "sqeuclidean").reshape(n, 3, 2)
    distances = {}
    for name, bands in band_sets.items():
        embeddings = transfer.embedding(reader, blocks, bands)
        distances[name] = cosine_distances(embeddings, anchors).reshape(n, 3, 2)
    packet = db4(frames).reshape(n, 3, -1)
    results = []
    for width in WIDTHS:
        squared = review[:, :width].mean(axis=1)
        for name, values in distances.items():
            results.extend(record(rows, name, width, values[:, :width].mean(1), squared, reader.limit))
        results.extend(record(rows, "fisher12", width, squared))
        # The coverage study compares Euclidean distances to the nearest support.
        # Here each gallery contains five individual preambles, and each query uses an equal frame budget.
        for name, data, banks in [
            ("paper_db4", packet, reference_db4),
            ("db4_unit_rms", unit_rms(packet), [unit_rms(b) for b in reference_db4]),
        ]:
            q = data[:, :width].mean(1)
            nearest = np.stack([cdist(q, bank).min(axis=1) for bank in banks], axis=1)
            results.extend(record(rows, name, width, nearest))
    return results


def fit_cut(rows):
    unknown = [r for r in rows if r["tx"] not in ROSTER]
    permitted = len(unknown) // 50
    d = sorted(r["best"] for r in unknown if r["valid"])
    # Strictly below this distance meets the budget, including in the presence of ties.
    return float(d[permitted]) if len(d) > permitted else None


def pass_cut(r, cut):
    return r["valid"] and (cut is None or r["best"] < cut)


def performance(rows, cut):
    legal = [r for r in rows if r["tx"] in ROSTER]
    unknown = [r for r in rows if r["tx"] not in ROSTER]
    return dict(distance_cut=cut, legal=len(legal), unknown=len(unknown),
                correct=sum(pass_cut(r, cut) and r["winner"] == r["tx"] for r in legal),
                false_accept=sum(pass_cut(r, cut) for r in unknown))


def geometry(rows):
    legal = [r for r in rows if r["tx"] in ROSTER]
    own = np.array([r[f'd{r["tx"]}'] for r in legal])
    other = np.array([r[f'd{3-r["tx"]}'] for r in legal])
    gap = other - own
    tx = np.array([r["tx"] for r in legal])
    spread = [np.subtract(*np.percentile(own[tx == t], [75, 25])) for t in np.unique(tx)]
    return dict(legal=len(legal), own=float(np.median(own)), other=float(np.median(other)),
                within_tx_iqr=float(np.mean(spread)), paired_gap=float(np.median(gap)),
                wins=int((gap > 0).sum()), ties=int((gap == 0).sum()))


def paired_intervals(cells, rx):
    configurations = [("legacy", 1), ("legacy", 3), ("projection_bands", 1),
                      ("projection_bands", 3), ("paper_db4", 1), ("paper_db4", 3)]
    predictions = []
    for name, width in configurations:
        rows = sorted(cells[rx, name, width], key=lambda r: r["id"])
        predictions.append((np.where([r["valid"] for r in rows], [r["best"] for r in rows], np.inf),
                            np.array([r["tx"] == r["winner"] for r in rows])))
    identifiers = [r["id"] for r in rows]
    assert all(identifiers == sorted(r["id"] for r in cells[(rx,) + key]) for key in configurations)
    known = np.array([r["tx"] in ROSTER for r in rows])
    source = np.array([r["source"] for r in rows])
    groups = [np.flatnonzero(source == s) for s in np.unique(source)]
    rng = np.random.default_rng(20261217)
    deltas = []
    for _ in range(2000):
        index = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        legal, unknown = index[known[index]], index[~known[index]]
        rates = []
        for best, is_correct in predictions:
            k = len(unknown) // 50
            cut = np.partition(best[unknown], k)[k]
            rates.append(np.mean((best[legal] < cut) & is_correct[legal]))
        deltas.append(100 * (np.array(rates) - rates[0]))
    return {f"{name}_{width}": np.percentile(np.array(deltas)[:, j], [2.5, 97.5]).tolist()
            for j, (name, width) in enumerate(configurations)}


def plot_distances(cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 8.4), sharex=True, sharey=True)
    bound = max(max(r["d1"], r["d2"]) for rx in (5, 6) for width in WIDTHS
                for r in cells[rx, "legacy", width] if r["tx"] in ROSTER) * 1.02
    for i, rx in enumerate((5, 6)):
        for j, width in enumerate(WIDTHS):
            ax = axes[i, j]
            rows = [r for r in cells[rx, "legacy", width] if r["tx"] in ROSTER]
            ax.plot([0, bound], [0, bound], color="#626f76", linewidth=1, linestyle="--", zorder=0)
            for tx, color in [(1, "#00766d"), (2, "#b14e17")]:
                points = [r for r in rows if r["tx"] == tx]
                ax.scatter([r[f"d{tx}"] for r in points], [r[f"d{3-tx}"] for r in points],
                           s=10, alpha=.48 if rx == 5 else .24, color=color, label=f"发射机 J{tx}", linewidth=0)
            wins = sum(r["winner"] == r["tx"] for r in rows)
            ax.set_title(f"接收机 J{rx}  ·  {width} 帧查询  ·  判对 {wins}/{len(rows)}", fontsize=11)
            ax.set(xlim=(0, bound), ylim=(0, bound), aspect="equal")
            ax.spines[["top", "right"]].set_visible(False)
        axes[i, 0].set_ylabel("到另一台注册发射机的距离")
    for ax in axes[-1]:
        ax.set_xlabel("到真实发射机的距离")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("原子带 1、2、7 的逐轮身份距离", fontsize=15, y=.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .95), ncol=2, frameon=False)
    fig.text(.5, .015, "每点为一个合法轮次。点在虚线上方，表示真实发射机更近。四图使用相同坐标范围。", ha="center", fontsize=9)
    fig.tight_layout(rect=(.02, .04, .99, .91))
    fig.savefig(OUT / "paired_distances.png", dpi=190)
    plt.close(fig)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    old = {r["id"]: r for r in load_rows(HERE / "round_joint_results/events.jsonl")}
    ledger = {r["attempt_id"]: r for r in load_rows(LEDGER)}
    history = [r for r in ledger.values() if r["rx_id"] == "J4" and r["tx_id"] == "J5"]
    flags = BASE.cap.read_json(transfer.OUT / "frozen.json")
    band_sets = {k: tuple(flags["policies"][k]["config"]["bands"]) for k in ("legacy", "projection_bands")}
    assert BASE.cap.sha(transfer.ARCHIVE) == flags["archive_sha256"]
    assert BASE.cap.sha(BASE.cap.LAB / "results/receivers.pt") == BASE.cap.LOCK["physical_files"]["results/receivers.pt"]
    grouped = defaultdict(list)
    for r in [*history, *(ledger[i] for i in old)]:
        assert r["alignment_status"] == "assumed_user_branch_and_receive_order"
        grouped[int(r["rx_id"][1:]), int(r["tx_id"][1:])].append(r)
    results = []
    with ZipFile(transfer.ARCHIVE) as archive:
        reader = BASE.Capture(archive)
        for rx in (4, 5, 6):
            gallery = make_galleries(reader, rx, ledger)
            for (receiver, tx), rows in grouped.items():
                if rx == receiver:
                    results.extend(evaluate_link(reader, rx, tx, rows, gallery, band_sets))
            print("Scored receiver", rx, flush=True)

    cells = defaultdict(list)
    for r in results:
        cells[r["rx"], r["method"], r["query_frames"]].append(r)
    audit = []
    for rx in (5, 6):
        for r in cells[rx, "legacy", 1]:
            earlier = old[r["id"]]
            assert r["winner"] == earlier["winner"] and pass_cut(r, -reader.cut) == earlier["accepted"]
            audit.append((abs(r["best"] + earlier["score"]), abs(r["review_d2"] - earlier["distance_squared"])))
    assert len(audit) == len(old)
    max_diff = np.max(audit, axis=0)
    assert max_diff[0] < 3e-6 and max_diff[1] < .002
    summaries = []
    for (rx, name, width), rows in cells.items():
        if rx == 4:
            continue
        local_cut = fit_cut(rows)
        calibration = cells[4, name, width]
        frozen_cut = fit_cut(calibration)
        output = dict(rx=rx, method=name, query_frames=width, geometry=geometry(rows),
                      per_transmitter={str(t): geometry([r for r in rows if r["tx"] == t]) for t in ROSTER},
                      same_risk=performance(rows, local_cut), frozen=performance(rows, frozen_cut),
                      calibration=performance(calibration, frozen_cut))
        for r in rows:
            r["same_risk_accept"] = pass_cut(r, local_cut)
            r["frozen_accept"] = pass_cut(r, frozen_cut)
        output["by_tx"] = {}
        for tx in (1, 2, 3, 4):
            group = [r for r in rows if r["tx"] == tx]
            def counted(r):
                return tx not in ROSTER or r["winner"] == tx
            output["by_tx"][str(tx)] = dict(rounds=len(group),
                same_risk=sum(counted(r) and r["same_risk_accept"] for r in group),
                frozen=sum(counted(r) and r["frozen_accept"] for r in group))
        summaries.append(output)
    OUT.mkdir(exist_ok=True)
    plot_distances(cells)
    (OUT / "events.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in results), encoding="utf8")
    BASE.save(OUT / "results.json", dict(bands=band_sets, risk=RISK, input_archive_sha256=flags["archive_sha256"],
               ledger_sha256=BASE.cap.sha(LEDGER), enrollment_frames=BASE.FIRST.tolist(),
               calibration_receiver=4, calibration_unknown_tx=5, measured_snr_db=None,
               archive_reconciled=len(audit), max_numeric_differences=max_diff.tolist(), cells=summaries,
               paired_tar_delta_pp_95_by_source={rx: paired_intervals(cells, rx) for rx in (5, 6)}))
    for c in summaries:
        g, s, f = c["geometry"], c["same_risk"], c["frozen"]
        print(c["rx"], c["method"], c["query_frames"], *(round(g[k], 5) for k in ("own","other","paired_gap","within_tx_iqr")),
              g["wins"], s["correct"], s["false_accept"], f["correct"], f["false_accept"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
