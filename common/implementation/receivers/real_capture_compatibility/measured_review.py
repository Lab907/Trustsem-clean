"""Apply the frozen 12-D pilot projection to archived preambles, recalibrating distance on J3/J4."""
import csv
import json
from zipfile import ZipFile

import numpy as np
import torch

import evaluate as m
from radio import inverse, save_json

OUT = m.HERE / "measured_components"
ARCHIVE = m.PROJECT / "tmp/TrustSem-data-upload/data.zip"


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def waveform_features():
    pilot = m.public_ltf()
    basis = np.column_stack([np.roll(p, lag) for p in (pilot, pilot.conj()) for lag in range(-3, 4)])
    basis = np.linalg.qr(basis)[0]

    def features(blocks):
        raw, _, _ = m.native_features(blocks, pilot, basis)
        return torch.view_as_real(inverse(raw)).flatten(1)
    return features


def fit_measured(z, features):
    # After support (<12%) and before calibration queries (>=25%).
    # Two enrolled classes give one between-class direction per calibration receiver.
    within = torch.zeros((128,128), dtype=torch.float64, device=m.DEV)
    between = torch.zeros_like(within)
    for rx in m.PLAN["threshold_calibration_receivers"]:
        centers = []
        for tx in m.PLAN["enrolled_transmitters"]:
            waves = np.frombuffer(z.read(f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"),"<c8").reshape(-1,128)
            selected = m.positions(len(waves), (0.14,0.22), 256)
            assert int(len(waves)*0.12) < min(selected) <= max(selected) < int(len(waves)*0.25)
            x = features(waves[selected]).reshape(-1,256,2)[:,::4].reshape(-1,128).double()
            center = x.mean(0)
            centers.append(center)
            within += (x-center).T @ (x-center) / (len(x)-1)
        gap = centers[0] - centers[1]
        between += torch.outer(gap,gap)
    within /= len(m.PLAN["threshold_calibration_receivers"]) * len(m.PLAN["enrolled_transmitters"])
    eye = torch.eye(128,device=m.DEV,dtype=within.dtype)
    shrunk = 0.9*within + 0.1*within.diag().mean()*eye
    inv = torch.linalg.solve_triangular(torch.linalg.cholesky(shrunk),eye,upper=False)
    whitened = inv @ between @ inv.T
    values, vectors = torch.linalg.eigh((whitened+whitened.T)/2)
    assert (values > values[-1]*1e-8).sum().item() == 2
    return (inv.T @ vectors[:,-2:]).float()


def distances(z, features):

    plan = m.PLAN
    known = plan["enrolled_transmitters"]
    output = {}
    cal_dist = []
    for phase in ("calibration", "evaluation"):
        for rx in plan["threshold_calibration_receivers" if phase == "calibration" else "evaluation_receivers"]:
            anchors, batches = [], []
            for tx in known + plan[phase + "_unknown"]:
                name = f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"
                waves = np.frombuffer(z.read(name), "<c8").reshape(-1, 128)
                q = m.positions(len(waves), plan[f"rf_{phase}_query_fraction"], plan["queries_per_link"])
                if tx in known:
                    a = m.positions(len(waves), plan[f"rf_{phase}_support_fraction"], plan["anchors_per_identity"])
                    assert a[-1] < q[0]
                    anchors.append(features(waves[a]).mean(0))
                batches.append((tx, q, features(waves[q])))
            centers = torch.stack(anchors)
            for tx, blocks, feat in batches:
                dist = torch.cdist(feat, centers).square().cpu().numpy()
                assert np.isfinite(dist).all()
                if phase == "calibration" and tx in known:
                    cal_dist.extend(dist[:, known.index(tx)].tolist())
                for block, ds in zip(blocks, dist):
                    output[phase, rx, tx, int(block)] = dict(zip(known, ds.tolist()))
    return output, cal_dist


def evaluate_review(dist, cal, output_stem, projection_hash):
    limit = 1.15 * max(cal)
    assert len(cal) == 1024
    metrics = m.read_json(m.RESULTS / "summary.json")["rf"]["metrics"]
    thresholds = {row["arm"]: row["threshold"] for row in metrics if row["rx"] == "all"
                  and row["phase"] == "calibration" and row["protocol"] == "own_frozen"}
    with (m.RESULTS / "rf_blocks.csv").open(encoding="utf8") as f:
        base = list(csv.DictReader(f))
    events = []
    for row in base:
        phase = row["phase"]
        rx, tx, block, winner = (int(row[k]) for k in ("rx", "tx", "block", "winner"))
        ds = dist[phase, rx, tx, block][winner]
        accepted = row["valid"] == "True" and float(row["score"]) > thresholds[row["arm"]]
        events.append(dict(phase=phase, rx=rx, tx=tx, block=block, arm=row["arm"], winner=winner,
                           known=row["known"] == "True", score=float(row["score"]), squared_distance=ds,
                           before=accepted, after=accepted and ds <= limit))
    assert len(events) == 2 * len(dist)
    summary = []
    for arm in thresholds:
        for rx in [*m.PLAN["evaluation_receivers"], "all"]:
            rows = [e for e in events if e["phase"] == "evaluation" and e["arm"] == arm and rx in (e["rx"], "all")]
            for stage in ["before", "after"]:
                known = [e for e in rows if e["known"]]
                unknown = [e for e in rows if not e["known"]]
                summary.append(dict(arm=arm, rx=rx, stage=stage, known=len(known), unknown=len(unknown),
                                    correct=sum(e[stage] and e["winner"] == e["tx"] for e in known),
                                    false_accept=sum(e[stage] for e in unknown)))
                if stage == "before":
                    ref = next(e for e in metrics if e["arm"] == arm and e["rx"] == rx
                               and e["phase"] == "evaluation" and e["protocol"] == "own_frozen")
                    assert summary[-1]["correct"] == ref["correct_accept"] and summary[-1]["false_accept"] == ref["false_accept"]
    save_rows(OUT / (output_stem + "_events.csv"), events)
    save_json(OUT / (output_stem + ".json"), dict(archive_sha256=m.PLAN["archive_sha256"], projection_sha256=projection_hash,
              first_stage_rows_sha256=m.sha(m.RESULTS / "rf_blocks.csv"), base_cuts=thresholds, max_cal_d2=max(cal),
              cal_known=len(cal), margin_squared=1.15, limit=limit, results=summary))
    print(json.dumps([r for r in summary if r["rx"] == "all"]))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    assert m.sha(ARCHIVE) == m.PLAN["archive_sha256"]
    gate_dir = m.HERE.parent / "snr_operating_point"
    lock = m.read_json(gate_dir / "selected.lock.json")
    gate = gate_dir / lock["gate_file"]
    assert m.sha(gate) == lock["gate_sha256"]
    matrix = torch.load(gate,map_location=m.DEV,weights_only=True)["projection"]
    assert matrix.shape == (512,12)
    features = waveform_features()
    with ZipFile(ARCHIVE) as z:
        dist, cal = distances(z,lambda blocks: features(blocks) @ matrix)
        evaluate_review(dist,cal,"rf",m.sha(gate))
        native = fit_measured(z,features)
        model = OUT / "measured_pilot_projection.pt"
        torch.save(dict(matrix=native.cpu(),train_rx=[3,4],train_tx=[1,2],fraction=[0.14,0.22]),model)
        def embedded(blocks):
            return features(blocks).reshape(-1,256,2)[:,::4].reshape(-1,128) @ native
        dist, cal = distances(z,embedded)
        evaluate_review(dist,cal,"rf_native",m.sha(model))


if __name__ == "__main__":
    main()

