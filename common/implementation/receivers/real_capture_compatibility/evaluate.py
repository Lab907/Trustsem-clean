"""Reproduce the measured-waveform RF transfer and matched real-payload baseline."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.signal import resample

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
LAB = PROJECT / "dual_wavelet_lab"
sys.path[:0] = [str(PROJECT / "0_v17_core"), str(LAB)]
from foundation import load_backbones
from radio import DEV, sha, wave
from scoring import identity_scores, lpips_model, quality
from section4.semantic.decoder import FrozenPayloadDecoder, unpack_payload

RESULTS = HERE / "results"
PLAN = json.loads((HERE / "protocol.json").read_text(encoding="utf8"))
LOCK = json.loads((HERE.parent / "dual_branch.lock.json").read_text(encoding="utf8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def public_ltf():
    # Legacy WLAN L-LTF nonzero signs at subcarriers -26:-1 and 1:26.
    left = [1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,1,-1,1,-1,1,1,1,1]
    right = [1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1]
    bins = np.zeros(64)
    bins[-26:], bins[1:27] = left, right
    time = np.fft.ifft(bins)
    return time / np.sqrt(np.mean(abs(time)**2))


def aligned_symbols(blocks, pilot):
    reps = blocks.reshape(-1, 2, 64)
    shifts = np.stack([np.roll(pilot, k) for k in range(64)])
    correlation = reps @ shifts.conj().T
    lag = (abs(correlation)**2).sum(axis=1).argmax(axis=-1)
    take = (np.arange(64)[None, :] + lag[:, None]) % 64
    aligned = np.take_along_axis(reps, take[:, None, :], axis=-1)
    gains = (aligned * pilot.conj()).mean(axis=-1)
    return aligned, gains


def native_features(blocks, pilot, basis, *, rf_bands=None):
    aligned, gains = aligned_symbols(blocks, pilot)
    scale = abs(gains).mean(axis=1)
    if not np.all(scale > 1e-10):
        raise ValueError("Undetectable LTF gain")
    units = aligned * np.exp(-1j * np.angle(gains))[:, :, None]
    residual = units.mean(axis=1) / scale[:, None] - pilot
    fit = (residual @ basis.conj()) @ basis.T
    assert np.allclose((fit-residual) @ basis.conj(), 0, atol=1e-8)
    similarity = abs(gains) / np.sqrt((abs(aligned)**2).mean(axis=-1))

    def lifted(x):
        interp = resample(x, 256, axis=-1)
        assert np.allclose(interp[:, ::4], x)
        return wave(torch.as_tensor(interp, dtype=torch.complex64, device=DEV))

    original, fitted = lifted(residual), lifted(fit)
    ids = LOCK["rf_bands"] if rf_bands is None else list(rf_bands)
    difference = fitted[:, ids] - original[:, ids]
    def rms(x):
        return x.square().mean((2, 3), keepdim=True).clamp_min(1e-12).sqrt()
    projected = original.clone()
    budget = LOCK["relative_rms_cap"] * rms(original[:, ids])
    projected[:, ids] += difference * (budget / rms(difference)).clamp(max=1)
    assert torch.all(rms(projected[:, ids]-original[:, ids]) <= budget+1e-5)
    return original, projected, similarity.mean(axis=1)


def positions(length, bounds, count):
    indices = np.linspace(int(bounds[0]*length), int(bounds[1]*length), count, dtype=int)
    assert len(set(indices)) == count and indices[0] >= 0 and indices[-1] < length
    return indices


@torch.no_grad()
def rf_rows(z):
    assert sha(LAB / "results/receivers.pt") == LOCK["physical_files"]["results/receivers.pt"]
    _, verifier = load_backbones()
    pilot = public_ltf()
    basis_matrix = np.column_stack([np.roll(p, d) for p in (pilot, pilot.conj()) for d in range(-3, 4)])
    assert np.linalg.matrix_rank(basis_matrix) == 14
    basis, _ = np.linalg.qr(basis_matrix)
    rows = []
    for phase, receivers, unknown in [
            ("calibration", PLAN["threshold_calibration_receivers"], PLAN["calibration_unknown"]),
            ("evaluation", PLAN["evaluation_receivers"], PLAN["evaluation_unknown"])]:
        for rx in receivers:
            supports, batches = [], []
            known = PLAN["enrolled_transmitters"]
            for tx in known + unknown:
                file = f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"
                data = np.frombuffer(z.read(file), "<c8").reshape(-1, 128)
                assert np.isfinite(data).all()
                query = positions(len(data), PLAN[f"rf_{phase}_query_fraction"], PLAN["queries_per_link"])
                if tx in known:
                    support = positions(len(data), PLAN[f"rf_{phase}_support_fraction"], PLAN["anchors_per_identity"])
                    assert support[-1] < query[0]
                    raw, _, _ = native_features(data[support], pilot, basis)
                    supports.append(verifier(raw))
                raw, proj, corr = native_features(data[query], pilot, basis)
                batches.append((tx, query, corr, verifier(raw), verifier(proj)))
            anchors = torch.stack(supports)
            for tx, queries, corr, direct, proj in batches:
                for arm, embedding in (("direct", direct), ("projection", proj)):
                    scores, indices, valid = identity_scores(embedding, anchors, "satiq")
                    for k, block in enumerate(queries):
                        rows.append(dict(phase=phase, rx=rx, tx=tx, block=int(block), arm=arm,
                                         ltf_correlation=float(corr[k]), known=tx in known,
                                         winner=known[int(indices[k])], valid=bool(valid[k]), score=float(scores[k])))
    return rows


def count(rows, tau):
    known = [r for r in rows if r["known"]]
    unknown = [r for r in rows if not r["known"]]
    def accepts(r):
        return r["valid"] and r["score"] > tau
    return dict(correct_accept=sum(accepts(r) and r["winner"] == r["tx"] for r in known), known=len(known),
                false_accept=sum(accepts(r) for r in unknown), unknown=len(unknown),
                correct_id=sum(r["valid"] and r["winner"] == r["tx"] for r in known))


def measure_rf(z):
    rows = rf_rows(z)
    thresholds, result = {}, []
    for arm in ("direct", "projection"):
        calibration = [r for r in rows if r["arm"] == arm and r["phase"] == "calibration"]
        negatives = [r for r in calibration if not r["known"]]
        cap = int(len(negatives) * PLAN["calibration_far_target"])
        scores = sorted((r["score"] for r in negatives if r["valid"]), reverse=True)
        thresholds[arm] = scores[cap]
        assert count(calibration, thresholds[arm])["false_accept"] <= cap
    for arm in thresholds:
        for protocol in ("own_frozen", "common_direct_gate"):
            tau = thresholds[arm if protocol == "own_frozen" else "direct"]
            for phase in ("calibration","evaluation"):
                group = [r for r in rows if r["arm"] == arm and r["phase"] == phase]
                for rx in sorted({r["rx"] for r in group}) + ["all"]:
                    selected = [r for r in group if rx == "all" or r["rx"] == rx]
                    result.append(dict(phase=phase, rx=rx, arm=arm, protocol=protocol, threshold=tau, **count(selected, tau)))
    table("rf_blocks.csv", rows)
    table("rf_metrics.csv", result)
    matched = []
    for rx in PLAN["evaluation_receivers"]:
        for arm in thresholds:
            selected = [r for r in rows if r["phase"] == "evaluation" and r["rx"] == rx and r["arm"] == arm]
            unknown = [r for r in selected if not r["known"]]
            cap = int(len(unknown)*PLAN["calibration_far_target"])
            scores = sorted((r["score"] for r in unknown if r["valid"]), reverse=True)
            tau = scores[cap]
            matched.append(dict(rx=rx,arm=arm,threshold=tau, **count(selected,tau)))
    table("posthoc_risk.csv",matched)
    return dict(metrics=result, posthoc_risk=matched, ltf_correlation_quantiles=np.quantile(
        [r["ltf_correlation"] for r in rows if r["arm"] == "direct"], [.05,.5,.95]).tolist())


@torch.no_grad()
def semantic(z):
    section = PROJECT / "0_v17_core/configs/section4"
    refs = read_json(section / "20260919-222752-rgb-first100-source-reference.json")
    for path, expected in refs["source_hashes"].items():
        assert sha(path) == expected
    bank = np.load(refs["source_bank"], mmap_mode="r")
    cfg = read_json(section / "20260919-215256-semantic-decoder.json")["profiles"]["rgb"]
    decoder = FrozenPayloadDecoder(cfg["checkpoint"],cfg["model_config"],cfg["checkpoint_sha256"],"rgb",device=str(DEV))
    matches = read_json(PROJECT / "outputs/section4/20260919-223516-source-quality/20260919-223516-template-source-matches.json")
    expected = {h:r["candidate_row"] for h,r in matches.items() if r["accepted"]}
    examples = {}
    complete_size = 8192*8
    for item in z.infolist():
        if "/payload/" in item.filename and item.file_size == complete_size and item.filename.endswith(".bin"):
            raw = z.read(item)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in expected:
                examples.setdefault(digest, (item.filename,raw))
        if len(examples) == len(expected):
            break
    assert len(examples) == len(expected) == len(set(expected.values())) == 100
    metric = lpips_model()
    rows = []
    for digest, index in sorted(expected.items(), key=lambda pair: pair[1]):
        member, raw = examples[digest]
        target = np.array(bank[index],copy=True)
        assert hashlib.sha256(target.tobytes()).hexdigest() == refs["source_rows"][index]["rgb_sha256"]
        latent, mask = unpack_payload(raw)
        assert mask.all()
        image = decoder.decode_latent(latent)
        prediction = torch.from_numpy(image.copy()).to(DEV).unsqueeze(0)
        original = torch.from_numpy(target).permute(2,0,1).unsqueeze(0).to(DEV).float()/255
        values = quality(metric, prediction, original)
        rows.append(dict(source_index=index, sha256=digest, member=member,
                         **{key:float(value.item()) for key,value in values.items()}))
    table("image_metrics.csv", rows)
    return dict(unique_complete_images=len(rows), **{k:float(np.mean([r[k] for r in rows])) for k in ("psnr","ssim","lpips")})


def inventory(z):
    info = z.infolist()
    rf = [i for i in info if i.filename.endswith("/lt.bin")]
    assert all(i.file_size % 1024 == 0 for i in rf)
    links = []
    for item in rf:
        log = item.filename.replace("/rf/","/payload/").replace("lt.bin","rounds.md")
        matches = re.findall(r"^\|\s*\d+/\d+\s*\|([^|]*)\|", z.read(log).decode("utf-8-sig"), re.M)
        arrivals = sum(len(re.findall(r"\d+", frames)) for frames in matches)
        links.append(dict(path=item.filename, blocks=item.file_size//1024, arrivals=arrivals))
    return dict(links=len(rf), rf_blocks=sum(r["blocks"] for r in links),
                logged_frames=sum(r["arrivals"] for r in links),
                count_mismatches=[r for r in links if r["blocks"] != r["arrivals"]])


def main():
    archive = PROJECT / "tmp/TrustSem-data-upload/data.zip"
    assert sha(archive) == PLAN["archive_sha256"]
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with ZipFile(archive) as z:
        result = dict(protocol_sha256=sha(HERE / "protocol.json"), archive_sha256=sha(archive),
                      inventory=inventory(z), rf=measure_rf(z), semantic=semantic(z),
                      full_receiver_metrics=None, joint_pass=None)
    (RESULTS / "summary.json").write_text(json.dumps(result, indent=2,allow_nan=False), encoding="utf8")
    print(result["inventory"], result["semantic"])
    for row in result["rf"]["metrics"]:
        if row["phase"]=="evaluation" and row["rx"]=="all":
            print(row)


if __name__ == "__main__":
    main()
