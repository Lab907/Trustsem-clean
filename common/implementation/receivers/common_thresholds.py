"""Score registered features using the paper's fixed, cross-domain decision rules."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from real_capture_compatibility.site_metric import template_distances


HERE = Path(__file__).resolve().parent
PARAMETERS = HERE / "实验参数冻结表.md"
CONFIG = json.loads(re.search(r"^```json\n(.*?)\n```", PARAMETERS.read_text(encoding="utf-8"),
                              flags=re.MULTILINE | re.DOTALL).group(1))


def validate_gallery(gallery):
    gallery = np.asarray(gallery, dtype=np.float64)
    if gallery.ndim != 3 or gallery.shape[0] < 2 or gallery.shape[1] == 0 or gallery.shape[2] == 0:
        raise ValueError("gallery must contain at least two identities, with samples and features")
    real = CONFIG["real_enrollment_per_identity"]
    augmented = real * (1 + CONFIG["mscbam_synthetic_per_real"])
    if gallery.shape[1] not in (real, augmented):
        raise ValueError("unexpected enrollment budget for this protocol")
    if not np.isfinite(gallery).all():
        raise ValueError("registration features must be finite")
    return gallery


def class_scores(gallery, query):
    gallery = validate_gallery(gallery)
    query = np.asarray(query, dtype=np.float64)
    if query.ndim != 2 or query.shape[1] != gallery.shape[2]:
        raise ValueError("query and gallery feature dimensions must agree")
    centers = gallery.mean(axis=1)
    variance = ((gallery - centers[:, None]) ** 2).mean(axis=(0, 1))
    shrinkage = CONFIG["diagonal_shrinkage"]
    scale = np.maximum((1 - shrinkage) * variance + shrinkage * variance.mean(),
                       CONFIG["variance_floor"])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        distances = (((query[:, None] - centers) ** 2) / scale).mean(axis=-1)
        second = np.partition(distances, 1, axis=1)[:, 1]
        scores = 1 - distances / second[:, None]
    return scores


def image_threshold_db(domain):
    return CONFIG[{"simulation": "image_psnr_min_db", "capture": "capture_image_psnr_min_db"}[domain]]


@lru_cache(maxsize=1)
def site_lock():
    payload = (HERE / CONFIG["trustsem_rf_lock"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != CONFIG["trustsem_rf_lock_sha256"]:
        raise ValueError("Receiver RF lock does not match the paper parameters")
    lock = json.loads(payload)
    metric = HERE / "real_capture_compatibility/site_metric.py"
    if hashlib.sha256(metric.read_bytes()).hexdigest() != lock["metric_sha256"]:
        raise ValueError("Receiver distance implementation has changed")
    return lock


@lru_cache(maxsize=2)
def site_state(domain):
    spec = site_lock()[domain]
    path = HERE / spec["registration"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Frozen {domain} registration state has changed")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def decisions(gallery, query, identities, mse, truth, *, domain="simulation", receiver_id, field=None):
    """Score TrustSem with the frozen background and cutoff for this receiver."""
    spec = site_lock()[domain]
    site = str(receiver_id)
    if site not in spec["score_min_exclusive"]:
        raise ValueError(f"No frozen registration for {domain} receiver {site}")
    if domain == "simulation":
        if field not in spec["feature_fields"]:
            raise ValueError("Select the simulated packet's routed field: identity or subband")
        fields = [field]
    else:
        fields = spec["feature_fields"][site]
    data = site_state(domain)
    bank = {k: validate_gallery(gallery[k]) for k in fields}
    if any(a.shape[:2] != (len(identities), CONFIG["real_enrollment_per_identity"]) for a in bank.values()):
        raise ValueError("Each registered identity needs five real preambles per feature block")
    query = {k: np.asarray(query[k], dtype=np.float64) for k in fields}
    for k in fields:
        width = data[f"white_{k}"].shape[0]
        if bank[k].shape[-1] != width or query[k].shape != (len(truth), width):
            raise ValueError(f"Feature block {k} does not match the registered width and query count")
    refs = [{k: bank[k][i] for k in fields} for i in range(len(identities))]
    background = {k: data[f"bg_{site}_{k}"] for k in fields}
    white = {k: data[f"white_{k}"] for k in fields}
    values = -template_distances(refs, background, query, fields, white)
    return tally(values, identities, mse, truth, domain, spec["score_min_exclusive"][site])


def ratio_decisions(gallery, query, identities, mse, truth, *, domain="simulation"):
    """Replay the archived distance-ratio comparator."""
    return tally(class_scores(gallery, query), identities, mse, truth, domain, CONFIG["rf_score_min_exclusive"])


@lru_cache(maxsize=1)
def simulation_registry():
    directory = HERE / CONFIG["simulation_four_method_site"]
    for filename, key in (("registration.npz", "registry"), ("cutoffs.json", "cutoffs")):
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != CONFIG[f"simulation_four_method_{key}_sha256"]:
            raise ValueError(f"Frozen four-method file has changed: {filename}")
    cutoffs = json.loads((directory / "cutoffs.json").read_text())
    with np.load(directory / "registration.npz", allow_pickle=False) as archive:
        return cutoffs, dict(archive)


def simulation_packet_decisions(data, method):
    cutoffs, registry = simulation_registry()
    site = str(data["receiver_id"].item())
    cutoff = cutoffs[site][method]
    labels = [data[k] for k in ("identities", "mse", "truth")]
    # The simulation panel enrolls the first five of each receiver's 16 allocated IDs.
    panel = json.loads((HERE / "journal_baselines/rf_baseline/selected.json").read_text())
    first = panel["future_tx_start"] + 16 * (int(site) - panel["future_receivers"][0])
    if not np.array_equal(labels[0], np.arange(first, first + 5)):
        raise ValueError("Identity order must match the frozen 8 dB registration")
    if method == "TrustSem":
        field = str(data["field"].item())
        gallery = registry[f"trust_gallery_{site}_{field}"][:, :, 0, :]
        flags = decisions({field: gallery}, {field: data["query_" + field]}, *labels,
                          domain="simulation", receiver_id=site, field=field)
    else:
        banks = registry[f"gallery_{site}_{method}"]
        refs = [{"f": bank.reshape(-1, bank.shape[-1])} for bank in banks]
        distances = template_distances(refs, {"f": registry[f"bg_{site}_{method}"]},
                                       {"f": data["query"]}, ["f"], {"f": registry["white_" + method]})
        flags = tally(-distances, *labels, "simulation", cutoff)
    return flags, cutoff


def tally(values, identities, mse, truth, domain, cutoff):
    identities, truth = np.asarray(identities), np.asarray(truth)
    mse = np.asarray(mse, dtype=np.float64)
    if identities.shape != (values.shape[1],) or np.unique(identities).size != identities.size:
        raise ValueError("supply one distinct label per enrolled identity")
    if truth.shape != (len(values),) or mse.shape != truth.shape:
        raise ValueError("supply one source label and one image MSE per query")
    index = values.argmax(axis=1)
    top = values[np.arange(len(values)), index]
    valid = np.isfinite(values).all(axis=1) & ((values == top[:, None]).sum(axis=1) == 1)
    accept = valid & (top > cutoff)
    winner = identities[index]
    legal = np.isin(truth, identities)
    rf = legal & accept & (winner == truth)
    image = legal & np.isfinite(mse) & (mse >= 0) & (mse <= 10 ** (-image_threshold_db(domain) / 10))
    return dict(legal=legal, winner=winner, score=top, valid=valid, accepted=accept,
                image_ok=image, rf_correct=rf, joint=image & rf)


def calibration_scores():
    """Replay all four methods on the same independent 8 dB legal calibration cohort."""
    import torch

    sys.path.insert(0, str(HERE / "chapter_no_review"))
    import quality8 as replay
    from low_noise_margin import route
    from replay import CalibratedProjectedReceiver

    def score_tensor(gallery, query):
        gallery = gallery.detach().cpu().double().numpy()
        gallery = gallery.reshape(5, -1, gallery.shape[-1])
        values = class_scores(gallery, query.detach().cpu().double().numpy())
        return torch.from_numpy(values).to(query.device)

    def match(gallery, query):
        values = score_tensor(gallery, query)
        return dict.fromkeys(("cos", "ratio", "distance", "dratio"), values)

    with torch.no_grad(), patch.object(replay.paired, "match", match):
        records = replay.main(calibration_only=True)
        replay.sweep.e.seed(41219)
        net = replay.load_selected(1701)
        link, groups, sources = replay.get_data("development", net)
        trust = []
        for i in range(4, 8):
            rx, ids, support, query, originals = groups[i]
            nonce = 6000000 + 1000 * rx + 16
            sup, _ = replay.sweep.e.acquire(link, support, ids[:5].repeat_interleave(5), rx, 8, nonce)
            background = net.enrollment_background(sup, link.estimator.raw)
            obs, _ = replay.sweep.e.acquire(link, query, ids.repeat_interleave(32), rx, 8, nonce + 1)
            assert not route(obs.normalized_noise, 6)[:len(originals)].any()
            out = CalibratedProjectedReceiver.receive(
                net, obs, sup.bands, ids[:5].tolist(), 8, replay.sweep.sampling_seed(rx, 8, 1701),
                background, diagnostics=True)
            values = score_tensor(net.rf(sup.bands[:, 1]), net.rf(out["rf_bands"]))
            rank = replay.score_record(values, ids, torch.isfinite(values).all(1))
            rows = replay.packet(rx, ids, sources[i * 37 + 5:(i + 1) * 37], rank, None, originals)
            trust.append(rows[rows["image_ok"] >= 0])
        records["TrustSem"] = np.concatenate(trust)

    eligible = {}
    for name, rows in records.items():
        assert len(rows) == 640 and np.array_equal(np.unique(rows["rx"]), np.arange(33004, 33008))
        for key in ("rx", "tx", "source"):
            np.testing.assert_array_equal(rows[key], records["Guo"][key])
        eligible[name] = rows["score"][rows["valid"] & (rows["winner"] == rows["tx"])]
    return eligible


def verify_calibration():
    eligible = calibration_scores()
    boundary = min(np.sort(s)[len(s) - math.ceil(95 * len(s) / 100)] for s in eligible.values())
    units = math.ceil(float(boundary) * 1_000_000) - 1
    cutoff = units / 1_000_000
    assert cutoff == CONFIG["rf_score_min_exclusive"]
    assert all(100 * (s > cutoff).sum() >= 95 * len(s) for s in eligible.values())
    assert any(100 * (s > (units + 1) / 1_000_000).sum() < 95 * len(s) for s in eligible.values())
    return dict(cutoff=cutoff, methods={k: dict(eligible=len(s), retained=int((s > cutoff).sum()))
                                       for k, s in eligible.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--packets", type=Path, help="NPZ with gallery, query, identities, mse and truth")
    group.add_argument("--verify-calibration", action="store_true")
    group.add_argument("--replay", action="store_true", help="Replay the selected experiment")
    parser.add_argument("--method", choices=("TrustSem", "Guo", "CommIN", "MSCBAM-DDPM"), default="TrustSem",
                        help="Feature space for new simulation packets")
    parser.add_argument("--rule", choices=("site", "ratio"), default="site")
    parser.add_argument("--domain", choices=("simulation", "capture"), default="simulation",
                        help="Select the frozen image quality threshold (default: simulation)")
    args = parser.parse_args()
    if args.replay:
        if args.rule != "site":
            parser.error("--replay selects the frozen TrustSem site-distance experiment")
        entry = {"simulation": "training_steps/joint_training/four_method_site.py",
                 "capture": "real_capture_compatibility/measured_table5.py"}[args.domain]
        subprocess.run([sys.executable, str(HERE / entry)], check=True)
        return
    if args.verify_calibration:
        if args.rule != "ratio":
            spec = site_lock()[args.domain]
            site_state(args.domain)
            cuts = simulation_registry()[0] if args.domain == "simulation" else spec["score_min_exclusive"]
            print(json.dumps(dict(domain=args.domain, algorithm=site_lock()["algorithm"],
                                  cutoffs=cuts), indent=2))
            return
        result = verify_calibration()
    else:
        with np.load(args.packets, allow_pickle=False) as data:
            labels = [data[key] for key in ("identities", "mse", "truth")]
            if args.rule == "ratio":
                flags = ratio_decisions(data["gallery"], data["query"], *labels, domain=args.domain)
                cutoff = CONFIG["rf_score_min_exclusive"]
            elif args.domain == "simulation":
                flags, cutoff = simulation_packet_decisions(data, args.method)
            else:
                if args.method != "TrustSem":
                    parser.error("Use the measured literature-table entry for capture baseline features")
                site = str(data["receiver_id"].item())
                spec = site_lock()[args.domain]
                field = str(data["field"].item()) if args.domain == "simulation" else None
                fields = [field] if field is not None else spec["feature_fields"][site]
                flags = decisions({k: data["gallery_" + k] for k in fields},
                                  {k: data["query_" + k] for k in fields}, *labels,
                                  domain=args.domain, receiver_id=site, field=field)
                cutoff = spec["score_min_exclusive"][site]
        result = {key: int(flags[key].sum()) for key in ("legal", "image_ok", "rf_correct", "joint")}
        result.update(unknown=int((~flags["legal"]).sum()),
                      unknown_accepted=int((~flags["legal"] & flags["accepted"]).sum()),
                      protocol=CONFIG["protocol"], rule=args.rule, rf_cutoff=cutoff,
                      domain=args.domain, psnr_cutoff_db=image_threshold_db(args.domain))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
