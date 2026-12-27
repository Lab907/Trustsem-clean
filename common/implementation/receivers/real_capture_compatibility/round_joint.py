"""Evaluate one measured preamble and the corresponding received image per round."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

import evaluate as cap
import measured_review as review
from measured_missing import digest
from radio import inverse
from section4.ingest.api import FILE_RE


HERE = Path(__file__).resolve().parent
LEDGER = cap.PROJECT / "outputs/section4/20260919-232459-o2-acquisition-ledger/20260919-232459-attempt-links.jsonl"
OUT = HERE / "round_joint_results"
METHODS = ("zero", "mean", "gaussian", "diffusion_obs16")
QUALITY = ("mse", "psnr", "ssim", "lpips")


def csv_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def quality_values(row):
    return {key: float(row[key]) for key in QUALITY}


def summarize(events, mse_cut):
    known = [row for row in events if row["known"]]
    unknown = [row for row in events if not row["known"]]
    by_method = {}
    for method in METHODS:
        passed = [row["image_metrics"][method]["mse"] <= mse_cut for row in known]
        by_method[method] = {
            "image_pass": sum(passed),
            "joint_pass": sum(ok and row["correct_accept"] for ok, row in zip(passed, known)),
            **{k: float(np.mean([row["image_metrics"][method][k] for row in known])) for k in QUALITY},
        }
    return dict(legal_rounds=len(known), unknown_rounds=len(unknown),
                correct_accept=sum(row["correct_accept"] for row in known),
                false_accept=sum(row["accepted"] for row in unknown), methods=by_method)


@torch.no_grad()
def main(archived_window=False, diffusion_seed=1701):
    torch.set_num_threads(2)
    plan = cap.PLAN
    known = plan["enrolled_transmitters"]
    senders = known + plan["evaluation_unknown"]
    rf_lock = cap.read_json(review.OUT / "rf.json")
    image_lock = cap.read_json(HERE / "measured_operating_points/settings.json")
    assert cap.sha(review.ARCHIVE) == rf_lock["archive_sha256"] == plan["archive_sha256"]
    assert cap.sha(cap.LAB / "results/receivers.pt") == cap.LOCK["physical_files"]["results/receivers.pt"]
    mse_cut = plan["semantic_missing_fragment_main"]["mse_max_inclusive"]
    assert mse_cut == image_lock["image_mse_max"]
    excluded_sources = {1} | {i + 1 for i in image_lock["image_calibration_sources"]}
    _, verifier = cap.load_backbones()
    gate_dir = HERE.parent / "snr_operating_point"
    gate = gate_dir / "selected_gate.pt"
    assert cap.sha(gate) == rf_lock["projection_sha256"]
    matrix = torch.load(gate, map_location=cap.DEV, weights_only=True)["projection"]
    pilot = cap.public_ltf()
    basis, _ = np.linalg.qr(np.column_stack([np.roll(p, lag) for p in (pilot, pilot.conj())
                                             for lag in range(-3, 4)]))
    diffusion = None
    if diffusion_seed is not None:
        from constrained_rf import MeasuredDiffusion
        diffusion = MeasuredDiffusion(diffusion_seed,pilot)
        for key, tensor in verifier.state_dict().items():
            assert torch.equal(tensor, diffusion.receiver.rf.state_dict()[key])

    def distance_features(raw):
        return torch.view_as_real(inverse(raw)).flatten(1) @ matrix

    attempts = defaultdict(list)
    for line in LEDGER.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        tx, rx = int(row["tx_id"][1:]), int(row["rx_id"][1:])
        if tx in senders and rx in plan["evaluation_receivers"]:
            assert row["alignment_status"] == "assumed_user_branch_and_receive_order"
            attempts[rx, tx].append(row)
    complete = {int(r["source_index"]) + 1: r for r in csv_rows(cap.RESULTS / "image_metrics.csv")}
    partial = defaultdict(dict)
    for row in csv_rows(review.OUT / "semantic_events.csv"):
        if row["method"] in METHODS:
            partial[row["member"]][row["method"]] = row
    mapping = {row["payload_member"]: row for row in
               map(json.loads, (HERE / "capture_layout_missing_rounds.jsonl").read_text().splitlines())}
    events, enrollment = [], []
    with ZipFile(review.ARCHIVE) as z:
        payloads = {}
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) == 5 and parts[2] == "payload":
                match = FILE_RE.fullmatch(parts[-1])
                if match:
                    image, repeat, _ = map(int, match.groups())
                    key = (parts[1][3:], parts[3][3:], image, repeat)
                    assert key not in payloads
                    payloads[key] = name
        for rx in plan["evaluation_receivers"]:
            waves, anchors, centers = {}, [], []
            support_waves, support_features = [], []
            for tx in senders:
                path = f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"
                waves[tx] = np.frombuffer(z.read(path), "<c8").reshape(-1, 128)
                rounds = sorted(attempts[rx, tx], key=lambda r: r["rf_block_start"])
                cursor = 0
                for row in rounds:
                    assert row["rf_block_start"] == cursor
                    cursor += len(row["frame_ids_receive_order"])
                    assert row["rf_block_stop_exclusive"] == cursor
                assert cursor == len(waves[tx])
                if tx not in known:
                    continue
                first = rounds[0]
                assert first["source_position_1based"] == first["round"] == 1
                assert first["frame_ids_receive_order"] == list(range(55))
                blocks = (cap.positions(len(waves[tx]), plan["rf_evaluation_support_fraction"],
                                        plan["anchors_per_identity"]) if archived_window else
                          np.linspace(0, 54, plan["anchors_per_identity"], dtype=int))
                raw = cap.native_features(waves[tx][blocks], pilot, basis)[0]
                support_waves.append(waves[tx][blocks])
                support_features.append(raw)
                anchors.append(verifier(raw))
                centers.append(distance_features(raw).mean(0))
                enrollment.append(dict(rx=rx, tx=tx, blocks=blocks.tolist()))
            anchors, centers = torch.stack(anchors), torch.stack(centers)
            if diffusion:
                gallery = diffusion.gallery_conditions(np.concatenate(support_waves),torch.cat(support_features))
            for tx in senders:
                rounds = [r for r in attempts[rx, tx] if r["source_position_1based"] not in excluded_sources]
                if archived_window:
                    lower, upper = (int(len(waves[tx])*v) for v in plan["rf_evaluation_query_fraction"])
                    rounds = [r for r in rounds if lower <= r["rf_block_start"] <= upper]
                # Look up an archive member by its exact name; the ledger stores the local image and round.
                starts = [r["rf_block_start"] for r in rounds]
                assert all(r["frame_ids_receive_order"] for r in rounds) and min(starts) > 54
                assert len(set(starts)) == len(starts)
                for lo in range(0, len(rounds), 64):
                    batch = rounds[lo:lo+64]
                    query = waves[tx][starts[lo:lo+64]]
                    raw, projected, _ = cap.native_features(query, pilot, basis)
                    scores, ix, valid = cap.identity_scores(verifier(projected), anchors, "satiq")
                    if diffusion:
                        rank, details = diffusion.receive(query,raw,projected,gallery,anchors,
                                                          rf_lock["base_cuts"]["projection"],(scores,ix,valid))
                        scores, ix, valid = rank
                        detail_rows = {k:v.tolist() for k,v in details.items()}
                    d2 = torch.cdist(distance_features(raw), centers).square().gather(1, ix[:, None])[:, 0]
                    passed = valid & (scores > rf_lock["base_cuts"]["projection"]) & (d2 <= rf_lock["limit"])
                    for i, row in enumerate(batch):
                        source = row["source_position_1based"]
                        frags = row["frame_ids_receive_order"]
                        missing = len(set(frags)) < 55
                        winner, accepted = known[int(ix[i])], bool(passed[i])
                        event = dict(id=row["attempt_id"], rx=rx, tx=tx, source_position=source,
                                     round=row["round"], rf_block=row["rf_block_start"], frame_id=frags[0],
                                     missing=missing, known=tx in known, score=float(scores[i]),
                                     distance_squared=float(d2[i]), winner=winner, accepted=accepted,
                                     correct_accept=accepted and winner == tx)
                        if diffusion:
                            event["rf_diffusion"] = {k:v[i] for k,v in detail_rows.items()}
                        if tx in known:
                            path = payloads[row["tx_id"], row["rx_id"], row["receiver_local_image_index"], row["round"]]
                            if missing:
                                entry = mapping[path]
                                assert entry["rf_start_0based"] == event["rf_block"]
                                assert entry["fragment_ids_receive_order"] == frags
                                assert entry["source_position_1based"] == source
                                metrics = partial[path]
                                assert set(metrics) == set(METHODS) and all(
                                    int(r["source"])+1 == source for r in metrics.values())
                                event["image_metrics"] = {m: quality_values(metrics[m]) for m in METHODS}
                            else:
                                assert frags == list(range(55))
                                assert digest(z.read(path)) == complete[source]["sha256"]
                                event["image_metrics"] = {m: quality_values(complete[source]) for m in METHODS}
                        events.append(event)
    assert len({e["id"] for e in events}) == len(events)
    out = dict(
        archive_sha256=plan["archive_sha256"], ledger_sha256=cap.sha(LEDGER),
        snr_db=None, reference="real recorded hard payloads and first observed real preamble per round",
        alignment="Assumes one RF block per received logged fragment, in the same order on each selected link.",
        enrollment=enrollment, first_source_and_calibration_sources_excluded_1based=sorted(excluded_sources),
        receiver_rule="Original measured RF projection, frozen identity scoring and calibrated distance review",
        gallery_and_queries=("archive support and query fractions; source filters identical to first-round run"
                             if archived_window else "first five spaced frames of first round; subsequent held-out sources"),
        rf_score_cut=rf_lock["base_cuts"]["projection"], squared_distance_limit=rf_lock["limit"],
        image_mse_max=mse_cut, complete_image_rule="Direct capture-codec decoding for all methods on intact rounds",
        calibration_reused=True, archive_rf_test_receivers_previously_studied=True,
        all_rounds=summarize(events, mse_cut),
        missing_rounds=summarize([e for e in events if e["missing"]], mse_cut),
        per_rx={str(rx): summarize([e for e in events if e["rx"] == rx], mse_cut)
                for rx in plan["evaluation_receivers"]})
    folder = OUT / "archived_window" if archived_window else OUT
    if diffusion:
        # Reconcile the new final decisions against the independently archived projection run.
        old = {r["id"]:r for r in map(json.loads,(folder/"events.jsonl").read_text(encoding="utf8").splitlines())}
        assert old.keys() == {e["id"] for e in events}
        for e in events:
            comparison = old[e["id"]]
            assert all(e.get(k) == comparison.get(k) for k in (
                "rx","tx","rf_block","source_position","known","winner","accepted","correct_accept","image_metrics"))
        def trace(rows):
            flags = [e["rf_diffusion"] for e in rows]
            changed = sum(x["delivered_change_rms"] > 0 for x in flags)
            return dict(queries=len(rows), generated_changes=sum(x["generated_changed"] for x in flags),
                        received_gradient_update=sum(x["score_gradient_updates"]>0 for x in flags),
                        max_gradient_updates=max(x["score_gradient_updates"] for x in flags),
                        delivered_changed=changed, projection_delivered=len(rows)-changed,
                        max_score_difference_vs_archive=max(abs(e["score"]-old[e["id"]]["score"]) for e in rows),
                        preliminary_strength_counts={str(s):sum(x["tried_strength"]==s for x in flags)
                                                     for s in (1.,.5,.25,.125,0.)})
        out.update(receiver_rule="Measured projection, frozen 8 dB constrained RF diffusion, exact measured SatIQ replay, distance review",
                   diffusion_seed=diffusion_seed, draws=2, reverse_steps_per_draw=8, rf_gradient_updates_max=10,
                   missing_conditions="Soft image target and reference bands, coarse RGB and semantic enrollment descriptors zero-filled",
                   sampling="Two independent normal draws per query, seeded by frozen model seed and measured preamble bytes",
                   pairing_reference_sha256=cap.sha(folder/"events.jsonl"), rf_diffusion=trace(events),
                   rf_diffusion_per_rx={str(rx):trace([e for e in events if e["rx"]==rx])
                                        for rx in plan["evaluation_receivers"]})
        folder = folder/"constrained_rf"/str(diffusion_seed)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "events.jsonl").write_text("".join(json.dumps(e, allow_nan=False)+"\n" for e in events), encoding="utf8")
    (folder / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for cohort in ("all_rounds", "missing_rounds"):
        print(cohort, json.dumps(out[cohort]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-window", action="store_true", help="Use the previous RF registration and test windows")
    parser.add_argument("--projection-only",action="store_true",help="Reproduce the historical no-RF-diffusion control")
    parser.add_argument("--diffusion-seed",type=int,choices=(1701,2879),default=1701,help="Frozen RF generator weights")
    options = parser.parse_args()
    main(options.archived_window,None if options.projection_only else options.diffusion_seed)
