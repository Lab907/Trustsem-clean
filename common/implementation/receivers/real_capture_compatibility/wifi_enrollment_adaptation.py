"""Paired measured RF replay with a five-frame local gallery and protected diffusion scores."""
from collections import defaultdict
import json
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist
import torch
from threadpoolctl import threadpool_limits

import paired_distance_study as paired
import spectral_template_trial as spectral
from constrained_rf import MeasuredDiffusion
from radio import inverse


base = paired.BASE
cap = base.cap
OUT = paired.HERE / "wifi_enrollment_results"
ENROLLED = (1, 2)
SLOTS = (0, 13, 27, 40, 54)
SHAPES = ("envelope", "detail")


def pick(row, slots):
    by_id = {}
    for offset, fid in enumerate(row["frame_ids_receive_order"]):
        by_id.setdefault(fid, row["rf_block_start"] + offset)
    assert row["alignment_status"] == "assumed_user_branch_and_receive_order"
    selected = []
    for slot in slots:
        fid = min(by_id, key=lambda f: (abs(f - slot), f))
        selected.append(by_id.pop(fid))
    return selected


def registration(ledger, reader, rx, layout):
    blocks, manifest = [], []
    positions = (1,) * 5 if layout == "first" else (1, 5, 10, 15, 20)
    for tx in ENROLLED:
        indices = []
        for pos, slot in zip(positions, SLOTS):
            row = ledger[rx, tx, pos, 1]
            block = pick(row, [slot])[0]
            manifest.append(dict(rx=rx, tx=tx, source=pos, block=block, layout=layout,
                                 fragment=row["frame_ids_receive_order"][block-row["rf_block_start"]]))
            indices.append(block)
        assert len(set(indices)) == 5
        blocks.extend(reader.link(rx, tx)[indices])
    return np.stack(blocks), manifest


def score_waveforms(model, reader, supports, frames, white):
    rf = model.receiver.rf
    raw, _, _ = cap.native_features(supports, base.PILOT, base.BASIS)
    anchors = rf(raw).reshape(2, 5, -1)
    review_centers = (torch.view_as_real(inverse(raw)).flatten(1) @ reader.matrix).reshape(2,5,-1).mean(1)
    gallery = model.gallery_conditions(supports, raw)
    shape_bank = spectral.features(supports)
    shape_query = spectral.features(frames)
    local = []
    for view in SHAPES:
        bank = (shape_bank[view] @ white[view]).reshape(2,5,-1)
        q = shape_query[view] @ white[view]
        local.append(np.column_stack([spectral.distances(samples, q) for samples in bank]))
    # Each view is the log of a distance corrected for scatter in the five anchors.
    log_shape = np.mean(local, axis=0)
    ret = []
    for start in range(0,len(frames),64):
        data = frames[start:start+64]
        raw, projected, _ = cap.native_features(data, base.PILOT, base.BASIS)
        baseline = cap.identity_scores(rf(projected), anchors, "satiq")
        rank, details = model.receive(data,raw,projected,gallery,anchors,reader.cut,baseline)
        assert all(torch.equal(a,b) for a,b in zip(rank, baseline))
        score, ix, valid = [x.cpu().numpy() for x in rank]
        review = torch.view_as_real(inverse(raw)).flatten(1) @ reader.matrix
        d2 = cdist(review.cpu().numpy(), review_centers.cpu().numpy(), "sqeuclidean")
        v = log_shape[start:start+len(data)]
        native_id = v.argmin(axis=1)
        native_score = -v.min(axis=1)
        native_ok = (v[:,0] != v[:,1]) & (d2[np.arange(len(data)),native_id] <= reader.limit)
        legacy_ok = valid & (d2[np.arange(len(data)),ix] <= reader.limit)
        # The protected top score measures fit to the registered set. Native shape decides attribution.
        fusion = .5 * (native_score - np.log(np.maximum(-score, 1e-8)))
        info = zip(ix,score,legacy_ok,native_id,native_score,native_ok,fusion,valid,
                   details["delivered_change_rms"].cpu().numpy())
        for w,s,ok,wn,sn,on,mix,unique,change in info:
            ret.append(dict(legacy=[int(w)+1,float(s),bool(ok)], wifi=[int(wn)+1,float(sn),bool(on)],
                            adapted=[int(wn)+1,float(mix),bool(on and unique)], changed=float(change)>0))
    return ret


def conservative_cut(rows, method):
    values = sorted([r[method][1] for r in rows if r[method][2]], reverse=True)
    budget = len(rows) // 50
    return values[budget] if len(values) > budget else None


def accepted(row, method, cut):
    _, score, ok = row[method]
    return ok and (cut is None or score > cut)


def counts(group, method, cut):
    legal = [r for r in group if r["tx"] in ENROLLED]
    unknown = [r for r in group if r["tx"] not in ENROLLED]
    def count(subset, judge):
        return sum(judge(r) for r in subset)
    def top(r):
        return r[method][0] == r["tx"]
    def correct(r):
        return top(r) and accepted(r,method,cut)
    return dict(cut=cut, legal=len(legal), unknown=len(unknown), top=count(legal,top), tar=count(legal,correct),
                far=count(unknown,lambda r:accepted(r,method,cut)), image=count(legal,lambda r:r["image_ok"]),
                joint=count(legal,lambda r:correct(r) and r["image_ok"]),
                by_tx={tx:{"n":len([r for r in group if r["tx"]==tx]),
                            "pass":sum(accepted(r,method,cut) and (tx not in ENROLLED or top(r))
                                       for r in group if r["tx"]==tx)} for tx in sorted({r["tx"] for r in group})})


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    ref_dir = paired.HERE / "round_joint_results/constrained_rf/1701"
    prior = {r["id"]:r for r in paired.load_rows(ref_dir/"events.jsonl")}
    risk = cap.read_json(ref_dir/"results.json")
    assert cap.sha(paired.transfer.ARCHIVE) == risk["archive_sha256"] and cap.sha(paired.LEDGER) == risk["ledger_sha256"]
    raw_rows = paired.load_rows(paired.LEDGER)
    ledger = {(int(r["rx_id"][1:]),int(r["tx_id"][1:]),r["source_position_1based"],r["round"]):r for r in raw_rows}
    assert len(ledger)==len(raw_rows)
    targets = defaultdict(list)
    no_rf = []
    test_sources = {r["source_position"] for r in prior.values() if r["source_position"] > 20}
    for (rx,tx,pos,repeat),r in ledger.items():
        if rx==4 and tx==5:
            targets[rx].append(dict(rx=rx,tx=tx,source=pos,id=r["attempt_id"],role="historical",block=r["rf_block_start"]))
        extra = rx==6 and tx==5
        if rx not in (5,6) or (tx not in (1,2,3,4) and not extra):
            continue
        if 6<=pos<=20 and tx not in ENROLLED and repeat==1:
            for j,block in enumerate(pick(r,[0,18,36,54])):
                targets[rx].append(dict(rx=rx,tx=tx,source=pos,id=r["attempt_id"],role="local",
                                        calibration_slot=j,block=block))
        elif extra and pos in test_sources:
            assert r["alignment_status"]=="assumed_user_branch_and_receive_order"
            if not r["frame_ids_receive_order"]:
                no_rf.append(r["attempt_id"])
                continue
            targets[rx].append(dict(rx=rx,tx=tx,source=pos,id=r["attempt_id"],role="extra_unknown",
                                    block=r["rf_block_start"],image_ok=None))
        elif pos>20 and r["attempt_id"] in prior:
            old = prior[r["attempt_id"]]
            assert r["rf_block_start"]==old["rf_block"] and r["alignment_status"]=="assumed_user_branch_and_receive_order"
            ok = old["image_metrics"]["diffusion_obs16"]["mse"]<=risk["image_mse_max"] if tx in ENROLLED else None
            targets[rx].append(dict(rx=rx,tx=tx,source=pos,id=r["attempt_id"],role="test",block=r["rf_block_start"],image_ok=ok))
    model = MeasuredDiffusion(1701,base.PILOT)
    all_rows, manifest = [], []
    with ZipFile(paired.transfer.ARCHIVE) as z:
        reader = base.Capture(z)
        white = spectral.learn_whitening(spectral.Samples(z))
        assert all(torch.equal(v,model.receiver.rf.state_dict()[k]) for k,v in reader.identity.state_dict().items())
        for rx, panel in sorted(targets.items()):
            assert len({(r["tx"],r["block"]) for r in panel})==len(panel)
            query = np.stack([reader.link(rx,r["tx"])[r["block"]] for r in panel])
            for layout in ("first","spread"):
                supports, book = registration(ledger,reader,rx,layout)
                assert {(r["tx"],r["block"]) for r in book}.isdisjoint((r["tx"],r["block"]) for r in panel)
                scored = score_waveforms(model,reader,supports,query,white)
                manifest.extend(book)
                for row,pred in zip(panel,scored):
                    if layout=="first" and row["role"]=="test":
                        old=prior[row["id"]]
                        assert pred["legacy"][0]==old["winner"] and abs(pred["legacy"][1]-old["score"])<2e-6
                        assert accepted(pred,"legacy",reader.cut)==old["accepted"]
                    all_rows.append(dict(row,layout=layout,**pred))
                print("Scored",rx,layout,len(panel),flush=True)
    summaries=[]
    for layout in ("first","spread"):
        rows=[r for r in all_rows if r["layout"]==layout]
        hist=[r for r in rows if r["role"]=="historical"]
        assert len(hist)==100
        for method in ("legacy","wifi","adapted"):
            hist_cut=conservative_cut(hist,method)
            for rx in (5,6):
                test=[r for r in rows if r["role"]=="test" and r["rx"]==rx]
                settings=[("J4",hist_cut,test),("test_matched",conservative_cut([r for r in test if r["tx"]>2],method),test)]
                if layout=="first" and method=="legacy":
                    settings.append(("original_lock",reader.cut,test))
                for bg,unseen in ((3,4),(4,3)):
                    local=[r for r in rows if r["role"]=="local" and r["rx"]==rx and r["tx"]==bg]
                    assert len(local)==60 and len({r["id"] for r in local})==15
                    settings.append((f"local_J{bg}_unseen_J{unseen}",conservative_cut(local,method),
                                     [r for r in test if r["tx"] in (*ENROLLED,unseen)]))
                if rx==6:
                    expanded = test + [r for r in rows if r["role"]=="extra_unknown"]
                    for unseen in (3,4,5):
                        backgrounds = {3,4,5} - {unseen}
                        local = [r for r in rows if r["role"]=="local" and r["rx"]==rx and
                                 r["tx"] in backgrounds and r["calibration_slot"] in (0,3)]
                        assert len(local)==60 and all(sum(r["tx"]==t for r in local)==30 for t in backgrounds)
                        fold = [r for r in expanded if r["tx"] in (*ENROLLED,unseen)]
                        expected = 570 - (len(no_rf) if unseen==5 else 0)
                        assert sum(r["tx"]==unseen for r in fold)==expected
                        settings.append((f"two_backgrounds_unseen_J{unseen}",conservative_cut(local,method),fold))
                for op,cut,group in settings:
                    summaries.append(dict(method=method,layout=layout,rx=rx,op=op,**counts(group,method,cut)))
    OUT.mkdir(exist_ok=True)
    base.save(OUT/"results.json",dict(archive_sha256=risk["archive_sha256"],ledger_sha256=risk["ledger_sha256"],
        seed=1701, snr_db=None, fit_whitening_rx=[3,4], enrollment=manifest, query_frames=1,
        risk_target=.02, excluded_extra_unknown_no_preamble=no_rf, protected_runs=len(all_rows),
        changed=sum(r["changed"] for r in all_rows),results=summaries))
    (OUT/"events.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in all_rows),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
