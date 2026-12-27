"""Replay the four release arms on archived Wi-Fi rounds, excluding TX J4."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import wifi_contrastive_holdout as prior
from constrained_rf import MeasuredDiffusion, paired
from measured_missing import decode, frame_length, load_codec
from plain_system_controls import experiment as plain
from preamble_snr_audit import snr_proxy_db
from radio import inverse
from section4.ingest.api import FILE_RE

HERE = Path(__file__).resolve().parent
OUT = HERE / "four_arm_capture_results"
ARMS = {"direct":"zero", "dual_mean":"mean", "dual_gaussian":"gaussian", "full":"diffusion_obs16"}
SEEDS = (1701, 2879)
cap = prior.cap


def save(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


class RoundImages:
    def __init__(self, archive):
        self.archive = archive
        self.ledger = {r["attempt_id"]:r for r in prior.paired.load_rows(prior.paired.LEDGER)}
        self.members = {}
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts)==5 and parts[2]=="payload":
                m = FILE_RE.fullmatch(parts[-1])
                if m:
                    img, attempt, _ = map(int,m.groups())
                    key = (parts[1][3:],parts[3][3:],img,attempt)
                    assert key not in self.members
                    self.members[key] = name
        self.codec, _ = load_codec()
        self.pool = {}

    def coarse(self, rows):
        # Use only decoded received bytes and their fragment IDs. A digest caches
        # identical decoder inputs; it never supplies missing fragments or identities.
        keys, pending = [], {}
        for r in rows:
            line = self.ledger[r["id"]]
            assert line["alignment_status"]=="assumed_user_branch_and_receive_order"
            assert line["rf_block_start"] <= r["block"] < line["rf_block_stop_exclusive"]
            key = (line["tx_id"],line["rx_id"],line["receiver_local_image_index"],line["round"])
            raw = self.archive.read(self.members[key])
            buf, seen, pos = bytearray(65536), set(), 0
            for fragment in line["frame_ids_receive_order"]:
                n = frame_length(fragment)
                segment = raw[pos:pos+n]
                slot = slice(1200*fragment,1200*fragment+n)
                assert len(segment)==n
                if fragment in seen:
                    assert buf[slot]==segment
                buf[slot] = segment
                seen.add(fragment)
                pos += n
            assert pos==len(raw)
            digest = hashlib.sha256(buf).digest()
            keys.append(digest)
            if digest not in self.pool and digest not in pending:
                pending[digest] = cap.unpack_payload(buf)[0]
        todo = list(pending)
        for start in range(0,len(todo),16):
            batch = todo[start:start+16]
            z = torch.as_tensor(np.stack([pending[k] for k in batch]),device=cap.DEV)
            rgb = 2*F.adaptive_avg_pool2d(decode(self.codec,z),(4,8)).flatten(2)-1
            self.pool.update(zip(batch,rgb.unbind(0)))
        return torch.stack([self.pool[k] for k in keys])


class FourArms:
    def __init__(self, seed, gallery, verifier):
        self.full = MeasuredDiffusion(seed,prior.base.PILOT)
        assert (plain.OUT/f"weights_{seed}.pt").is_file()
        self.controls = plain.train(seed,None,None,None,None,None)
        self.rf = verifier
        assert all(torch.equal(v,self.full.receiver.rf.state_dict()[k]) for k,v in verifier.state_dict().items())
        self.target = plain.B
        assert self.target.pick==self.full.bands.pick
        raw = cap.native_features(gallery,prior.base.PILOT,prior.base.BASIS)[0]
        self.bank = verifier(raw).reshape(2,5,-1)
        self.support, self.background = self.full.gallery_conditions(gallery,raw)
        self.centers = self.review_features(raw).reshape(2,5,-1).mean(1)
        delays = plain.e.CFG["taps"]
        design = np.column_stack([np.roll(prior.base.PILOT,d) for d in delays])
        self.pinv = np.linalg.pinv(design)

    def review_features(self, rf_bands):
        return torch.view_as_real(inverse(rf_bands)).flatten(1) @ self.full.receiver.review_projection

    def control_coefficients(self, blocks, rgb, raw):
        c = paired(raw)
        b = self.target
        aligned, gains = cap.aligned_symbols(blocks,prior.base.PILOT)
        second = aligned[:,1]*np.exp(-1j*np.angle(gains[:,1]*gains[:,0].conj()))[:,None]
        noise = raw.new_tensor(np.mean(abs(aligned[:,0]-second)**2,axis=1)/2)
        norm = np.abs(gains).mean(1)*np.exp(1j*np.angle(gains[:,0]))
        avg = (aligned[:,0]+second)/(2*norm[:,None])
        taps = torch.as_tensor(avg@self.pinv.T,device=raw.device,dtype=torch.complex64)
        native = (b.gather(c,b.pick), b.references(c), self.support.expand(len(c),-1,-1), rgb, taps, noise)
        draws = self.full.initial_states(blocks)
        corrected = {}
        for name,model in self.controls.items():
            ctx = plain.context(model,native,self.background.flatten()[:515])
            a,z = [b.cap(c,model.read(ctx,state)) for state in draws]
            assert torch.equal(a,z)==(name=="mean")
            fixed = b.put(c,(a+z)/2)
            assert torch.isfinite(fixed).all()
            other = [i for i in range(8) if i not in b.pick[1]]
            assert torch.equal(fixed[:,1,other],raw[:,other])
            corrected["dual_"+name] = fixed
        return corrected

    def process(self, blocks, rgb):
        raw, projected, _ = cap.native_features(blocks,prior.base.PILOT,prior.base.BASIS)
        ranks = {"direct":plain.r.scores(self.rf,paired(raw),self.bank)}
        stats = {}
        for name, fixed in self.control_coefficients(blocks,rgb,raw).items():
            ranks[name] = plain.r.scores(self.rf,fixed,self.bank)
            stats[name] = (fixed[:,1]!=raw).flatten(1).any(1)
        base = cap.identity_scores(self.rf(projected),self.bank,"satiq")
        net = self.full.receiver
        rank,trace = self.full.receive(blocks,raw,projected,(self.support,self.background),
            self.bank,net.thresholds[8],base,coarse_rgb=rgb)
        assert all(torch.equal(a,b) for a,b in zip(rank,base))
        s,i,ok = rank
        d2 = (self.review_features(raw)-self.centers[i]).square().sum(1)
        ranks["full"] = dict(score=s,winner=i,valid=ok & (d2<=net.review_limit))
        stats["full"] = trace["delivered_change_rms"]>0
        return ranks,stats


def score_rows(models,streams,images,rows):
    events = []
    for start in range(0,len(rows),64):
        batch = rows[start:start+64]
        x = prior.material(streams,batch)
        rgb = images.coarse(batch)
        snr = snr_proxy_db(x)
        for seed,model in models.items():
            ranks,stats = model.process(x,rgb)
            for name,r in ranks.items():
                assert torch.isfinite(r["score"]).all()
                change = stats[name].tolist() if name in stats else [False]*len(x)
                for meta,s,i,u,ch,proxy in zip(batch,r["score"].tolist(),r["winner"].tolist(),
                                              r["valid"].tolist(),change,snr):
                    events.append(dict(rx=meta["rx"],tx=meta["tx"],id=meta["id"],block=meta["block"],
                        seed=seed,arm=name,score=s,winner=i+1,eligible=u,rf_changed=ch,snr_proxy=float(proxy)))
    return events


def summarize(events, images, thresholds, quality_cut):
    out = {}
    for arm,image_name in ARMS.items():
        totals = []
        for r in events:
            if r["arm"]!=arm:
                continue
            cut = thresholds[str(r["rx"])][str(r["seed"])][arm]
            accepted = r["eligible"] and (cut is None or r["score"]>cut)
            k = (r["rx"],r["tx"],r["id"],r["block"])
            quality = images[k][image_name] if r["tx"] in (1,2) else None
            passed = quality is not None and quality["mse"]<=quality_cut
            correct = accepted and r["winner"]==r["tx"]
            totals.append((quality,passed,correct,accepted,passed and correct))
        legal = [r for r in totals if r[0] is not None]
        unk = [r for r in totals if r[0] is None]
        out[arm] = dict(legal=len(legal),unknown=len(unk),image_pass=sum(r[1] for r in legal),
            correct_accept=sum(r[2] for r in legal),unknown_accept=sum(r[3] for r in unk),
            joint=sum(r[4] for r in legal),**{m:mean(r[0][m] for r in legal) if legal else None
                                              for m in ("psnr","ssim","lpips")})
    return out


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    sim = cap.read_json(HERE.parent/"snr_operating_point/paired_8_10/results.json")
    site = cap.read_json(HERE/"held_j4_pilot_match_results/site_frozen.json")
    assert cap.sha(prior.paired.transfer.ARCHIVE)==site["archive"]
    ref = HERE/"round_joint_results/constrained_rf/1701"
    image_plan = cap.read_json(ref/"results.json")
    assert cap.sha(prior.paired.LEDGER)==image_plan["ledger_sha256"]
    image_outcomes = {(r["rx"],r["tx"],r["id"],r["rf_block"]):r["image_metrics"]
                      for r in prior.paired.load_rows(ref/"events.jsonl") if r["known"]}
    meta = prior.read_target_meta()
    _,rf = plain.e.load_backbones()
    local,models,queries = {},{},{}
    with ZipFile(prior.paired.transfer.ARCHIVE) as archive:
        streams = prior.Streams(archive)
        round_images = RoundImages(archive)
        for rx in (5,6):
            cfg = site["sites"][str(rx)]
            bank = prior.material(streams,cfg["gallery"])
            assert [r["tx"] for r in cfg["gallery"]]==[1]*5+[2]*5
            models[rx] = {sd:FourArms(sd,bank,rf) for sd in SEEDS}
            cal = [r for r in meta[rx] if r["role"]=="local" and r["tx"]==3 and r["block"] in cfg["cal_j3"]]
            assert len(cal)==32 and len({r["id"] for r in cal})==8 and max(r["source"] for r in cal)<=20
            queries[rx] = [r for r in meta[rx] if r["role"] in ("test","extra_unknown") and r["tx"] in (1,2,5)]
            assert min(r["source"] for r in queries[rx])>20
            assert {r["id"] for r in queries[rx]}.isdisjoint(r["id"] for r in cal)
            calibration = score_rows(models[rx],streams,round_images,cal)
            local[rx] = {}
            for sd in SEEDS:
                local[rx][sd] = {}
                for arm in ARMS:
                    group = [r for r in calibration if (r["seed"],r["arm"])==(sd,arm)]
                    assert len(group)==32
                    valid = [r["score"] for r in group if r["eligible"]]
                    local[rx][sd][arm] = max(valid,default=None)
        save("thresholds.json",dict(simulation={rx:sim["fixed_score_cuts"] for rx in (5,6)},measured=local,
            image_limits=dict(simulation=sim["cutoff_mse"],measured=image_plan["image_mse_max"]),
            full_review=sim["full_distance_limit"],gallery_and_calibration="held_j4_pilot_match_results/site_frozen.json",
            archive_sha256=site["archive"],ledger_sha256=image_plan["ledger_sha256"]))
        lock = cap.read_json(OUT/"thresholds.json")
        events = []
        for rx in (5,6):
            events.extend(score_rows(models[rx],streams,round_images,queries[rx]))
            print("Scored receiver",rx,flush=True)
    ids = {(r["rx"],r["tx"],r["id"],r["block"]) for r in events}
    assert len(ids)==1816 and len(events)==len(ids)*len(ARMS)*len(SEEDS)
    assert len({(r["rx"],r["tx"],r["id"],r["block"],r["arm"],r["seed"]) for r in events})==len(events)
    assert all(r["tx"]!=4 and math.isfinite(r["snr_proxy"]) for r in events)
    expected=cap.read_json(HERE/"held_j4_pilot_match_results/excluding_tx_J4_image_methods.json")
    for r in events:
        r["air_snr_db"] = None
        for protocol in ("simulation","measured"):
            cut=lock[protocol][str(r["rx"])][str(r["seed"])][r["arm"]]
            r["accept_"+protocol]=r["eligible"] and (cut is None or r["score"]>cut)
    with (OUT/"events.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    results = {}
    for proto in ("simulation","measured"):
        limits=lock[proto]
        cutoff=lock["image_limits"][proto]
        results[proto] = dict(all=summarize(events,image_outcomes,limits,cutoff),
            by_seed={s:summarize([r for r in events if r["seed"]==s],image_outcomes,limits,cutoff) for s in SEEDS},
            by_rx={rx:summarize([r for r in events if r["rx"]==rx],image_outcomes,limits,cutoff) for rx in (5,6)})
    for arm,m in ARMS.items():
        cell=results["measured"]["all"][arm]
        assert cell["image_pass"]==2*expected["methods"][m]["image_pass"]
        assert all(abs(cell[k]-expected["methods"][m][k])<1e-10 for k in ("psnr","lpips","ssim"))
    with (HERE/"held_j4_pilot_match_results/trustsem_events.csv").open(newline="",encoding="utf8") as f:
        reference = {(r["id"],int(r["block"])):(int(r["winner"]),r["accepted"]=="True")
                     for r in csv.DictReader(f) if int(r["tx"]) in (1,2,5)}
    current = {(r["id"],r["block"]):(r["winner"],r["accept_measured"])
               for r in events if r["arm"]=="full" and r["seed"]==1701}
    assert current == reference
    single=[r for r in events if r["arm"]=="direct" and r["seed"]==1701]
    snr = {}
    for group,subset in (("legal",[r for r in single if r["tx"] in (1,2)]),
                         ("unknown",[r for r in single if r["tx"]==5])):
        values=np.array([r["snr_proxy"] for r in subset])
        snr[group]=dict(n=len(values),median=float(np.median(values)),near_8_count=int(((values>=7.5)&(values<8.5)).sum()))
    near_eight = [r for r in events if 7.5<=r["snr_proxy"]<8.5]
    near = {p:summarize(near_eight,image_outcomes,lock[p],lock["image_limits"][p]) for p in results}
    result=dict(air_snr_db=None,seeds=SEEDS,unique_legal=1254,unique_unknown=562,
                near_8_proxy_only=near,full_1701_verified_events=len(current),
                snr_proxy=snr,thresholds_sha256=cap.sha(OUT/"thresholds.json"),
                events_sha256=cap.sha(OUT/"events.csv"),results=results)
    save("results.json",result)
    print(json.dumps({p:v["all"] for p,v in results.items()},indent=2))
    print("SNR proxy",snr)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
