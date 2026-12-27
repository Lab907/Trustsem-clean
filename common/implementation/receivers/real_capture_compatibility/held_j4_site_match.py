"""Select the local metric on gallery folds and early J3. Freeze before held-out scoring."""
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import held_j4_pilot_match as study
from site_metric import template_distances

prior = study.prior
OUT = study.OUT
GROUPS = dict(study.VIEWS, oscillator=("oscillator",), ripple=("ripple",),
              waveform=("shape", "mirror", "ripple"), repeat_guard=("repeat", "guard"))


def features(x):
    x = x.astype(np.complex128, copy=False)
    result = study.extract(x)
    # Coarse residual carrier rotation and differential phase slope of the two LTFs.
    a, b = np.fft.fft(x.reshape(-1, 2, 64))[:, :, study.ACTIVE].transpose(1, 0, 2)
    cross = b * a.conj()
    total = cross.sum(1)
    phase = np.angle(total)
    half = (cross / np.maximum(abs(total[:, None]), 1e-15)).reshape(-1, 4, 13).sum(2)
    result["oscillator"] = np.column_stack((np.cos(phase), np.sin(phase), half.imag))
    # Local log-envelope curvature on each side of DC is insensitive to overall gain and slope.
    env = np.log(np.maximum(abs((a + b*np.exp(-1j*phase[:, None]))/2), 1e-12))
    result["ripple"] = np.diff(env.reshape(-1, 2, 26), n=2, axis=2).reshape(-1, 48)
    return result


def distances(refs, background, q, view, white):
    return template_distances(refs, background, q, GROUPS[view], white)


def slice_rows(x, indices):
    return {k:v[indices] for k,v in x.items()}


def score(d):
    i = d.argmin(1)
    return -d.min(1), i, d[:,0] != d[:,1]


def select(refs, bg, source, white):
    # All five genuine folds leave out both query frames before fitting local centers.
    # Early J3 source groups in each fold are disjoint between scoring and fitting.
    trials = {}
    for view in GROUPS:
        own, stranger = [], []
        for i in range(5):
            keep = np.arange(5) != i
            btest = (source - source.min()) % 5 == i
            train_refs = [slice_rows(r,keep) for r in refs]
            train_bg = slice_rows(bg, ~btest)
            q = {k:np.vstack([r[k][i] for r in refs]) for k in refs[0]}
            own.append(distances(train_refs,train_bg,q,view,white))
            stranger.append(distances(train_refs,train_bg,slice_rows(bg,btest),view,white))
        gd = np.concatenate(own)
        ud = np.concatenate(stranger)
        y = np.tile([0,1],5)
        own_d = gd[np.arange(len(gd)),y]
        # Local enrollment spread limits acceptance even when J3 lies very far away.
        radius = float(np.quantile(own_d,.9))
        limit = min(radius, float(ud.min()))
        pass_correct = (gd.argmin(1) == y) & (own_d < limit)
        rates = [float(pass_correct[y==i].mean()) for i in (0,1)]
        # Stable tie break uses the separation of authentic and impostor distances.
        separation = float(np.mean((ud.min(1)[:,None] > own_d[None,:]) * (gd.argmin(1)==y)))
        trials[view] = dict(radius=radius, min_tar=min(rates), mean_tar=float(np.mean(rates)), separation=separation)
    selected = max(trials, key=lambda v: tuple(trials[v][k] for k in ("min_tar","mean_tar","separation")))
    return selected, trials


def main():
    torch.set_num_threads(2)
    original = prior.cap.read_json(OUT/"frozen.json")
    assert prior.cap.sha(prior.paired.transfer.ARCHIVE)==original["archive"]
    assert prior.cap.sha(prior.paired.LEDGER)==original["ledger"]
    ledger = {(int(r["rx_id"][1:]),int(r["tx_id"][1:]),r["source_position_1based"],r["round"]):r
              for r in prior.paired.load_rows(prior.paired.LEDGER)}
    meta = prior.read_target_meta()
    basefolder = study.external.OUT
    fold = prior.cap.read_json(basefolder/"frozen.json")["folds"]["4"]
    states = {}
    for m,f in fold["models"].items():
        assert prior.cap.sha(basefolder/f["file"])==f["sha256"]
        states[m] = torch.load(basefolder/f["file"],weights_only=True)
    with ZipFile(prior.paired.transfer.ARCHIVE) as archive:
        ds = prior.Streams(archive)
        train = [features(ds.sample(rx,tx,(.02,.53),512)) for rx in (1,2,3) for tx in (1,2,3) if rx!=tx]
        white = study.whiteners(train)
        np.savez(OUT/"site_whiteners.npz", **white)
        sites, banks, backgrounds, tables = {}, {}, {}, {}
        for rx in (5,6):
            bank, manifest = prior.previous.registration(ledger,ds,rx,"spread")
            banks[rx] = bank
            refs = [features(bank[:5]), features(bank[5:])]
            local = [r for r in meta[rx] if r["role"]=="local" and r["tx"]==3]
            fit, cal = [r for r in local if r["source"]<=12], [r for r in local if r["source"]>12]
            assert len(fit)==28 and len(cal)==32 and max(r["source"] for r in cal)<=20
            bg = features(prior.material(ds,fit))
            backgrounds[rx] = bg
            view,trials = select(refs,bg,np.array([r["source"] for r in fit]),white)
            x = prior.material(ds,cal)
            d = distances(refs,bg,features(x),view,white)
            cutoff = max(-trials[view]["radius"], study.calibration(-d.min(1)))
            cuts = {"local":cutoff}
            assert not np.any(-d.min(1)>cutoff)
            for name,state in states.items():
                pred = study.external.predict(name,state,bank,x)
                cuts[name] = prior.cut(pred,np.ones(len(cal),bool))
            sites[rx] = dict(gallery=manifest,fit_j3=[r["block"] for r in fit],cal_j3=[r["block"] for r in cal],
                             view=view,trials=trials,cuts=cuts,calibration_false=0)
        study.write("site_frozen.json",dict(held=[4,5],train_tx_rx=[1,2,3],sites=sites,
            white_sha256=prior.cap.sha(OUT/"site_whiteners.npz"),archive=original["archive"]))
        lock = prior.cap.read_json(OUT/"site_frozen.json")
        events = []
        for rx in (5,6):
            s = lock["sites"][str(rx)]
            rows = [r for r in meta[rx] if r["role"] in ("test","extra_unknown") and r["tx"] in (1,2,3,4,5)]
            assert min(r["source"] for r in rows)>20
            excluded = {(3,i) for i in s["cal_j3"]+s["fit_j3"]} | {(r["tx"],r["block"]) for r in s["gallery"]}
            assert not excluded.intersection((r["tx"],r["block"]) for r in rows)
            x = prior.material(ds,rows)
            bank = banks[rx]
            refs = [features(bank[:5]),features(bank[5:])]
            d = distances(refs,backgrounds[rx],features(x),s["view"],white)
            # Identity label permutation must permute score columns only.
            np.testing.assert_allclose(d[:20,::-1],distances(refs[::-1], backgrounds[rx],features(x[:20]),s["view"],white))
            pred = {"local":score(d)}
            pred.update({m:study.external.predict(m,state,bank,x) for m,state in states.items()})
            tables[rx] = {}
            for name,(val,w,valid) in pred.items():
                cut = s["cuts"][name]
                decisions = [dict(rx=rx,tx=r["tx"],id=r["id"],block=r["block"],method=name,
                                  winner=int(k)+1,score=float(v),unique=bool(u),accepted=bool(u and v>cut))
                             for r,v,k,u in zip(rows,val,w,valid)]
                tables[rx][name] = study.counts(decisions)
                events.extend(decisions)
        with (OUT/"site_events.csv").open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)
        study.write("site_results.json",dict(frozen_sha256=prior.cap.sha(OUT/"site_frozen.json"),sites=tables))
        for rx in (5,6):
            print(rx,sites[rx]["view"],tables[rx])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
