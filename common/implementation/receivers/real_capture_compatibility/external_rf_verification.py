"""Independent RF-DNA and spectrogram-triplet adaptations on the archived five-shot Wi-Fi folds."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import re

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import wifi_contrastive_holdout as prior


OUT = Path(__file__).with_name("external_rf_verification_results")
SEED = 1701
METHODS = ("gabor", "ratio_triplet")
STEPS = 240


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def as_jsonl(name, rows):
    (OUT / name).write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf8")


def quality(ds, meta):
    """Check all links for malformed samples. Use identical shifts and normalization for null and real LTF."""
    links = {}
    for name in ds.archive.namelist():
        match = re.fullmatch(r"data/tx-J(\d+)/rf/rx-J(\d+)/lt.bin", name)
        if match:
            tx, rx = map(int, match.groups())
            x = ds.link(rx, tx)
            valid = np.isfinite(x).all(1) & (np.abs(x).max(1) > 0)
            links[name] = dict(n=len(x), valid=int(valid.sum()))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(64)
    pilot = prior.cap.public_ltf()
    templates = np.stack([np.roll(pilot, i) for i in range(64)])
    def match(a):
        corr = np.abs(a @ templates.conj().T)
        return corr.max(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(pilot))
    targets = {}
    hashes = {}
    for rx, rows in sorted(meta.items()):
        test = [r for r in rows if r["role"] in ("test", "extra_unknown")]
        frames = prior.material(ds, test)
        for frame, r in zip(frames, test):
            digest = hashlib.sha256(frame.tobytes()).hexdigest()
            hashes.setdefault(digest, []).append((rx, r["tx"]))
        a, b = frames.reshape(-1, 2, 64).astype(np.complex128).transpose(1, 0, 2)
        coherence = abs((a.conj()*b).sum(1)) / (np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        real = (match(a) + match(b)) / 2
        null = (match(a[:,perm]) + match(b[:,perm])) / 2
        targets[rx] = dict(n=len(real), repeat_coherence_median=float(np.median(coherence)),
                           ltf_median=float(np.median(real)), sample_order_null_median=float(np.median(null)))
    return dict(links=links, targets=targets, unique_queries=len(hashes),
                repeated_query_rows=sum(len(v)-1 for v in hashes.values()),
                cross_tx_duplicate_groups=sum(len(set(tx for _,tx in v))>1 for v in hashes.values()))


def preprocess(x):
    phase = np.angle((x[:,:64].conj()*x[:,64:]).sum(1))
    shifted = x * np.exp(-1j*phase[:,None]*np.arange(128)/64)
    synced, _ = prior.cap.aligned_symbols(shifted, prior.cap.public_ltf())
    return synced.reshape(-1,128) / np.sqrt(np.mean(abs(shifted)**2, axis=1, keepdims=True))


def features(frames, method):
    x = preprocess(frames)
    if method == "ratio_triplet":
        # Same-frequency, adjacent-time log-power ratio; only frequencies occupied by WLAN.
        windows = np.lib.stride_tricks.sliding_window_view(x, 32, axis=1)[:,::8]
        sp = np.fft.fftshift(np.fft.fft(windows*np.hamming(32), axis=-1), axes=-1)
        db = 10*np.log10(np.maximum(abs(sp[:,:,3:30])**2, 1e-10))
        return (np.diff(db,axis=1).transpose(0,2,1)[:,None] / 10).astype("f4")
    # Periodic Gaussian-window Gabor energy, 16 times x 32 frequencies, partitioned 4 x 4.
    ind = (np.arange(0,128,8)[:,None]+np.arange(-16,16)) % 128
    windows = x[:,ind] * np.exp(-.5*(np.arange(-16,16)/6)**2)
    power = abs(np.fft.fftshift(np.fft.fft(windows,axis=2),axes=2))**2
    power /= power.max(axis=(1,2),keepdims=True)
    patches = power.reshape(-1,4,4,4,8).transpose(0,1,3,2,4).reshape(len(x),16,32)
    def moments(array):
        centered = array - array.mean(-1,keepdims=True)
        variance = (centered**2).mean(-1)
        sigma = np.sqrt(variance)
        unit = centered / np.maximum(sigma[...,None],1e-10)
        return np.stack((sigma,variance,(unit**3).mean(-1),(unit**4).mean(-1)),axis=-1)
    return np.concatenate((moments(patches).reshape(len(x),-1), moments(power.reshape(len(x),-1))),axis=1).astype("f4")


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.a = nn.Conv2d(cin,cout,3,stride,1)
        self.b = nn.Conv2d(cout,cout,3,padding=1)
        self.skip = nn.Identity() if cin==cout else nn.Conv2d(cin,cout,1,stride)

    def forward(self,x):
        return F.relu(self.b(F.relu(self.a(x))) + self.skip(x))


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(1,32,7,2,3),nn.ReLU(),Block(32,32),Block(32,32),
                                    Block(32,64,2),Block(64,64),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,512))

    def forward(self,x):
        return F.normalize(self.layers(x),dim=1)


def fit(streams, devices, method):
    x, labels = [], []
    for rx in devices:
        for tx in devices:
            if rx!=tx:
                x.append(features(streams.sample(rx,tx,(.02,.53),512),method))
                labels.extend([devices.index(tx)]*512)
    x = np.concatenate(x)
    y = np.array(labels)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    if method == "gabor":
        center,scale = x.mean(0), x.std(0).clip(1e-6)
        t = torch.tensor((x-center)/scale)
        proto = nn.Parameter(torch.stack([t[y==i].mean(0) for i in range(3)]))
        weight = nn.Parameter(torch.zeros(t.shape[1]))
        optim = torch.optim.Adam([proto, weight], lr=.012)
        for _ in range(STEPS):
            ix = rng.integers(len(y),size=96)
            positive = torch.tensor(y[ix,None]==np.arange(3))
            d = ((t[ix,None]-proto)**2 @ weight.softmax(0))
            dp = d[positive]
            dn = d.masked_fill(positive,torch.inf).min(1).values
            loss = torch.sigmoid(5*(dp-dn)/(dp+dn+1e-8)).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        relevance = weight.detach().softmax(0)
        idx = torch.topk(relevance,round(.1*x.shape[1])).indices
        return dict(center=torch.tensor(center),scale=torch.tensor(scale),idx=idx,weights=relevance[idx])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Extractor().to(device)
    bank = torch.as_tensor(x,device=device)
    pools = [np.flatnonzero(y==i) for i in range(3)]
    optim = torch.optim.RMSprop(model.parameters(),lr=.001,alpha=.9)
    for _ in range(STEPS):
        # All three roles drawn from different frames, same TX for A/P and a different TX for N.
        ix = np.stack([rng.choice(pool,24,replace=False) for pool in pools])
        a,p,n = np.split(ix,3,axis=1)
        neg = np.roll(n,rng.integers(1,3),axis=0)
        batch = np.concatenate([v.ravel() for v in (a,p,neg)])
        anchor,pos,other = model(bank[batch]).chunk(3)
        loss = F.triplet_margin_loss(anchor,pos,other,margin=.1)
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model.cpu().state_dict()


@torch.no_grad()
def predict(method, state, gallery, queries):
    x = features(np.concatenate((gallery,queries)),method)
    if method=="gabor":
        idx=state["idx"].numpy()
        z=((x-state["center"].numpy())/state["scale"].numpy())[:,idx] * state["weights"].sqrt().numpy()
        centers=z[:10].reshape(2,5,-1).mean(1)
        angle=np.arccos(np.clip(1-cdist(z[10:],centers,"cosine"),-1,1))
        distances=cdist(z[10:],centers)*angle
        unique=distances[:,0]!=distances[:,1]
        return -distances.min(1),distances.argmin(1),unique
    model=Extractor().eval()
    model.load_state_dict(state)
    z=np.concatenate([model(t).numpy() for t in torch.tensor(x).split(128)])
    d=cdist(z[10:],z[:10])
    nn3=np.argsort(d,axis=1,kind="stable")[:,:3]
    winner=((nn3>=5).sum(1)>=2).astype(int)
    sorted_d=np.sort(d,axis=1)
    valid=sorted_d[:,2]!=sorted_d[:,3]
    return -sorted_d[:,:3].mean(1),winner,valid


def pack(rows,pred,threshold,rx,held,method):
    score,winner,valid=pred
    assert np.isfinite(score).all()
    acc=valid if threshold is None else valid & (score>threshold)
    return [dict(id=r["id"],block=r["block"],rx=rx,tx=r["tx"],held=held,method=method,
                 score=float(s),winner=int(w)+1,eligible=bool(v),accept=bool(a))
            for r,s,w,v,a in zip(rows,score,winner,valid,acc)]


def summarize(rows):
    score=np.array([r["score"] for r in rows])
    tx=np.array([r["tx"] for r in rows])
    winner=np.array([r["winner"] for r in rows])
    accepted=np.array([r["accept"] for r in rows])
    eligible=np.array([r["eligible"] for r in rows])
    known=tx<=2
    cut=prior.cut((score,winner,eligible),~known)
    diagnostic=eligible if cut is None else eligible & (score>cut)
    return dict(legal=int(known.sum()), unknown=int((~known).sum()),top=int((winner==tx).sum()),
                tar=int(((winner==tx)&accepted).sum()),far=int((~known&accepted).sum()),
                unknown_as=dict(Counter(int(w) for w in winner[~known & accepted])),
                at_test_2pct=dict(tar=int(((winner==tx)&diagnostic).sum()), far=int((~known&diagnostic).sum())))


def two_strangers(streams,bank,meta,folds):
    """Explanatory common-threshold replay: J4 and J5 appear in neither fitting nor calibration."""
    rx=6
    assert folds["4"]["models"]==folds["5"]["models"] and folds["4"]["training_tx_and_rx"]==[1,2,3]
    cal=[r for r in meta if r["role"]=="local" and r["tx"]==3]
    assert len(cal)==60 and max(r["source"] for r in cal)<=20
    spec={}
    for method,file in folds["4"]["models"].items():
        state=torch.load(OUT/file["file"],weights_only=True)
        pred=predict(method,state,bank,prior.material(streams,cal))
        threshold=prior.cut(pred,np.ones(len(cal),dtype=bool))
        spec[method]=dict(file=file,cut=threshold,cal_false=sum(r["accept"] for r in pack(cal,pred,threshold,rx,45,method)))
    save("two_unknown_frozen.json",dict(rx=rx,held=[4,5],cal_tx=3,calibration=[(r["id"],r["block"]) for r in cal],methods=spec))
    spec=prior.cap.read_json(OUT/"two_unknown_frozen.json")["methods"]
    rows=[r for r in meta if r["role"] in ("test","extra_unknown") and r["tx"] in (1,2,4,5)]
    assert min(r["source"] for r in rows)>20
    results={}
    for method,v in spec.items():
        state=torch.load(OUT/v["file"]["file"],weights_only=True)
        pred=predict(method,state,bank,prior.material(streams,rows))
        decisions=pack(rows,pred,v["cut"],rx,45,method)
        results[method]={}
        for tx in (4,5):
            results[method][tx]=summarize([r for r in decisions if r["tx"] in (1,2,tx)])
    save("two_unknown_results.json",results)


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    OUT.mkdir(exist_ok=True)
    ref=prior.cap.read_json(prior.OUT/"frozen.json")
    assert prior.cap.sha(prior.paired.transfer.ARCHIVE)==ref["archive_sha256"]
    assert prior.cap.sha(prior.paired.LEDGER)==ref["ledger_sha256"]
    cal_file=prior.OUT/"calibration_events.jsonl"
    assert prior.cap.sha(cal_file)==ref["calibration_sha256"]
    cal_rows=prior.paired.load_rows(cal_file)
    meta=prior.read_target_meta()
    ledger={(int(r["rx_id"][1:]),int(r["tx_id"][1:]),r["source_position_1based"],r["round"]):r
            for r in prior.paired.load_rows(prior.paired.LEDGER)}
    frozen=dict(seed=SEED,steps=STEPS,archive_sha256=ref["archive_sha256"],ledger_sha256=ref["ledger_sha256"],
                calibration_manifest_sha256=ref["calibration_sha256"],folds={})
    calibration,events,results=[],[],[]
    with ZipFile(prior.paired.transfer.ARCHIVE) as archive:
        streams=prior.Streams(archive)
        banks={rx:prior.previous.registration(ledger,streams,rx,"spread") for rx in meta}
        fitted={}
        for held,(devices,_) in prior.IDENTITIES.items():
            assert held not in devices
            fold=dict(training_tx_and_rx=devices,models={},sites={})
            frozen["folds"][held]=fold
            for method in METHODS:
                key=(devices,method)
                if key not in fitted:
                    state=fit(streams,devices,method)
                    file=OUT/("J"+"".join(map(str,devices))+"_"+method+".pt")
                    torch.save(state,file)
                    fitted[key]=dict(file=file.name,sha256=prior.cap.sha(file))
                fold["models"][method]=fitted[key]
            for rx,(gallery,manifest) in banks.items():
                local=[r for r in cal_rows if r["method"]=="legacy" and r["held"]==held and r["rx"]==rx]
                if not local:
                    continue
                labels=np.array([r["tx"] for r in local])
                assert len(local)==60 and not np.isin(labels,[1,2,held]).any()
                assert len({(r["tx"],r["block"]) for r in local})==60
                frames=prior.material(streams,local)
                site=dict(gallery=manifest,thresholds={})
                fold["sites"][rx]=site
                for method,file in fold["models"].items():
                    state=torch.load(OUT/file["file"],weights_only=True)
                    pred=predict(method,state,gallery,frames)
                    cuts=[prior.cut(pred,labels==t) for t in set(labels)]
                    threshold=max((c for c in cuts if c is not None),default=None)
                    site["thresholds"][method]=threshold
                    rows=pack(local,pred,threshold,rx,held,method)
                    assert all(sum(r["accept"] for r in rows if r["tx"]==t)<=sum(labels==t)//50 for t in set(labels))
                    calibration.extend(rows)
            print("Calibrated held TX",held,flush=True)
        save("frozen.json",frozen)
        as_jsonl("calibration.jsonl",calibration)
        frozen=json.loads((OUT/"frozen.json").read_text(encoding="utf8"))
        two_strangers(streams,banks[6][0],meta[6],frozen["folds"])
        for h,fold in frozen["folds"].items():
            held=int(h)
            for site_id,site in fold["sites"].items():
                rx=int(site_id)
                test=[r for r in meta[rx] if r["role"] in ("test","extra_unknown") and r["tx"] in (1,2,held)]
                assert min(r["source"] for r in test)>20 and len({r["id"] for r in test})==len(test)
                refs={(r["tx"],r["block"]) for r in site["gallery"]}
                assert all((r["tx"],r["block"]) not in refs for r in test)
                x=prior.material(streams,test)
                for method,file in fold["models"].items():
                    assert prior.cap.sha(OUT/file["file"])==file["sha256"]
                    state=torch.load(OUT/file["file"],weights_only=True)
                    pred=predict(method,state,banks[rx][0],x)
                    rows=pack(test,pred,site["thresholds"][method],rx,held,method)
                    events.extend(rows)
                    results.append(dict(held=held,rx=rx,method=method,**summarize(rows)))
        save("quality.json",quality(streams,meta))
    old=defaultdict(list)
    for r in prior.paired.load_rows(prior.OUT/"events.jsonl"):
        old[r["rx"],r["held"],r["method"]].append(r)
    new=defaultdict(list)
    for r in events:
        new[r["rx"],r["held"],r["method"]].append(r["id"])
    for (rx,held,name),rows in old.items():
        assert sorted(new[rx,held,"gabor"])==sorted(r["id"] for r in rows)
        results.append(dict(held=held,rx=rx,method=name,**summarize(rows)))
    as_jsonl("events.jsonl",events)
    save("results.json",dict(frozen_sha256=prior.cap.sha(OUT/"frozen.json"),results=results))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
