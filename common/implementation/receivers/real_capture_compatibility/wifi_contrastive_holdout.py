"""Cross-receiver positive pairs and within-receiver negatives, with device-held-out evaluation."""
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

import wifi_enrollment_adaptation as previous
from learned_preamble_metric import PairMetric
from radio import inverse


base, cap, paired = previous.base, previous.cap, previous.paired
OUT = paired.HERE / "wifi_contrastive_results"
STEPS = (40, 120, 240)
SEEDS = (1701, 2879)
MODES = ("uniform", "hard")
IDENTITIES = {3: ((1, 2, 4), 5), 4: ((1, 2, 3), 5), 5: ((1, 2, 3), 4)}


class Streams:
    def __init__(self, archive):
        self.archive, self.cache = archive, {}

    def link(self, rx, tx):
        if (rx,tx) not in self.cache:
            raw = self.archive.read(f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin")
            self.cache[rx,tx] = np.frombuffer(raw, "<c8").reshape(-1,128)
        return self.cache[rx,tx]

    def sample(self, rx, tx, bounds, n):
        link = self.link(rx,tx)
        return link[cap.positions(len(link), bounds, n)]


def inputs(frames):
    v = previous.spectral.features(frames)
    return np.column_stack([v[field] for field in previous.SHAPES])


def normalized(x, center, scale):
    return torch.as_tensor(np.clip((x-center)/scale,-8,8), dtype=torch.float32)


def train(links, seed, mode):
    data = np.stack(list(links.values()))
    center = np.median(data.reshape(-1,data.shape[-1]),axis=0)
    scale = np.maximum(1.4826 * np.median(abs(data-center),axis=(0,1)), 1e-5)
    bank = normalized(data,center,scale)
    batch = 16
    rx, tx = (torch.tensor(v).repeat_interleave(batch) for v in zip(*links))
    positive = (tx[:,None]==tx) & (rx[:,None]!=rx)
    negative = (tx[:,None]!=tx) & (rx[:,None]==rx)
    assert positive.sum(1).min() > 0 and negative.sum(1).min() >= 3
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PairMetric(data.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.003)
    snapshots, history = {}, []
    for step in range(1,max(STEPS)+1):
        indices = rng.integers(data.shape[1],size=(len(links),batch))
        z = model(bank[torch.arange(len(links))[:,None],indices].flatten(0,1))
        d = (1 - z @ z.T).clamp_min(0)
        dp = (d*positive).sum(1)/positive.sum(1)
        if mode == "hard":
            dn = d.masked_fill(~negative,torch.inf).topk(3,largest=False).values.mean(1)
            # Give currently close cross-device pairs more weight across receiver groups.
            weights = torch.softmax(-dn.detach()/.2,dim=0)
        else:
            dn = (d*negative).sum(1)/negative.sum(1)
            weights = torch.full_like(dn,1/len(dn))
        loss = (weights*(.12*F.softplus((dp-dn+.15)/.12)+.15*dp)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in STEPS:
            snapshots[step] = {k:v.detach().clone() for k,v in model.state_dict().items()}
            history.append(dict(step=step,loss=loss.item(),positive=dp.mean().item(),negative=dn.mean().item()))
    return snapshots, center, scale, history


def make_whitener(links):
    # Same two-view distance rule as the earlier RF adaptation, fitted within each outer fold.
    matrices = []
    for sl in (slice(0,52),slice(52,None)):
        x = np.vstack([a[:,sl]-np.median(a[:,sl],axis=0) for a in links.values()])
        scale = np.maximum(1.4826*np.median(abs(x),axis=0),1e-6)
        x = np.clip(x/scale,-4,4)
        vals, axes = np.linalg.eigh(x.T@x/len(x))
        matrices.append((axes/np.sqrt(.85*vals.clip(0)+.15))/scale[:,None])
    return matrices


@torch.no_grad()
def panel(receiver, supports, queries, replay):
    rf = receiver.receiver.rf
    sraw = cap.native_features(supports,base.PILOT,base.BASIS)[0]
    bank = rf(sraw).reshape(2,5,-1)
    projection = receiver.receiver.review_projection
    centers = (torch.view_as_real(inverse(sraw)).flatten(1) @ projection).reshape(2,5,-1).mean(1)
    gallery = receiver.gallery_conditions(supports,sraw) if replay else None
    top, winners, unique, reviews = [], [], [], []
    for lo in range(0,len(queries),64):
        chunk = queries[lo:lo+64]
        raw,proj,_ = cap.native_features(chunk,base.PILOT,base.BASIS)
        rank = cap.identity_scores(rf(proj),bank,"satiq")
        if replay:
            final,_ = receiver.receive(chunk,raw,proj,gallery,bank,receiver.receiver.thresholds[8],rank)
            assert all(torch.equal(a,b) for a,b in zip(final,rank))
            rank = final
        top.extend(rank[0].cpu().tolist())
        winners.extend(rank[1].cpu().tolist())
        unique.extend(rank[2].cpu().tolist())
        q = torch.view_as_real(inverse(raw)).flatten(1) @ projection
        reviews.extend(cdist(q.cpu().numpy(),centers.cpu().numpy(),"sqeuclidean"))
    return dict(bank=inputs(supports), x=inputs(queries), distance=np.maximum(-np.array(top),1e-8),
                winner=np.array(winners), valid=np.array(unique), review=np.array(reviews)<=receiver.receiver.review_limit)


def predictions(p, spec):
    n = len(p["x"])
    if spec["kind"]=="legacy":
        winner = p["winner"]
        score = -p["distance"]
        unique = p["valid"]
    else:
        logs = []
        if spec["kind"]=="wifi":
            for sl,white in zip((slice(0,52),slice(52,None)),spec["white"]):
                banks = (p["bank"][:,sl]@white).reshape(2,5,-1)
                q = p["x"][:,sl]@white
                logs.append(np.column_stack([previous.spectral.distances(b,q) for b in banks]))
        else:
            for net in spec["models"]:
                with torch.no_grad():
                    z = net(normalized(np.vstack((p["bank"],p["x"])),spec["center"],spec["scale"])).numpy()
                distances = np.maximum(1-z[10:]@z[:10].T,1e-8).reshape(n,2,5)
                logs.append(np.log(np.sort(distances,axis=2)[:,:,:2].mean(2)))
        d = np.mean(logs,axis=0)
        winner = d.argmin(1)
        unique = p["valid"] & (d[:,0]!=d[:,1])
        score = -.5*(d.min(1)+np.log(p["distance"]))
    return score,winner,unique & p["review"][np.arange(n),winner]


def cut(pred, mask):
    score,_,valid = pred
    finite = np.sort(score[mask & valid])[::-1]
    budget = mask.sum()//50
    return float(finite[budget]) if len(finite)>budget else None


def metrics(pred, y, threshold):
    s,w,v = pred
    accept = v if threshold is None else v & (s>threshold)
    legal = y>=0
    return dict(legal=int(legal.sum()),unknown=int((~legal).sum()),top=int((w==y).sum()),
                tar=int(((w==y)&accept).sum()),far=int((~legal&accept).sum())),accept


def validate(spec, panels):
    rows = []
    for rx, (a,ya,b,yb) in panels.items():
        threshold = cut(predictions(a,spec),ya<0)
        m,_ = metrics(predictions(b,spec),yb,threshold)
        rows.append(dict(rx=rx,cut=threshold,**m))
    far = max(r["far"]/r["unknown"] for r in rows)
    tars = [r["tar"]/r["legal"] for r in rows]
    return dict(per_rx=rows,worst_far=far,min_tar=min(tars),mean_tar=float(np.mean(tars)))


def preference(record):
    # Prefer feasible validation risk, then worst-site and mean genuine performance.
    return (-max(0,record["worst_far"]-.02),record["min_tar"],record["mean_tar"])


def restored(kind,state,center,scale):
    networks = []
    for weights in state:
        m = PairMetric(len(center))
        m.load_state_dict(weights)
        networks.append(m.eval())
    return dict(kind=kind,models=networks,center=center,scale=scale)


def develop(ds, receiver, held):
    devices, probe = IDENTITIES[held]
    assert held not in (*devices,probe) and probe not in devices
    links = {(rx,tx):inputs(ds.sample(rx,tx,(.02,.53),512)) for rx in devices for tx in devices if rx!=tx}
    dev = {}
    for rx in devices:
        roster = [t for t in devices if t!=rx]
        bank = np.vstack([ds.sample(rx,t,(.55,.60),5) for t in roster])
        chunks = []
        for span,n in [((.62,.74),128),((.77,.97),192)]:
            q = np.vstack([ds.sample(rx,t,span,n) for t in [*roster,probe]])
            chunks.extend([panel(receiver,bank,q,False),np.repeat([0,1,-1],n)])
        dev[rx] = chunks
    white = make_whitener(links)
    weights = dict(white=[torch.tensor(w) for w in white])
    choices = {}
    for kind, spec in [("legacy",dict(kind="legacy")),("wifi",dict(kind="wifi",white=white))]:
        choices[kind] = validate(spec,dev)
    training = {}
    for mode in MODES:
        histories = [train(links,s,mode) for s in SEEDS]
        center,scale = histories[0][1:3]
        trials = {}
        for step in STEPS:
            state = [h[0][step] for h in histories]
            trials[step] = validate(restored(mode,state,center,scale),dev)
        selected = max(STEPS,key=lambda step:preference(trials[step]))
        weights[mode] = [h[0][selected] for h in histories]
        choices[mode] = dict(trials[selected],step=selected)
        training[mode] = dict(candidates=trials,training_by_seed=[h[3] for h in histories])
    weights.update(center=torch.tensor(center),scale=torch.tensor(scale))
    path = OUT/f"held_J{held}.pt"
    torch.save(weights,path)
    selected = max(choices,key=lambda name:preference(choices[name]))
    return dict(train_tx=devices,train_rx=devices,development_unknown=probe,selected=selected,choices=choices,
                training=training,weights=path.name,sha256=cap.sha(path))


def load_specs(fold):
    filename = OUT/fold["weights"]
    assert cap.sha(filename)==fold["sha256"]
    w = torch.load(filename,map_location="cpu",weights_only=True)
    return {"legacy":dict(kind="legacy"),"wifi":dict(kind="wifi",white=[x.numpy() for x in w["white"]]),
            **{mode:restored(mode,w[mode],w["center"].numpy(),w["scale"].numpy()) for mode in MODES}}


def material(ds, rows):
    return np.stack([ds.link(r["rx"],r["tx"])[r["block"]] for r in rows])


def read_target_meta():
    # Read only archive coordinates and the offline image outcome, never scores from earlier trials.
    data = defaultdict(list)
    for r in paired.load_rows(previous.OUT/"events.jsonl"):
        if r["layout"]!="spread" or r["rx"] not in (5,6):
            continue
        keep = ("id","rx","tx","block","source","role","calibration_slot","image_ok")
        data[r["rx"]].append({k:r[k] for k in keep if k in r})
    return data


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    spec = cap.read_json(previous.OUT/"results.json")
    assert cap.sha(paired.transfer.ARCHIVE)==spec["archive_sha256"] and cap.sha(paired.LEDGER)==spec["ledger_sha256"]
    all_rows = read_target_meta()
    ledger = {(int(r["rx_id"][1:]),int(r["tx_id"][1:]),r["source_position_1based"],r["round"]):r
              for r in paired.load_rows(paired.LEDGER)}
    receiver = previous.MeasuredDiffusion(1701,base.PILOT)
    with ZipFile(paired.transfer.ARCHIVE) as archive:
        ds = Streams(archive)
        folds = {}
        calibration_events = []
        for held in IDENTITIES:
            fold = develop(ds,receiver,held)
            fold["site_cuts"] = {}
            for rx in (5,6):
                outsiders = {3,4} if rx==5 else {3,4,5}
                if held not in outsiders:
                    continue
                backgrounds = outsiders-{held}
                cal = [r for r in all_rows[rx] if r["role"]=="local" and r["tx"] in backgrounds
                       and (len(backgrounds)==1 or r["calibration_slot"] in (0,3))]
                labels = np.array([r["tx"] for r in cal])
                assert len(cal)==60 and held not in labels and max(r["source"] for r in cal)<=20
                bank,manifest = previous.registration(ledger,ds,rx,"spread")
                assert all(r["tx"] in (1,2) for r in manifest)
                p = panel(receiver,bank,material(ds,cal),True)
                thresholds = {}
                for name, model in load_specs(fold).items():
                    pred = predictions(p,model)
                    cuts = [cut(pred,labels==t) for t in sorted(backgrounds)]
                    limit = max((c for c in cuts if c is not None),default=None)
                    m, acc = metrics(pred,np.full(len(cal),-1),limit)
                    counts = {t:int(acc[labels==t].sum()) for t in sorted(backgrounds)}
                    assert all(counts[t] <= sum(labels==t)//50 for t in counts)
                    thresholds[name] = dict(limit=limit,background_false=counts)
                    for r,s,w,v,a in zip(cal,*pred,acc):
                        calibration_events.append(dict(id=r["id"],rx=rx,tx=r["tx"],block=r["block"],
                             held=held,method=name,score=float(s),winner=int(w)+1,eligible=bool(v),accept=bool(a)))
                fold["site_cuts"][rx] = dict(background_n=dict(Counter(labels.tolist())),thresholds=thresholds)
            folds[held] = fold
            print("Frozen unknown transmitter",held,fold["selected"],flush=True)
        frozen_file = OUT/"frozen.json"
        calibration_file = OUT/"calibration_events.jsonl"
        calibration_file.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in calibration_events),encoding="utf8")
        base.save(frozen_file,dict(folds=folds,seeds=SEEDS,steps=STEPS,training_per_link=512,
                                    archive_sha256=spec["archive_sha256"],ledger_sha256=spec["ledger_sha256"],
                                    review_limit=receiver.receiver.review_limit,feature_fields=previous.SHAPES,
                                    calibration_sha256=cap.sha(calibration_file)))
        frozen = cap.read_json(frozen_file)
        summaries, events = [], []
        for rx, rows in sorted(all_rows.items()):
            test = [r for r in rows if r["role"] in ("test","extra_unknown")]
            assert min(r["source"] for r in test)>20
            assert len({r["id"] for r in test}) == len(test)
            bank,_ = previous.registration(ledger,ds,rx,"spread")
            p = panel(receiver,bank,material(ds,test),True)
            tx = np.array([r["tx"] for r in test])
            for held,fold in frozen["folds"].items():
                held = int(held)
                if str(rx) not in fold["site_cuts"]:
                    continue
                mask = np.isin(tx,[1,2,held])
                subset = [r for r,take in zip(test,mask) if take]
                y = np.where(tx[mask]<=2,tx[mask]-1,-1)
                for name, model in load_specs(fold).items():
                    pred = tuple(v[mask] for v in predictions(p,model))
                    threshold = fold["site_cuts"][str(rx)]["thresholds"][name]["limit"]
                    m,acc = metrics(pred,y,threshold)
                    correct = acc & (pred[1]==y)
                    joint = int((correct & np.array([bool(r["image_ok"]) for r in subset])).sum())
                    summaries.append(dict(rx=rx,held=held,method=name,selected=fold["selected"]==name,
                                          joint=joint,cut=threshold,**m))
                    for r,s,w,v,a in zip(subset,*pred,acc):
                        events.append(dict(id=r["id"],rx=rx,tx=r["tx"],image_ok=r["image_ok"],held=held,
                                           method=name,score=float(s),winner=int(w)+1,eligible=bool(v),accept=bool(a)))
    base.save(OUT/"results.json",dict(frozen_sha256=cap.sha(frozen_file),results=summaries))
    (OUT/"events.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in events),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
