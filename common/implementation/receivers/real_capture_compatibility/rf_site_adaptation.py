"""Receiver-local five-shot RF scores, calibrated on historical radios and applied to measured rounds."""
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

import evaluate as cap
import paired_symbol_verifier as symbol
import spectral_template_trial as spectral
from measured_review import ARCHIVE
from round_joint import LEDGER
from radio import inverse


HERE = Path(__file__).resolve().parent
OUT = HERE / "site_adaptation_results"
PILOT = cap.public_ltf()
BASIS, _ = np.linalg.qr(np.column_stack([np.roll(p,k) for p in (PILOT,PILOT.conj()) for k in range(-3,4)]))
PROFILES = {
    "network": ("embedding",),
    "spectrum": ("envelope","complex","detail"),
    "shape": ("envelope","complex","detail","taps","distortion"),
    "combined": ("embedding","envelope","complex","detail","taps","distortion","oscillator"),
}
HIST_ROSTER = (1,2,5)
FIRST = np.array([0,13,27,40,54])
BUDGET = .02


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


class Capture:
    def __init__(self,archive):
        self.archive=archive
        self.links={}
        _,self.identity=cap.load_backbones()
        lock=cap.read_json(HERE/"measured_components/rf.json")
        artifact=HERE.parent/"snr_operating_point/selected_gate.pt"
        assert cap.sha(artifact)==lock["projection_sha256"]
        self.matrix=torch.load(artifact,weights_only=True,map_location=cap.DEV)["projection"]
        self.limit=lock["limit"]
        self.cut=lock["base_cuts"]["projection"]

    def link(self,rx,tx):
        if (rx,tx) not in self.links:
            name=f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"
            self.links[rx,tx]=np.frombuffer(self.archive.read(name),"<c8").reshape(-1,128)
        return self.links[rx,tx]

    @torch.no_grad()
    def features(self,frames,registration=False):
        s=spectral.features(frames)
        y=symbol.features(frames)
        x=frames.astype(np.complex128).reshape(-1,2,64)
        seg=(x[:,0].conj()*x[:,1]).sum(1)
        offset=np.angle(seg)
        # Relative phase slope between the two repeated symbols (sampling clock).
        unit=np.fft.fft(x)[:,:,symbol.ACTIVE]
        cross=unit[:,0].conj()*unit[:,1]
        cross/=np.maximum(abs(cross),1e-12)
        diff=cross[:,1:]*cross[:,:-1].conj()
        slope=np.angle(np.delete(diff,25,axis=1).mean(1))
        out={k:s[k] for k in ("envelope","complex","detail")}
        out.update({k:y[k].mean(1) for k in ("taps","distortion")})
        out["oscillator"]=np.column_stack([np.sin(offset),np.cos(offset),slope])
        embeddings,distances=[],[]
        for i in range(0,len(frames),64):
            raw,proj,_=cap.native_features(frames[i:i+64],PILOT,BASIS)
            embeddings.append(self.identity(raw if registration else proj).cpu().numpy())
            distances.append((torch.view_as_real(inverse(raw)).flatten(1)@self.matrix).cpu().numpy())
        out["embedding"]=np.concatenate(embeddings)
        out["review"]=np.concatenate(distances)
        return out


def class_evidence(refs,q,scale):
    """Distances relative to within- and between-template variation in this receiver."""
    q=q/scale
    lib=np.stack(refs)/scale
    center=np.median(lib,axis=1)
    variance=np.median((lib-center[:,None])**2,axis=(0,1))
    variance=.5+.5*variance
    centerdiff=(center[1]-center[0])/np.sqrt(variance)
    between=np.mean(centerdiff**2)
    delta=(q[:,None]-center)/np.sqrt(variance)
    d=(delta**2).mean(-1)
    loo=(lib-np.stack([np.median(np.delete(lib,i,axis=1),axis=1) for i in range(5)],axis=1))/np.sqrt(variance)
    within=np.median((loo**2).mean(-1),axis=1)
    denom=.25+.5*within+.5*within.mean()
    dist=np.log1p(d/denom)
    ratio=np.log((d+.05*denom)/(d[:,::-1]+.05*denom[::-1]))
    # The local discriminant downweights variation orthogonal to the identity separation.
    axial=abs(np.mean(delta*centerdiff,axis=-1))/(.15+between)
    local_reliability=between/(between+.5+within.mean())
    return np.stack([dist,ratio,np.log1p(axial),dist*local_reliability,ratio*local_reliability],axis=-1)


def design(galleries,query,scales):
    views={k:class_evidence([r[k] for r in galleries],query[k],scales[k]) for k in scales}
    centers=np.stack([r["review"].mean(0) for r in galleries])
    d2=((query["review"][:,None]-centers)**2).sum(-1)
    return views,d2


def concat(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def historical(reader):
    bank={}
    scale_rows=defaultdict(list)
    for rx,tx in itertools.product((3,4),HIST_ROSTER):
        link=reader.link(rx,tx)
        refs=[FIRST]+[np.linspace(start,start+54,5,dtype=int) for start in
                       (int(.045*len(link)),int(.10*len(link)),int(.13*len(link)))]
        galleries=[reader.features(link[idx],True) for idx in refs]
        query={}
        for tag,(lo,hi) in {"train":(.18,.40),"dev":(.46,.66),"cal":(.72,.96)}.items():
            starts=np.linspace(int(len(link)*lo),int(len(link)*hi)-3,128,dtype=int)
            idx=(starts[:,None]+np.arange(3)).flatten()
            assert len(np.unique(idx))==len(idx) and idx.min()>refs[-1][-1]
            query[tag]=reader.features(link[idx])
        bank[rx,tx]=galleries,query
        for k,row in query["train"].items():
            if k!="review":
                scale_rows[k].append(abs(row-np.median(row,axis=0)))
    scales={k:np.maximum(np.median(np.concatenate(v),axis=0)*1.4826,1e-5) for k,v in scale_rows.items()}
    episodes=defaultdict(list)
    for rx in (3,4):
        for roster in itertools.combinations(HIST_ROSTER,2):
            outsider=next(t for t in HIST_ROSTER if t not in roster)
            order=(*roster,outsider)
            for tag in ("train","dev","cal"):
                q=concat([bank[rx,t][1][tag] for t in order])
                labels=np.repeat([0,1,-1],len(q["embedding"])//3)
                for j in (range(4) if tag=="train" else (0,)):
                    views,d2=design([bank[rx,t][0][j] for t in roster],q,scales)
                    episodes[tag].append((views,d2,labels))
    return scales,episodes


def model_input(views,profile):
    return np.concatenate([views[k] for k in PROFILES[profile]],axis=-1)


def train(sets,profile):
    x=np.concatenate([model_input(v,profile).reshape(len(y)*2,-1) for v,_,y in sets])
    target=np.concatenate([(y[:,None]==np.arange(2)).flatten() for _,_,y in sets])
    norm=np.maximum(np.std(x,axis=0),.1)
    center=np.mean(x,axis=0)
    x=(x-center)/norm
    weight=np.where(target,.5/target.sum(),.5/(~target).sum())
    def objective(theta):
        w,b=theta[:-1],theta[-1]
        logits=x@w+b
        diff=(expit(logits)-target)*weight
        loss=np.dot(weight,np.logaddexp(0,logits)-target*logits)+.0005*(w@w)
        return loss,np.r_[x.T@diff+.001*w,diff.sum()]
    fit=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":400})
    if not fit.success: raise ValueError(fit.message)
    w=fit.x[:-1]/norm
    return dict(profile=profile,w=w.tolist(),bias=float(fit.x[-1]-w@center))


def predict(model,views,d2,limit,n):
    scores=model_input(views,model["profile"])@np.array(model["w"])+model["bias"]
    s=np.median(scores[:,:n,:],axis=1)
    d=np.median(d2[:,:n,:],axis=1)
    winner=s.argmax(1)
    pair=np.arange(len(s)),winner
    # Select a unique identity first, then apply the unchanged distance veto.
    score=s[pair]+model["margin"]*abs(s[:,0]-s[:,1])
    valid=(s[:,0]!=s[:,1])&(d[pair]<=limit)
    return score,winner,valid


def prepared(sets):
    for v,d,y in sets:
        yield {k:z.reshape(-1,3,2,z.shape[-1]) for k,z in v.items()},d.reshape(-1,3,2),y[::3]


def threshold(pred,label,risk):
    score,_,valid=pred
    neg=label<0
    values=np.sort(score[neg&valid])[::-1]
    budget=int(neg.sum()*risk)
    return float(values[budget]) if len(values)>budget else -1e6


def calibrate(model,sets,limit,n):
    pairs=[(predict(model,v,d,limit,n),y) for v,d,y in prepared(sets)]
    # Require the nominal risk bound for each historical receiver and each
    # historical choice of unknown transmitter, rather than just their average.
    cut=max(threshold(pred,y,BUDGET) for pred,y in pairs)
    tariffs=[]
    for (s,w,valid),y in pairs:
        tariffs.append(np.mean(((s>cut)&valid&(w==y))[y>=0]))
    return cut, [float(min(tariffs)),float(np.mean(tariffs))]


def freeze(reader):
    scales,episodes=historical(reader)
    models={p:train(episodes["train"],p) for p in PROFILES}
    policies={}
    for n in (1,3):
        for family,profiles in {"joint":["network","combined"],"shape_control":["spectrum","shape"]}.items():
            trials=[]
            for profile,margin in itertools.product(profiles,(0.,.5)):
                m=dict(models[profile],margin=margin)
                _,metric=calibrate(m,episodes["dev"],reader.limit,n)
                trials.append((metric,m))
            metric,m=max(trials,key=lambda item:item[0])
            cut,cal=calibrate(m,episodes["cal"],reader.limit,n)
            policies[f"{family}_{n}"]=dict(m,cut=cut,dev=metric,cal=cal)
    spec=dict(risk=BUDGET,receivers=[3,4],historical_transmitters=HIST_ROSTER,limit=reader.limit,
              scales={k:v.tolist() for k,v in scales.items()},policies=policies,archive_sha256=cap.PLAN["archive_sha256"])
    save(OUT/"frozen.json",spec)
    return spec


def original(gallery,query,limit,cut):
    r=[torch.as_tensor(x["embedding"],device=cap.DEV) for x in gallery]
    anchors=torch.stack(r)
    s,w,valid=cap.identity_scores(torch.as_tensor(query["embedding"],device=cap.DEV),anchors,"satiq")
    centers=np.stack([x["review"].mean(0) for x in gallery])
    w=w.cpu().numpy()
    d2=((query["review"]-centers[w])**2).sum(-1)
    return s.cpu().numpy(),w,valid.cpu().numpy()&(d2<=limit)


def summarize(rows):
    valid=[r for r in rows if r["known"]]
    unk=[r for r in rows if not r["known"]]
    correct=[r for r in valid if r["accept"] and r["tx"]==r["winner"]]
    return dict(legal=len(valid),unknown=len(unk),identified=sum(r["tx"]==r["winner"] for r in valid),
                tar=len(correct),far=sum(r["accept"] for r in unk),joint=sum(r["image_ok"] for r in correct))


def evaluate(reader,spec):
    book=[json.loads(l) for l in (HERE/"round_joint_results/events.jsonl").read_text().splitlines()]
    reference={r["id"]:r for r in book}
    ledger=[json.loads(l) for l in LEDGER.read_text(encoding="utf8").splitlines()]
    qc=cap.read_json(HERE/"round_joint_results/results.json")["image_mse_max"]
    scales={k:np.array(v) for k,v in spec["scales"].items()}
    by_id={r["attempt_id"]:r for r in ledger}
    eventsets=defaultdict(list)
    all_anchors={}
    for rx in (5,6):
        queries,events=[],[]
        reg={"first":[],"reserved":[]}
        for tx in (1,2,3,4):
            link=reader.link(rx,tx)
            rows=[r for r in book if (r["rx"],r["tx"])==(rx,tx)]
            starts=np.array([r["rf_block"] for r in rows])
            assert all(by_id[r["id"]]["rf_block_stop_exclusive"]>=r["rf_block"]+3 for r in rows)
            if tx<=2:
                registration=sorted((r for r in ledger if r["rx_id"]==f"J{rx}" and r["tx_id"]==f"J{tx}" and
                                      r["source_position_1based"]==1),key=lambda r:r["rf_block_start"])
                if len(registration)>=5:
                    spaced=np.array([registration[i]["rf_block_start"] for i in np.linspace(0,len(registration)-1,5,dtype=int)])
                else:
                    spaced=FIRST
                for tag,idx in (("first",FIRST),("reserved",spaced)):
                    assert len(set(idx))==5 and max(idx)<min(starts)
                    all_anchors[f"{tag}/{rx}/{tx}"]=idx.tolist()
                    reg[tag].append(reader.features(link[idx],True))
            queries.append(reader.features(link[(starts[:,None]+np.arange(3)).flatten()]))
            events+=rows
        q=concat(queries)
        for tag,reg_set in reg.items():
            v,d=design(reg_set,q,scales)
            v={k:x.reshape(-1,3,2,x.shape[-1]) for k,x in v.items()}
            d=d.reshape(-1,3,2)
            pred=original(reg_set,{k:x[::3] for k,x in q.items()},reader.limit,reader.cut)
            rules={"original":(pred,reader.cut)}
            for name,model in spec["policies"].items():
                rules[name]=predict(model,v,d,reader.limit,int(name[-1])),model["cut"]
            for name,((s,w,valid),cut) in rules.items():
                for r,score,index,ok in zip(events,s,w,valid):
                    who=int(index)+1
                    accept=bool(ok and score>cut)
                    if tag=="first" and name=="original":
                        assert (who,accept)==(r["winner"],r["accepted"])
                    good=r["image_metrics"]["diffusion_obs16"]["mse"]<=qc if r["known"] else False
                    eventsets[f"{tag}/{name}"].append(dict(id=r["id"],rx=rx,tx=r["tx"],known=r["known"],image_ok=good,
                                                       score=float(score),winner=who,eligible=bool(ok),accept=accept))
    outcome={}
    for name,rows in eventsets.items():
        assert len(rows)==len(reference)==len({r["id"] for r in rows}) and set(reference)=={r["id"] for r in rows}
        outcome[name]={key:summarize([r for r in rows if rx is None or r["rx"]==rx])
                       for key,rx in (("all",None),("J5",5),("J6",6))}
        s=np.array([r["score"] for r in rows]); v=np.array([r["eligible"] for r in rows])
        y=np.array([r["tx"]-1 if r["known"] else -1 for r in rows])
        cut=threshold((s,None,v),y,15/sum(y<0))
        outcome[name]["roc_15"]=summarize([dict(r,accept=r["eligible"] and r["score"]>cut) for r in rows])
    save(OUT/"results.json",dict(frozen_sha256=cap.sha(OUT/"frozen.json"),galleries=all_anchors,methods=outcome))
    with (OUT/"events.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["method",*next(iter(eventsets.values()))[0]])
        writer.writeheader()
        for k,rows in eventsets.items(): writer.writerows(dict(method=k,**r) for r in rows)
    print(json.dumps(outcome,indent=1),flush=True)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    assert cap.sha(ARCHIVE)==cap.PLAN["archive_sha256"]
    with ZipFile(ARCHIVE) as z:
        reader=Capture(z)
        freeze(reader)
        evaluate(reader,cap.read_json(OUT/"frozen.json"))


if __name__=="__main__":
    main()
