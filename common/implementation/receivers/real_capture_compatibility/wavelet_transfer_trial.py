"""Frozen historical band and gate selection on real, chronological Wi-Fi rounds."""
import csv
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample
from scipy.spatial.distance import cdist
import torch

import rf_site_adaptation as base
import rf_site_calibration as local
from measured_review import ARCHIVE
from radio import inverse, wave


OUT = Path(__file__).with_name("wavelet_transfer_results")
DEFAULT = tuple(base.cap.LOCK["rf_bands"])
REF = base.cap.LOCK["reference_bands"][1][0]
TRIPLES = list(itertools.combinations(range(8),3))
HIST = (1,2,5)
BUDGET = .02
SCALES = {k:np.array(v) for k,v in base.cap.read_json(local.OUT/"frozen.json")["scales"].items()}
LEGACY = base.cap.read_json(local.OUT/"frozen.json")["rules"]["rf_21_3"]


def key(bands):
    return "".join(map(str,bands))


def capped_delta(raw, fitted):
    difference=fitted-raw
    def rms(x):
        return x.square().mean((2,3),keepdim=True).clamp_min(1e-12).sqrt()
    return difference*(base.cap.LOCK["relative_rms_cap"]*rms(raw)/rms(difference)).clamp(max=1)


@torch.no_grad()
def coefficients(reader, frames):
    out=[]
    shape_keys=local.PROFILES["channel"]
    for start in range(0,len(frames),64):
        chunk=frames[start:start+64]
        raw,original,_=base.cap.native_features(chunk,base.PILOT,base.BASIS)
        lifted=inverse(raw)
        native=lifted[:,::4].cpu().numpy().astype(np.complex128)
        fitted=(native@base.BASIS.conj())@base.BASIS.T
        device=raw.device
        def packet(x):
            return wave(torch.as_tensor(x,dtype=torch.complex64,device=device))
        delta=capped_delta(raw,packet(resample(fitted,256,axis=1)))
        np.testing.assert_allclose((raw+delta)[:,DEFAULT].cpu().numpy(),original[:,DEFAULT].cpu().numpy(),atol=2e-6)
        delta[:,DEFAULT]=original[:,DEFAULT]-raw[:,DEFAULT]
        raw64=packet(native)
        shape=base.spectral.features(chunk)
        out.append(dict(raw256=raw.cpu().numpy(),delta256=delta.cpu().numpy(),raw64=raw64.cpu().numpy(),
                        delta64=capped_delta(raw64,packet(fitted)).cpu().numpy(),
                        review=(torch.view_as_real(lifted).flatten(1)@reader.matrix).cpu().numpy(),
                        **{k:shape[k] for k in shape_keys}))
    return base.concat(out)


@torch.no_grad()
def embedding(reader, blocks, bands, strength=1):
    output=[]
    for start in range(0,len(blocks["review"]),128):
        raw=torch.as_tensor(blocks["raw256"][start:start+128],device=base.cap.DEV).clone()
        if bands:
            delta=torch.as_tensor(blocks["delta256"][start:start+128],device=raw.device)
            raw[:,bands]+=strength*delta[:,bands]
        output.append(reader.identity(raw).cpu().numpy())
    return np.concatenate(output)


class Capture:
    def __init__(self,archive):
        self.reader=base.Capture(archive)
        self.cache={}

    def positions(self,rx,tx,span,n,width):
        stream=self.reader.link(rx,tx)
        starts=base.cap.positions(len(stream),span,n)
        assert np.diff(starts).min()>=width
        return (starts[:,None]+np.arange(width)).ravel()

    def block(self,rx,tx,name,indices):
        key=(rx,tx,name)
        if key not in self.cache:
            self.cache[key]=coefficients(self.reader,self.reader.link(rx,tx)[indices])
        return self.cache[key]

    def enrollment(self,rx,tx):
        a,b,c=[self.positions(rx,tx,span,n,1) for span,n in [((.02,.07),5),((.08,.145),16),((.15,.20),16)]]
        assert len(np.unique(np.r_[a,b,c]))==37
        return self.block(rx,tx,"bank",np.r_[a,b]),self.block(rx,tx,"check",c)


class Panel:
    def __init__(self,ds,rx,roster,blocks,labels,ids=None,image=None,senders=None):
        self.reader=ds.reader
        self.rx=rx
        self.roster=roster
        self.bank,self.check=map(list,zip(*(ds.enrollment(rx,t) for t in roster)))
        self.q=base.concat(blocks)
        self.labels=np.asarray(labels)
        self.ids=ids
        self.image=image
        self.senders=senders
        self.rbank=[{"embedding":embedding(ds.reader,b,()),"review":b["review"]} for b in self.bank]
        names=local.PROFILES["channel"]
        views,d2=local.score_views(self.bank,self.check,self.q,{k:SCALES[k] for k in names})
        _,self.shape_id,self.shape_valid=local.select(views,d2,"channel",0,3,ds.reader.limit)
        self.distance=np.median(d2.reshape(-1,3,2),axis=1)
        self.per_band={}

    def network(self,bands,strength=1):
        def transform(x):
            return {"embedding":embedding(self.reader,x,bands,strength),"review":x["review"]}
        views,d2=local.score_views(self.rbank,[transform(c) for c in self.check],transform(self.q),
                                   {"embedding":SCALES["embedding"]})
        s,w,v=local.select(views,d2,LEGACY["profile"],LEGACY["margin"],3,self.reader.limit)
        return s,w,v&self.shape_valid&(w==self.shape_id)

    def band_evidence(self,length,ref,projection):
        # Each row compares the same band's coefficients with each identity bank.
        # The reference is always taken from the measured residual before projection.
        cache_key=length,ref,projection
        if cache_key in self.per_band: return self.per_band[cache_key]
        def values(block):
            raw=block[f"raw{length}"].astype(np.float64)
            x=raw+block[f"delta{length}"]*projection
            if ref>=0:
                power=(raw**2).mean((2,3))
                denom=np.sqrt(power[:,ref]+.05*power.mean(1)+1e-12)
                x=x/denom[:,None,None,None]
            return x.reshape(len(raw),8,-1)
        banks=[values(b) for b in self.bank]
        queries=np.concatenate([values(c) for c in [*self.check,self.q]])
        d=np.empty((8,len(queries),2))
        for band in range(8):
            for j in (0,1):
                distances=cdist(queries[:,band],banks[j][:,band],"sqeuclidean")/queries.shape[-1]
                d[band,:,j]=np.partition(distances,4,axis=1)[:,:5].mean(axis=1)
        own=np.stack([np.median(d[:,j*16:(j+1)*16,j],axis=1) for j in (0,1)],axis=1)
        floor=.25*np.median(own,axis=1,keepdims=True)+1e-12
        scaled=np.log((d+floor[:,None])/(own+floor)[:,None])
        self.per_band[cache_key]=scaled
        return scaled

    def readout(self,bands,ref,length,projection):
        # Fit a small genuine-score distribution using the 16 held-out examples
        # per identity. Numerical scale and number of inputs stay fixed for all triples.
        selected=self.band_evidence(length,ref,projection)[list(bands)]
        x=selected.mean(axis=0)
        d=[]
        for j in (0,1):
            c=x[16*j:16*(j+1)]
            center=np.median(c,axis=0)
            dev=c-center
            cov=dev.T@dev/15
            reg=.35*cov+.65*np.diag(np.diag(cov))+(.02+.15*np.median(np.diag(cov)))*np.eye(2)
            delta=x[32:]-center
            d.append(np.einsum("ij,jk,ik->i",delta,np.linalg.inv(reg),delta)/2)
        dist=np.median(np.column_stack(d).reshape(-1,3,2),axis=1)
        who=dist.argmin(axis=1)
        valid=(dist[:,0]!=dist[:,1])&(self.distance[np.arange(len(who)),who]<=self.reader.limit)
        return -np.log(.05+dist.min(axis=1)),who,valid


def history(ds,tag,span,n):
    panels=[]
    for rx in (3,4):
        data={t:ds.block(rx,t,tag,ds.positions(rx,t,span,n,3)) for t in HIST}
        for pair in itertools.combinations(HIST,2):
            outsider=next(t for t in HIST if t not in pair)
            panels.append(Panel(ds,rx,pair,[data[t] for t in (*pair,outsider)],np.repeat([0,1,-1],n)))
    return panels


def call(panel,config):
    if config["type"]=="network":
        return panel.network(tuple(config["bands"]),config.get("strength",1))
    return panel.readout(tuple(config["bands"]),config["reference"],config["length"],config["projection"])


def operating_point(panels,config,risk=BUDGET):
    predictions=[call(panel,config) for panel in panels]
    cut=max(base.threshold(p,y.labels,risk) for p,y in zip(predictions,panels))
    rates=[]; identification=[]; false=[]
    for (s,w,v),panel in zip(predictions,panels):
        y=panel.labels
        accept=v&(s>cut)
        rates.append(float(np.mean((accept&(w==y))[y>=0])))
        identification.append(float(np.mean(w[y>=0]==y[y>=0])))
        false.append(float(accept[y<0].mean()))
    return dict(cut=cut,worst_tar=min(rates),mean_tar=float(np.mean(rates)),
                mean_id=float(np.mean(identification)),worst_far=max(false))


def network(bands,strength=1):
    return dict(type="network",bands=bands,strength=strength)


def readout(bands,reference,length=256,projection=1):
    return dict(type="readout",bands=bands,reference=reference,length=length,projection=projection)


def freeze(ds):
    dev=history(ds,"dev",(.41,.65),96)
    candidates={}
    def search(name,options):
        rows=[(config,operating_point(dev,config)) for config in options]
        def objective(row):
            metric=row[1]
            return metric["worst_tar"],metric["mean_tar"],metric["mean_id"]
        config,metrics=max(rows,key=objective)
        candidates[name]=config
        return [dict(config=c,**m) for c,m in rows]
    search_rows={}
    candidates["legacy"]=network(DEFAULT)
    search_rows["projection_bands"]=search("projection_bands",[network(t) for t in TRIPLES])
    b=candidates["projection_bands"]["bands"]
    search_rows["projection_strength"]=search("projection_strength",[network(b,a) for a in (1,.5,0)])
    candidates["readout_default"]=readout(DEFAULT,REF)
    search_rows["readout_band_only"]=search("readout_band_only",[readout(t,REF) for t in TRIPLES])
    search_rows["readout_ref_only"]=search("readout_ref_only",[readout(DEFAULT,r) for r in range(-1,8)])
    search_rows["readout_grid"]=search("readout_grid",[readout(t,r) for r in range(-1,8) for t in TRIPLES])
    # Search the native length independently to avoid assuming the same band numbers
    # retain the same physical meaning after interpolation.
    search_rows["readout_native"]=search("readout_native",[readout(t,r,64) for r in range(-1,8) for t in TRIPLES])
    chosen=max((max(v,key=lambda a:(a["worst_tar"],a["mean_tar"],a["mean_id"])) for k,v in search_rows.items()
                if k in ("readout_native","readout_grid")),key=lambda a:(a["worst_tar"],a["mean_tar"],a["mean_id"]))
    cfg=chosen["config"]
    search_rows["readout_strength"]=search("readout_strength",[dict(cfg,projection=v) for v in (1,.5,0)])
    base.save(OUT/"development.json",search_rows)
    del dev
    calibration=history(ds,"cal",(.69,.98),256)
    policies={}
    for name,config in candidates.items():
        policies[name]=dict(config=config,**operating_point(calibration,config))
    policies["legacy_original_gate"]=dict(policies["legacy"],cut=LEGACY["cut"])
    frozen=dict(policies=policies,feature_development_receivers=[3,4],historical_transmitters=HIST,
                calibration_target=BUDGET,archive_sha256=base.cap.PLAN["archive_sha256"],
                primary_network="projection_strength",primary_readout="readout_strength",
                nominal_reference=REF,calibration_span=[.69,.98],development_span=[.41,.65],
                registration_frames=21,verified_calibration_frames=16,query_frames=3)
    base.save(OUT/"frozen.json",frozen)
    for name,x in policies.items(): print(name,x["config"],round(x["cut"],5),flush=True)


def measurement(ds,rx,book,ledger):
    roster=(1,2) if rx in (5,6) else (3,4)
    unknown={5:(3,4),6:(3,4),1:(2,5),2:(1,5)}[rx]
    q=[]; labels=[]; events=[]; image=[]; senders=[]
    mse=base.cap.read_json(base.HERE/"round_joint_results/results.json")["image_mse_max"]
    for t in (*roster,*unknown):
        data=ds.reader.link(rx,t)
        if rx in (5,6):
            items=[r for r in book if (r["rx"],r["tx"])==(rx,t) and r["rf_block"]>=int(.25*len(data))]
            starts=np.array([r["rf_block"] for r in items])
            assert all(ledger[r["id"]]["rf_block_start"]==r["rf_block"] and
                       len(set(ledger[r["id"]]["frame_ids_receive_order"][:3]))==3 for r in items)
            events.extend([r["id"] for r in items])
            image.extend([r["known"] and r["image_metrics"]["diffusion_obs16"]["mse"]<=mse for r in items])
        else:
            starts=base.cap.positions(len(data),(.26,.98),256)
            events.extend(f"J{rx}-J{t}-{i}" for i in starts)
            image.extend([False]*len(starts))
        assert min(np.diff(starts))>=3 and starts.min()>.20*len(data)+2
        q.append(ds.block(rx,t,"test",(starts[:,None]+np.arange(3)).ravel()))
        labels.extend([roster.index(t) if t in roster else -1]*len(starts))
        senders.extend([t]*len(starts))
    return Panel(ds,rx,roster,q,labels,events,np.array(image),np.array(senders))


def counts(panel,pred,cut,mask=None):
    s,w,v=pred
    y=panel.labels
    keep=np.ones(len(y),bool) if mask is None else mask
    legal=(y>=0)&keep; unknown=(y<0)&keep
    accept=v&(s>cut)
    ok=legal&(w==y)&accept
    result=dict(legal=int(legal.sum()),unknown=int(unknown.sum()),identified=int((legal&(w==y)).sum()),
                eligible_correct=int((legal&(w==y)&v).sum()),tar=int(ok.sum()),far=int((unknown&accept).sum()))
    if panel.rx in (5,6): result["joint"]=int((ok&panel.image).sum())
    result["unknown_by_tx"]={str(t):[int((accept&unknown&(panel.senders==t)).sum()),int((unknown&(panel.senders==t)).sum())]
                             for t in np.unique(panel.senders[unknown])}
    return result


def evaluate(ds):
    frozen=base.cap.read_json(OUT/"frozen.json")
    book=[json.loads(l) for l in (base.HERE/"round_joint_results/events.jsonl").read_text().splitlines()]
    ledger={r["attempt_id"]:r for r in map(json.loads,base.LEDGER.read_text(encoding="utf8").splitlines())}
    legacy_rows={r["id"]:r for r in csv.DictReader((local.OUT/"agreement_events.csv").open(encoding="utf8")) if r["n"]=="3"}
    results={}; local_results={}; records={}
    with (OUT/"events.csv").open("w",newline="",encoding="utf8") as file:
        wr=csv.writer(file)
        wr.writerow(["arm","rx","event","tx","known","winner","score","eligible","accepted","image_ok"])
        for rx in (5,6,1,2):
            p=measurement(ds,rx,book,ledger)
            # Optional local NEGATIVE calibration is charged separately and evaluated
            # ONLY on a different outsider. Each trial reuses exactly the same legal rounds.
            negatives={}
            if rx in (5,6):
                for t in ((3,4,5) if rx==6 else (3,4)):
                    ix=ds.positions(rx,t,(.08,.20),128,3)
                    q=ds.block(rx,t,"local_negative",ix)
                    negatives[t]=Panel(ds,rx,p.roster,[q],-np.ones(128,int))
            for name,spec in frozen["policies"].items():
                pred=call(p,spec["config"])
                s,w,v=pred
                cut=spec["cut"]
                accept=v&(s>cut)
                if name=="legacy_original_gate" and rx in (5,6):
                    ref=[legacy_rows[k] for k in p.ids]
                    assert np.array_equal(accept,[r["accept"]=="True" for r in ref])
                    assert np.array_equal(w+1,[int(r["winner"]) for r in ref])
                    np.testing.assert_allclose(s,[float(r["score"]) for r in ref],atol=.0002)
                roc=base.threshold(pred,p.labels,BUDGET)
                results.setdefault(name,{})[f"J{rx}"]=dict(frozen=counts(p,pred,cut),
                                                   diagnostic_test_at_2pct=counts(p,pred,roc),diagnostic_cut=roc)
                if rx in (5,6):
                    records.setdefault(name,[]).extend(zip(s,w,v,p.labels,p.image))
                for eid,tx,lab,who,z,valid,ok,good in zip(p.ids,p.senders,p.labels,w,s,v,accept,p.image):
                    wr.writerow([name,rx,eid,tx,lab>=0,p.roster[who],float(z),bool(valid),bool(ok),bool(good)])
                if name in ("legacy","projection_bands","readout_strength","readout_default"):
                    for t,cal_panel in negatives.items():
                        local_pred=call(cal_panel,spec["config"])
                        site_cut=base.threshold(local_pred,cal_panel.labels,BUDGET)
                        subset=(p.senders!=t)
                        local_results.setdefault(name,{}).setdefault(f"J{rx}",{})[f"negative_J{t}"]=dict(
                            cut=site_cut,historic=counts(p,pred,cut,subset),new=counts(p,pred,site_cut,subset),
                            calibration_far=int((local_pred[2]&(local_pred[0]>site_cut)).sum()))
            ds.cache={k:v for k,v in ds.cache.items() if k[0]!=rx}
    at9={}
    for name,rows in records.items():
        s,w,v,y,good=map(np.asarray,zip(*rows))
        cap=9
        limit=base.threshold((s,w,v),y,(cap+.01)/(y<0).sum())
        accept=v&(s>limit)
        ok=accept&(w==y)&(y>=0)
        at9[name]=dict(cut=limit,tar=int(ok.sum()),joint=int((ok&good).sum()),far=int((accept&(y<0)).sum()))
    base.save(OUT/"results.json",dict(methods=results,matched_nine_diagnostic=at9,extra_local_negatives=local_results,
                                      lock_sha256=base.cap.sha(OUT/"frozen.json")))
    for name,r in results.items():
        print(name,[(k,z["frozen"]["identified"],z["frozen"]["tar"],z["frozen"]["far"]) for k,z in r.items()],at9[name],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    assert base.cap.sha(ARCHIVE)==base.cap.PLAN["archive_sha256"]
    with ZipFile(ARCHIVE) as z:
        ds=Capture(z)
        freeze(ds)
        evaluate(ds)
