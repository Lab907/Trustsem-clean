"""Chronological receiver calibration using additional, explicitly budgeted verified preambles."""
import csv
import itertools
import json
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
import torch
from scipy.spatial.distance import cdist

import rf_site_adaptation as base
from measured_review import ARCHIVE


OUT=base.OUT/"local_calibration"
PROFILES={"embedding":("embedding",),
          "channel":("envelope","complex","detail"),
          "combined":("embedding","envelope","complex","detail","taps","distortion"),
          "hardware":("embedding","taps","distortion","oscillator")}


def early(reader,rx,tx):
    link=reader.link(rx,tx)
    enrolled=base.cap.positions(len(link),(.02,.07),5)
    extra=base.cap.positions(len(link),(.08,.145),16)
    checked=base.cap.positions(len(link),(.15,.20),16)
    assert len(set(np.r_[enrolled,extra,checked]))==37
    return (reader.features(link[enrolled],True),reader.features(link[extra],True),
            reader.features(link[checked]),[i.tolist() for i in (enrolled,extra,checked)])


def score_views(banks,checks,q,scales):
    # Form all class scores without any query labels. Match to several neighbors
    # so a single unusual enrollment preamble cannot determine the outcome.
    all_q=base.concat([*checks,q])
    scores={}
    for k,scale in scales.items():
        b=[g[k]/scale for g in banks]
        c=all_q[k]/scale
        pooled=np.concatenate([a-np.median(a,axis=0) for a in b])
        variance=.5+.5*np.median(pooled**2,axis=0)
        diff=np.mean(b[1],axis=0)-np.mean(b[0],axis=0)
        diff/=np.sqrt(variance)
        # Receiver-specific direction connecting the two registered devices.
        direction=diff/(np.linalg.norm(diff)+1e-8)
        log_dist=[]
        for x in b:
            delta=(c-np.median(x,axis=0))/np.sqrt(variance)
            neighbors=cdist(c/np.sqrt(variance),x/np.sqrt(variance),"sqeuclidean")/c.shape[1]
            near=np.partition(neighbors,2,axis=1)[:,:3].mean(1)
            axial=np.abs(delta@direction)/np.sqrt(c.shape[1])
            log_dist.append(np.log(.005+near+.25*axial**2))
        s=-np.column_stack(log_dist)
        # The first 16+16 scores come only from verified local calibration packets.
        n=len(checks[0][k])
        normalized=[]
        for i in (0,1):
            genuine=s[i*n:(i+1)*n,i]
            other=s[(1-i)*n:(2-i)*n,i]
            g,o=np.median(genuine),np.median(other)
            dispersion=np.median(abs(genuine-g))+np.median(abs(other-o))
            spread=max(.30,dispersion,abs(g-o)*.35)
            normalized.append((s[2*n:,i]-(g+o)/2)/spread)
        scores[k]=np.column_stack(normalized).clip(-15,15)
    centers=np.stack([g["review"].mean(0) for g in banks])
    d2=((q["review"][:,None]-centers)**2).sum(-1)
    return scores,d2


def select(score,d2,profile,margin,n,limit,frames_per_query=3):
    s=np.mean([score[k] for k in PROFILES[profile]],axis=0)
    s=np.median(s.reshape(-1,frames_per_query,2)[:,:n],axis=1)
    d=np.median(d2.reshape(-1,frames_per_query,2)[:,:n],axis=1)
    who=s.argmax(1)
    ix=np.arange(len(s)),who
    return s[ix]+margin*abs(s[:,0]-s[:,1]),who,(s[:,0]!=s[:,1])&(d[ix]<=limit)


def banks_for(refs,roster,use_extra):
    banks=[base.concat(refs[t][:2]) if use_extra else refs[t][0] for t in roster]
    return banks,[refs[t][2] for t in roster]


def hist_panels(reader,scales):
    sets={"dev":[],"cal":[]}
    for rx in (3,4):
        support={t:early(reader,rx,t) for t in base.HIST_ROSTER}
        for tag,span in (("dev",(.40,.64)),("cal",(.72,.96))):
            queries={}
            for tx in base.HIST_ROSTER:
                data=reader.link(rx,tx)
                ids=base.cap.positions(len(data),span,128)
                queries[tx]=reader.features(data[(ids[:,None]+np.arange(3)).flatten()])
            for roster in itertools.combinations(base.HIST_ROSTER,2):
                outsider=next(tx for tx in base.HIST_ROSTER if tx not in roster)
                q=base.concat([queries[tx] for tx in (*roster,outsider)])
                y=np.repeat([0,1,-1],128)
                sets[tag].append(({extra:score_views(*banks_for(support,roster,extra),q,scales)
                                           for extra in (False,True)},y))
    return sets


def threshold_for(sets,extra,profile,margin,n,limit):
    panels=[(select(*v[extra],profile,margin,n,limit),y) for v,y in sets]
    cut=max(base.threshold(pred,y,base.BUDGET) for pred,y in panels)
    rates=[float(np.mean(((s>cut)&ok&(w==y))[y>=0])) for (s,w,ok),y in panels]
    return cut,[min(rates),float(np.mean(rates))]


def freeze(reader,scales):
    sets=hist_panels(reader,scales)
    rules={}
    for extra,n in itertools.product((False,True),(1,3)):
        choices=[]
        for profile,margin in itertools.product(("embedding","combined","hardware"),(0,.5)):
            _,metric=threshold_for(sets["dev"],extra,profile,margin,n,reader.limit)
            choices.append((metric,profile,margin))
        metric,profile,margin=max(choices,key=lambda t:t[0])
        for family,p,m in (("rf",profile,margin),("shape_control","channel",0)):
            cut,cal=threshold_for(sets["cal"],extra,p,m,n,reader.limit)
            rules[f"{family}_{'21' if extra else '5'}_{n}"]=dict(extra=extra,n=n,profile=p,margin=m,
                                                   cut=cut,cal=cal)
    spec=dict(rules=rules,scales={k:v.tolist() for k,v in scales.items()},limit=reader.limit,
              budget=base.BUDGET,rx_historical=[3,4],archive_sha256=base.cap.sha(ARCHIVE))
    base.save(OUT/"frozen.json",spec)
    return spec


def run_panel(reader,scales,spec,receivers,roster,distractors,source_book=None):
    sets=defaultdict(list)
    gallery={}
    qi=base.cap.read_json(base.HERE/"round_joint_results/results.json")["image_mse_max"]
    for rx in receivers:
        refs={tx:early(reader,rx,tx) for tx in roster}
        gallery[rx]={tx:ref[-1] for tx,ref in refs.items()}
        qrows,meta=[],[]
        for tx in [*roster,*distractors[rx]]:
            stream=reader.link(rx,tx)
            if source_book is not None:
                rows=[r for r in source_book if (r["rx"],r["tx"])==(rx,tx) and r["rf_block"]>=int(.25*len(stream))]
                starts=np.array([r["rf_block"] for r in rows])
            else:
                starts=base.cap.positions(len(stream),(.26,.98),256)
                rows=[dict(id=f"{rx}-{tx}-{i}",rx=rx,tx=tx,known=tx in roster) for i in starts]
            assert starts.min()>int(.20*len(stream))+2 and min(np.diff(starts))>=3
            if tx in roster: assert not np.intersect1d(starts,np.concatenate(refs[tx][-1])).size
            qrows.append(reader.features(stream[(starts[:,None]+np.arange(3)).flatten()]))
            meta+=rows
        q=base.concat(qrows)
        views={extra:score_views(*banks_for(refs,roster,extra),q,scales) for extra in (False,True)}
        predictions={}
        for name,m in spec["rules"].items():
            pred=select(*views[m["extra"]],m["profile"],m["margin"],m["n"],reader.limit)
            predictions[name]=pred,m["cut"]
        recent_five=[refs[tx][0] for tx in roster]
        p=base.original(recent_five,{k:v[::3] for k,v in q.items()},reader.limit,reader.cut)
        predictions["original_spread_five"]=(p,reader.cut)
        for name,((s,w,v),cut) in predictions.items():
            for r,score,who,valid in zip(meta,s,w,v):
                ok_image=r["image_metrics"]["diffusion_obs16"]["mse"]<=qi if r.get("image_metrics") else False
                sets[name].append(dict(id=r["id"],rx=rx,tx=r["tx"],known=r["known"],image_ok=ok_image,
                                  winner=roster[int(who)],score=float(score),eligible=bool(valid),accept=bool(valid and score>cut)))
        if source_book is not None:
            for r in meta:
                ok_image=r["image_metrics"]["diffusion_obs16"]["mse"]<=qi if r["known"] else False
                sets["original_first"].append(dict(id=r["id"],rx=rx,tx=r["tx"],known=r["known"],image_ok=ok_image,
                                      winner=r["winner"],score=r["score"],eligible=r["accepted"],accept=r["accepted"]))
    out={}
    for name,rows in sets.items():
        out[name]={"all":base.summarize(rows),**{f"J{rx}":base.summarize([r for r in rows if r["rx"]==rx]) for rx in receivers}}
        if source_book is None:
            for counts in out[name].values(): del counts["joint"]
    return out,sets,gallery


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    frozen=base.cap.read_json(base.OUT/"frozen.json")
    scales={k:np.array(v) for k,v in frozen["scales"].items()}
    with ZipFile(ARCHIVE) as z:
        assert base.cap.sha(ARCHIVE)==frozen["archive_sha256"]
        reader=base.Capture(z)
        spec=freeze(reader,scales)
        book=[json.loads(l) for l in (base.HERE/"round_joint_results/events.jsonl").read_text().splitlines()]
        out,sets,gallery=run_panel(reader,scales,spec,[5,6],[1,2],{5:[3,4],6:[3,4]},book)
        stress,_,_=run_panel(reader,scales,spec,[1,2],[3,4],{1:[2,5],2:[1,5]})
        base.save(OUT/"results.json",dict(methods=out,galleries=gallery,alternate_roster=stress,
                  frozen_sha256=base.cap.sha(OUT/"frozen.json")))
        with (OUT/"events.csv").open("w",newline="",encoding="utf8") as f:
            wr=csv.DictWriter(f,fieldnames=["method",*sets["original_first"][0]])
            wr.writeheader()
            for key,rows in sets.items(): wr.writerows(dict(method=key,**r) for r in rows)
        for k,r in out.items(): print(k,[(v["tar"],v["far"]) for v in r.values()])


if __name__=="__main__":
    main()
