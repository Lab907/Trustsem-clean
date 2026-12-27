"""Five-reference open-set verification, using two symbols of each measured Wi-Fi frame."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import evaluate as capture
from measured_review import ARCHIVE

OUT = Path(__file__).resolve().parent / "paired_symbol_results"
PILOT = capture.public_ltf()
K = np.fft.fftfreq(64)*64
ACTIVE = np.r_[np.arange(-26,0),np.arange(1,27)]
P = np.fft.fft(PILOT)
POWER = abs(PILOT)**2
NONLINEAR = PILOT*(POWER-np.vdot(PILOT,PILOT*POWER).real/np.vdot(PILOT,PILOT).real)
DICTIONARY = np.column_stack([
    *[np.roll(PILOT,t) for t in range(-3,4)],
    *[np.roll(PILOT.conj(),t) for t in range(-1,2)],
    *[np.roll(NONLINEAR,t) for t in range(-1,2)], np.ones(64)])
PINV = np.linalg.pinv(DICTIONARY)
CORE = ("taps","distortion","magnitude")
VIEWS = {"shape":[CORE,("taps","magnitude"),("distortion","guard","phase")],
         "static_link":[CORE+("level",),("magnitude","level"),("distortion","level")]}


def save(name, obj):
    path=OUT/name
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def real_vector(x):
    return np.concatenate((x.real,x.imag),axis=-1)


def features(blocks):
    x=blocks.astype(np.complex128).reshape(-1,2,64)
    angle=np.angle((x[:,0].conj()*x[:,1]).sum(-1))
    x=x*np.exp(-1j*angle[:,None]*np.arange(128)/64).reshape(-1,2,64)
    spectrum=np.fft.fft(x)
    # Fit fractional timing on the mean preamble, with an eightfold delay grid.
    corr=spectrum.mean(1)*P.conj()
    padded=np.zeros((len(x),512),np.complex128)
    padded[:,K.astype(int)%512]=corr
    lag=np.abs(np.fft.ifft(padded)).argmax(1)/8
    spectrum*=np.exp(2j*np.pi*lag[:,None,None]*K/64)
    gain=(spectrum*P.conj()).sum(2,keepdims=True)/(np.abs(P)**2).sum()
    assert np.min(abs(gain))>1e-10
    norm=spectrum/gain
    coeff=np.fft.ifft(norm)@PINV.T
    amplitude=np.log(np.maximum(abs(norm[:,:,ACTIVE]/P[ACTIVE]),.02))
    amplitude-=amplitude.mean(-1,keepdims=True)
    level=10*np.log10(np.mean(np.abs(x)**2,axis=2,keepdims=True))
    guard=norm[:,:,np.arange(27,38)].reshape(len(x),2,11)
    out={"taps":real_vector(np.delete(coeff[:,:,:7],3,axis=2)),
         "distortion":real_vector(coeff[:,:,7:]),
         "magnitude":amplitude.reshape(-1,2,13,4).mean(-1),
         "guard":real_vector(guard)/64,
         "phase":np.broadcast_to(angle[:,None,None],(len(x),2,1)),
         "level":level}
    assert all(np.isfinite(v).all() for v in out.values())
    return out


class Samples:
    def __init__(self, archive):
        self.archive=archive
        self.raw={}
        self.cached={}

    def read(self, rx, tx, interval, count):
        key=(rx,tx,tuple(interval),count)
        if key not in self.cached:
            if (rx,tx) not in self.raw:
                self.raw[rx,tx]=np.frombuffer(self.archive.read(f"data/tx-J{tx}/rf/rx-J{rx}/lt.bin"),"<c8").reshape(-1,128)
            wave=self.raw[rx,tx]
            positions=capture.positions(len(wave),interval,count)
            self.cached[key]=(features(wave[positions]),positions)
        return self.cached[key]


def distance(reference, query):
    # Both halves of the query and all five registered frames come from the
    # same budget as the original receiver. Work on scale, not device IDs.
    mean_ref=reference.mean(1)
    center=mean_ref.mean(0)
    q=query.mean(1)
    mismatch=((q-center)**2).mean(-1)
    scatter=((mean_ref-center)**2).mean()
    noise=((query[:,0]-query[:,1])**2).mean(-1)/4
    nearest=np.sort(((q[:,None]-mean_ref)**2).mean(-1),axis=1)[:,:2].mean(1)
    cross=((query[:,0]-center)*(query[:,1]-center)).mean(-1)
    return np.stack((mismatch,nearest,scatter+np.zeros(len(q)),noise,cross),axis=-1)


def panel(dataset, receivers, roster, unknown, support, interval, count=256, anchor_pool=5, rng=None):
    blocks={}
    indices=[]
    for rx in receivers:
        anchors=[]
        for tx in roster:
            bank,idx=dataset.read(rx,tx,support,anchor_pool)
            take=np.arange(5) if rng is None else rng.choice(anchor_pool,5,replace=False)
            anchors.append({k:x[take] for k,x in bank.items()})
        for tx in roster+unknown[rx]:
            query,idx=dataset.read(rx,tx,interval,count)
            label=roster.index(tx) if tx in roster else -1
            indices.extend((rx,tx,int(i),label) for i in idx)
            for k,q in query.items():
                blocks.setdefault(k,[]).append(np.stack([distance(a[k],q) for a in anchors],axis=1))
    return ({k:np.concatenate(s) for k,s in blocks.items()},np.asarray(indices))


def inputs(data,view,floors):
    out=[]
    for k in view:
        mismatch,near,scatter,noise,cross=np.moveaxis(data[k],-1,0)
        floor=floors[k]
        # The second measure discounts repeat-inconsistent noise. A floor set on
        # historical positives protects nearly noiseless registration samples.
        positive=np.maximum(cross,0)
        out.extend(np.log1p(v) for v in (mismatch/floor,near/floor,
                      positive/(floor+.5*scatter+.5*noise),near/(floor+.5*scatter)))
    return np.stack(out,axis=-1)


def fit(data,meta,view,floors):
    x=inputs(data,view,floors).reshape(-1,len(view)*4)
    y=(meta[:,3,None]==np.arange(2)).flatten().astype(float)
    center=x.mean(0)
    scale=x.std(0).clip(.01)
    x=(x-center)/scale
    def objective(theta):
        w,b=theta[:-1],theta[-1]
        logit=b-x@w
        err=expit(logit)-y
        value=np.mean(np.logaddexp(0.,logit)-y*logit)+.02*(w@w)
        return value,np.r_[-x.T@err/len(y)+.04*w,err.mean()]
    n=x.shape[1]
    result=minimize(objective,np.zeros(n+1),jac=True,method="L-BFGS-B",bounds=[(0,None)]*n+[(None,None)])
    assert result.success
    return dict(view=view,center=center.tolist(),scale=scale.tolist(),weights=result.x.tolist())


def predict(model,data,floors,margin):
    x=inputs(data,model["view"],floors)
    x=(x-np.array(model["center"]))/np.array(model["scale"])
    w=np.asarray(model["weights"])
    s=w[-1]-x@w[:-1]
    winner=s.argmax(1)
    gap=abs(s[:,0]-s[:,1])
    confidence=s.max(1)+margin*gap
    return confidence,np.where(gap>0,winner,-2)


def threshold(scores,meta,cap):
    unknown=meta[:,3]<0
    ordered=np.sort(scores[unknown])[::-1]
    return float(ordered[int(len(ordered)*cap)])


def measure(pred,meta,cut):
    score,winner=pred
    known=meta[:,3]>=0
    correct=known&(winner==meta[:,3])
    accepted=(score>cut)&(winner>=0)
    def count(mask):
        return dict(legal=int((known&mask).sum()),unknown=int((~known&mask).sum()),id=int((correct&mask).sum()),
                    tar=int((accepted&correct&mask).sum()),far=int((accepted&~known&mask).sum()))
    return {"total":count(np.ones(len(meta),bool)),
            "by_rx":{str(r):count(meta[:,0]==r) for r in np.unique(meta[:,0])}}


def main():
    OUT.mkdir(exist_ok=True)
    assert capture.sha(ARCHIVE)==capture.PLAN["archive_sha256"]
    p=capture.PLAN
    dev=p["threshold_calibration_receivers"]
    invited=p["enrolled_transmitters"]
    other={r:[5] for r in dev}
    supp=p["rf_calibration_support_fraction"]
    panels=[("official",[5,6],[1,2],{5:[3,4],6:[3,4]},[.75,.99]),
            ("previous_window",[5,6],[1,2],{5:[3,4],6:[3,4]},[.64,.73]),
            ("other_roster",[1,2],[3,4],{1:[2,5],2:[1,5]},[.75,.99]),
            ("reserve_roster",[1,6],[2,4],{1:[3,5],6:[3,5]},[.80,.96])]
    output={}
    trials={}
    locked={}
    with ZipFile(ARCHIVE) as archive:
        ds=Samples(archive)
        rng=np.random.default_rng(735063)
        episodes=[panel(ds,dev,invited,{r:[] for r in dev},a,q,64,32,rng)
                  for a in (supp,(.46,.51)) for q in ((.14,.22),(.77,.97)) for _ in range(8)]
        train={k:np.concatenate([v[k] for v,_ in episodes]) for k in episodes[0][0]}
        truth=np.concatenate([v for _,v in episodes])
        positive=truth[:,3,None]==np.arange(2)
        floors={k:max(float(np.median(v[:,:,0][positive])),1e-12) for k,v in train.items()}
        val,labels=panel(ds,dev,invited,other,supp,(.52,.74))
        cal,ycal=panel(ds,dev,invited,other,supp,p["rf_calibration_query_fraction"])
        for family,views in VIEWS.items():
            choices=[]
            for view in views:
                model=fit(train,truth,view,floors)
                for margin in (0,.25,1):
                    pred=predict(model,val,floors,margin)
                    c=threshold(pred[0],labels,.02)
                    m=measure(pred,labels,c)
                    score=(min(s["tar"] for s in m["by_rx"].values()),m["total"]["tar"],m["total"]["id"])
                    choices.append((score,model,margin,m))
            score,model,margin,_=max(choices,key=lambda a:a[0])
            pre=predict(model,cal,floors,margin)
            c=threshold(pre[0],ycal,.02)
            trials[family]=[dict(view=v["view"],margin=step,development=m) for _,v,step,m in choices]
            locked[family]=dict(model=model,margin=margin,cut=c,cal=measure(pre,ycal,c))
        save("frozen.json",dict(models=locked,floors=floors,panels=panels,fit_receivers=dev,fit_tx=invited,
                                selection="maximize worst-receiver then pooled legal correct passes on development at nominal 2% FAR; third tie-break on closed-set correct",
                                target_enrollment_per_identity=5,single_query_frames=1,archive_sha256=p["archive_sha256"]))
        save("development.json",trials)
        events=[]
        for tag,rx,roster,unk,interval in panels:
            obs,meta=panel(ds,rx,roster,unk,p["rf_evaluation_support_fraction"],interval)
            summary={}
            for family,spec in locked.items():
                pred=predict(spec["model"],obs,floors,spec["margin"])
                cut=spec["cut"]
                row={"frozen":measure(pred,meta,cut)}
                if tag=="official":
                    cut79=threshold(pred[0],meta,79/1024)
                    row["matched_79"]=measure(pred,meta,cut79)
                    assert row["matched_79"]["total"]["far"]==79
                summary[family]=row
                for (r,tx,ix,_),s,w in zip(meta,*pred):
                    events.append((tag,family,r,tx,ix,float(s),roster[w] if w>=0 else 0,bool(w>=0 and s>cut)))
            output[tag]=summary
            print(tag,{k:v["frozen"]["total"] for k,v in summary.items()},flush=True)
    save("results.json",output)
    with (OUT/"events.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(("panel","method","rx","tx","block","score","winner","accepted"))
        writer.writerows(events)


if __name__=="__main__":
    main()
