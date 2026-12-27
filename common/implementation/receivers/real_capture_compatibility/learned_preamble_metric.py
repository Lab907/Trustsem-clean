"""Supervised metric learned on historical receivers, with single-frame local enrollment."""
import csv
from itertools import product
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import evaluate as cap
import spectral_template_trial as spec
from measured_review import ARCHIVE
from paired_symbol_verifier import measure, threshold

SEED = 19453
FIELDS = {
    "shape": ("envelope", "complex", "detail", "imbalance"),
    "fixed_link": ("envelope", "complex", "detail", "imbalance", "quality", "level"),
}


class PairMetric(nn.Module):
    def __init__(self, distinct):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(distinct, 64), nn.LayerNorm(64), nn.SiLU(),
                                     nn.Linear(64, 24))

    def forward(self, x):
        return F.normalize(self.network(x), dim=-1)


def train(ds, fields):
    # Distinct device state and link can both affect the waveform. Train an
    # episodic same-transmitter match within one receiver at a time.
    banks = []
    for rx in (3,4):
        links = []
        for tx in (1,2):
            parts = [ds.read(rx, tx, span, 256)[0] for span in ((.13,.22),(.77,.95))]
            links.append(np.concatenate([np.column_stack([part[k] for k in fields]) for part in parts]))
        banks.append(links)
    bank = np.asarray(banks)
    center = np.median(bank, axis=(0,1,2))
    scale = np.maximum(np.median(abs(bank-center), axis=(0,1,2))*1.4826, 1e-6)
    inputs = torch.tensor(np.clip((bank-center)/scale, -8, 8), dtype=torch.float32)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = PairMetric(inputs.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.003)
    for step in range(240):
        # Both support and queries vary over episodes; sample disjoint half-windows.
        rx = int(rng.integers(2))
        first = int(rng.integers(2))*256
        x = inputs[rx]
        ref = x[torch.arange(2)[:,None], first + rng.integers(0,256,(2,5))]
        q = x[torch.arange(2)[:,None], 256-first + rng.integers(0,256,(2,48))]
        prototypes = net(ref).mean(1)
        z = net(q.flatten(0,1))
        d = torch.cdist(z,prototypes).square()
        truth = torch.arange(2).repeat_interleave(48)
        loss = F.cross_entropy(-8*d,truth) + .05*d[torch.arange(len(z)),truth].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval(), center, scale


@torch.no_grad()
def embed(ds, trained, fields, rx, tx, span, n):
    v, ix = ds.read(rx, tx, span, n)
    net, center, scale = trained
    x = np.clip((np.column_stack([v[k] for k in fields])-center)/scale, -8, 8)
    return net(torch.tensor(x,dtype=torch.float32)).numpy(), ix


def components(refs, queries):
    columns = []
    for bank in refs:
        d = np.mean((bank[None,:,:]-queries[:,None,:])**2, axis=-1)
        others = np.mean((bank[None,:,:]-bank[:,None,:])**2,axis=-1)
        avg = np.median(others[np.triu_indices(5,1)])
        nearest = np.sort(d,axis=1)[:,:2].mean(1)
        columns.append([np.log(np.maximum(nearest,1e-12)),
                        np.log(np.maximum(nearest,1e-12)/max(avg,.0001))])
    return np.array(columns).transpose(2,0,1)


def panel(ds, trained, fields, rxs, reg, unknown, support, interval):
    parts,meta=[],[]
    for rx in rxs:
        anchors=[embed(ds,trained,fields,rx,tx,support,5) for tx in reg]
        for tx in list(reg)+unknown[rx]:
            query, ix=embed(ds,trained,fields,rx,tx,interval,256)
            label=reg.index(tx) if tx in reg else -1
            if label>=0:
                assert not np.intersect1d(ix,anchors[label][1]).size
            parts.append(components([a for a,_ in anchors],query))
            meta.extend((rx,tx,int(i),label) for i in ix)
    return np.concatenate(parts),np.array(meta)


def predict(data,scaled,margin):
    values=data[:,:,int(scaled)]
    gap=values.max(1)-values.min(1)
    return -(1-margin)*values.min(1)+margin*gap,np.where(gap>0,values.argmin(1),-2)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=cap.PLAN
    assert cap.sha(ARCHIVE)==p["archive_sha256"]
    panels=cap.read_json(spec.OUT/"frozen.json")["panels"]
    with ZipFile(ARCHIVE) as z:
        ds=spec.Samples(z)
        weights={}
        configs={}
        for label,fields in FIELDS.items():
            trained=train(ds,fields)
            weights[label]=trained
            def historical(bounds):
                return [panel(ds,trained,fields,[3,4],reg,{r:sorted({1,2,5}-set(reg)) for r in (3,4)},
                              p["rf_calibration_support_fraction"],bounds) for reg in ((1,2),(1,5),(2,5))]
            dev=historical((.52,.74))
            cal=historical(p["rf_calibration_query_fraction"])
            for n,name in ((1,"standard"),(3,"rotated")):
                choices=[]
                for cfg in product((False,True),(0.,.25,.5,1.)):
                    pred=[(predict(d,*cfg),y) for d,y in dev[:n]]
                    cut=max(threshold(pr[0],y,.02) for pr,y in pred)
                    counts=[rx["tar"] for pr,y in pred for rx in measure(pr,y,cut)["by_rx"].values()]
                    choices.append(((min(counts),sum(counts)),cfg))
                _,cfg=max(choices,key=lambda r:r[0])
                pred=[(predict(d,*cfg),y) for d,y in cal[:n]]
                cut=max(threshold(pr[0],y,.02) for pr,y in pred)
                configs[label+"_"+name]=dict(family=label,config=cfg,cut=cut,calibration=[measure(pr,y,cut) for pr,y in pred])
        torch.save({k:dict(weights=m.state_dict(),center=torch.tensor(c),scale=torch.tensor(s))
                    for k,(m,c,s) in weights.items()}, spec.OUT/"episodic_weights.pt")
        spec.save("episodic_frozen.json",dict(rules=configs,steps=240,seed=SEED,train_rx=[3,4],train_tx=[1,2],
                                             fields=FIELDS,panels=panels))
        result={}
        with (spec.OUT/"episodic_events.csv").open("w",newline="",encoding="utf8") as f:
            wr=csv.writer(f)
            wr.writerow(("panel","method","rx","tx","block","winner","score","accepted"))
            for tag,rx,reg,unknown,span in panels:
                result[tag]={}
                unk={int(k):v for k,v in unknown.items()}
                for label,fields in FIELDS.items():
                    data,meta=panel(ds,weights[label],fields,rx,reg,unk,p["rf_evaluation_support_fraction"],span)
                    for key,s in configs.items():
                        if s["family"]!=label:
                            continue
                        pr=predict(data,*s["config"])
                        result[tag][key]=measure(pr,meta,s["cut"])
                        for (r,t,i,_),score,w in zip(meta,*pr):
                            wr.writerow((tag,key,r,t,i,reg[w] if w>=0 else 0,score,bool(w>=0 and score>s["cut"])))
                print(tag,{k:(v["total"]["tar"],v["total"]["far"]) for k,v in result[tag].items()},flush=True)
        spec.save("episodic_results.json",result)


if __name__=="__main__":
    main()
