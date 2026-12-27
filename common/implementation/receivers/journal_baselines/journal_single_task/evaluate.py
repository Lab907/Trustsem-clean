"""Same-frame comparison. Freeze all adaptation choices before reading the test panel."""
import json
import sys
import math
import numpy as np
import torch
from torch.nn import functional as F

from adapt import Fingerprint, load_models
from train import BASE, DEV, HERE, SNRS, PilotFrontend, envelope, iq, load_selected, sweep, waveform, latent

sys.path.insert(0,str(BASE/"diffusion_only"))
from evaluate_yin import common_cuts, count, get_data, packet
from measurements import score_record

NAMES = ("SING-Zero","SC-CAD2M","MSCBAM-DDPM","TrustSem")


def projection(x, op):
    if op == "pool":
        return F.interpolate(F.avg_pool2d(x,2),scale_factor=2,mode="nearest")
    h,w=x.shape[-2:]
    f=torch.fft.rfft2(x)
    cutoff=.85
    mask=(torch.fft.fftfreq(h,device=x.device)[:,None].abs()<=cutoff/2) & (
          torch.fft.rfftfreq(w,device=x.device)[None,:]<=cutoff/2)
    return torch.fft.irfft2(f*mask,s=(h,w))


def sing(prior, obs, op, seed):
    # Algorithm 1, respaced VP DDPM posterior. P = A^dagger A.
    measured=projection(obs,op)
    rng=torch.Generator(device=obs.device).manual_seed(seed)
    rand=lambda:torch.randn(obs.shape,device=obs.device,generator=rng)
    x=rand()
    scales=torch.logspace(math.log10(5),math.log10(.015),8,device=obs.device)
    a=(1+scales.square()).reciprocal()
    for i,s in enumerate(scales):
        prev=a[i+1] if i+1<len(a) else a.new_tensor(1.)
        step=a[i]/prev
        xt=x/a[i].sqrt()
        prior_x0=xt-s*prior(xt,s.expand(len(x),1,1,1))
        x0=prior_x0+measured-projection(prior_x0,op)
        x=(step.sqrt()*(1-prev)*x + prev.sqrt()*(1-step)*x0)/(1-a[i])
        if i+1<len(a):
            x=x+((1-prev)*(1-step)/(1-a[i])).sqrt()*rand()
    return x


def match(support, query):
    support=support.reshape(5,-1,support.shape[-1])
    center=support.mean(1)
    scale=(support-center[:,None]).square().mean((0,1))
    scale=(.5*scale+.5*scale.mean()).clamp_min(1e-8)
    d=((query[:,None]-center).square()/scale).mean(-1)
    cos=F.normalize(query)@F.normalize(center).T
    def ratio(dist):
        first,second=dist.topk(2,largest=False).values.unbind(1)
        return -dist/torch.where(dist==first[:,None],second[:,None],first[:,None]).clamp_min(1e-7)
    return dict(cos=cos,ratio=ratio((1-cos).clamp_min(0)),distance=-d,dratio=ratio(d))


class Baselines:
    def __init__(self,pilot):
        self.front=PilotFrontend(pilot)
        self.m,self.scale,self.pscale=load_models()
        self.idnet=Fingerprint().to(DEV)
        state=torch.load(HERE/"adapters.pt",map_location=DEV,weights_only=True)
        self.idnet.load_state_dict(state["idnet"])
        self.idnet.eval()
        for key in ("cad","cad_rf"):
            self.m[key].load_state_dict(state[key])

    def run(self,enrolled,query,seed,choice=None):
        f,m=self.front,self.m
        pre,y,level=query
        eq=f.equalize(y[:160],f.channel(pre[:160]),level[:160])
        coarse=m["decoder"](eq)
        cad=m["decoder"](waveform(m["cad"](latent(eq),level[:160])))
        images={("MSCBAM-DDPM","plain"):coarse,("SC-CAD2M","one"):cad}
        ranks={}
        p=iq(torch.cat((enrolled[0],pre)),f)/self.pscale
        sigmas=torch.cat((enrolled[2],level))/self.pscale
        corrected=m["cad_rf"](p,sigmas).flatten(1)
        def add(method,kind,feat):
            for name,score in match(feat[:25],feat[25:]).items():
                ranks[method,kind+"_"+name]=score
        add("SC-CAD2M","one",corrected)
        for op in ("pool","fourier"):
            if choice is None or choice["SING-Zero"]["image"]==op:
                images["SING-Zero",op]=((sing(m["rgb_prior"],coarse*2-1,op,seed)+1)/2).clamp(0,1)
            if choice is None or choice["SING-Zero"]["score"].startswith(op+"_"):
                # Independent noise realizations per example, identical operator and prior for gallery/query.
                corrected=sing(m["rf_prior"],p,op,seed+1).flatten(1)
                add("SING-Zero",op,corrected)
        env=envelope(f,torch.cat((enrolled[0],pre)))/self.scale
        gen=torch.Generator(device=DEV).manual_seed(seed+2)
        var=m["aug"].draw(5*5*20,gen).reshape(25,20,52)
        gallery=torch.cat((env[:25,None],env[:25,None]+var),1).reshape(5,105,52)
        for kind,embed in (("amp",lambda v:v),("learned",self.idnet)):
            for name,score in match(embed(gallery),embed(env[25:])).items():
                ranks["MSCBAM-DDPM",kind+"_"+name]=score
        return images,ranks


def cutoff(a,budget):
    scores=np.sort(a["score"][(a["image_ok"]<0)&a["valid"]])[::-1]
    return scores[budget] if len(scores)>budget else -np.inf


@torch.no_grad()
def run():
    sweep.e.seed(40821)
    net=load_selected(1701)
    dev_rx=set()
    dev_tx=set()
    summaries={}
    for mode in ("development","test"):
        dev=mode=="development"
        link,groups,sources=get_data(mode,net)
        if dev:
            groups=groups[:4]
            dev_rx.update(g[0] for g in groups)
            dev_tx.update(j for g in groups for j in g[1].tolist())
            dev_sources=set(sources[:4*37])
            grid=(2,8,20)
            image_quality={}
            rf_dev={}
            choice=None
        else:
            assert dev_rx.isdisjoint(g[0] for g in groups)
            assert dev_tx.isdisjoint(j for g in groups for j in g[1].tolist())
            assert dev_sources.isdisjoint(sources)
            choice=json.loads((HERE/"choice.json").read_text())["choices"]
            grid=(8,)+tuple(i for i in SNRS if i!=8)
        arms=Baselines(link.pilot)
        for snr in grid:
            collected={}
            for i,(rx,ids,support,query,truth) in enumerate(groups):
                nonce=6000000+1000*rx+round(10*snr)//5
                sup,_=sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
                sup_raw=link.estimator.raw
                obs,_=sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
                raw=link.estimator.raw
                seed=sweep.sampling_seed(rx,snr,1701)
                images,ranks=arms.run(arms.front.observations(sup_raw),arms.front.observations(raw),seed,choice)
                sources_i=sources[i*37+5:(i+1)*37]
                if dev:
                    for key,image in images.items():
                        mse=(image-truth).square().mean((1,2,3))
                        image_quality.setdefault(key,[]).append((int((mse<=sweep.original.CUT).sum()),float(mse.mean())))
                    for key,matrix in ranks.items():
                        rec=score_record(matrix,ids,torch.isfinite(matrix).all(1))
                        rf_dev.setdefault((snr,*key),[]).append(packet(rx,ids,sources_i,rec,None,truth))
                else:
                    for name,options in choice.items():
                        matrix=ranks[name,options["score"]]
                        rec=score_record(matrix,ids,torch.isfinite(matrix).all(1))
                        collected.setdefault(name,[]).append(packet(rx,ids,sources_i,rec,images[name,options["image"]],truth))
                    result=net.receive(obs,sup.bands,ids[:5].tolist(),8,seed,
                                       net.enrollment_background(sup,sup_raw),diagnostics=True)
                    valid=result["valid"]&(result["review_distance_squared"]<=net.review_limit)
                    full=dict(score=result["score"].cpu().numpy(),winner=ids[result["winner_index"].long()].cpu().numpy(),
                              valid=valid.cpu().numpy())
                    collected.setdefault("TrustSem",[]).append(packet(rx,ids,sources_i,full,result["image"][:160],truth))
            if dev:
                continue
            data={k:np.concatenate(v) for k,v in collected.items()}
            for a in data.values():
                assert np.isfinite(a["score"]).all()
                for col in ("rx","tx","source"):
                    np.testing.assert_array_equal(data["TrustSem"][col],a[col])
            budget,cuts=common_cuts(data)
            assert budget==56
            metrics={k:count(v,cuts[k]) for k,v in data.items()}
            summaries[str(snr)]=dict(unknown_count=budget,cuts=cuts,methods=metrics)
            np.savez_compressed(HERE/f"packets_{snr:g}.npz",**data)
            (HERE/"results.json").write_text(json.dumps(summaries,indent=2,allow_nan=False))
            print(snr,metrics,flush=True)
        if dev:
            opts={}
            audit={}
            for name in NAMES[:-1]:
                images={kind:(sum(i for i,_ in val),-sum(m for _,m in val)) for (n,kind),val in image_quality.items() if n==name}
                scores={}
                for (s,n,k),chunks in rf_dev.items():
                    if n!=name:
                        continue
                    a=np.concatenate(chunks)
                    cut=cutoff(a,14)
                    correct=(a["winner"]==a["tx"])&(a["image_ok"]>=0)&a["valid"]&(a["score"]>cut)
                    scores[k]=scores.get(k,0)+int(correct.sum())
                opts[name]=dict(image=max(images,key=images.get),score=max(scores,key=scores.get))
                audit[name]=dict(image=images,rf=scores)
            (HERE/"choice.json").write_text(json.dumps(dict(choices=opts,validation=audit),indent=2))
            print("Development selected",opts,flush=True)


if __name__=="__main__":
    run()
