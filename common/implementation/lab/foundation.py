import itertools
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from radio import DEV,P,OUT,Codec,Link,wave,inverse,images,save_json,seed
from paper_kernels import SAF


class Identity(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter=SAF(256)
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(1024,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,48))
        self.centers=nn.Parameter(torch.randn(32,48))

    def forward(self,c):
        z=inverse(c)
        adaptive=self.filter(torch.stack((z.real,z.imag),1))
        return F.normalize(self.net(torch.cat((c.flatten(1),adaptive.flatten(1)),1)),dim=1)


def fit_backbones(img,link):
    codec=Codec().to(DEV)
    rf=Identity().to(DEV)
    opt=torch.optim.AdamW(codec.parameters(),lr=.0015)
    for i in range(P['codec_steps']):
        n=P['batch']
        pic=img[torch.randint(0,4500,(n,),device=DEV)]
        z=codec.encode(pic)
        snr=torch.randint(5,26,(n,),device=DEV).float()
        obs,_,_=link.packet(z,torch.randint(32,(n,),device=DEV),torch.randint(10,16,(n,),device=DEV),snr,70000+i)
        output=codec.decode(inverse(obs[:,0]))
        loss=F.mse_loss(output,pic)+.25*F.mse_loss(codec.decode(z),pic)
        opt.zero_grad();loss.backward();opt.step()
    codec.eval().requires_grad_(False)
    opt=torch.optim.AdamW(rf.parameters(),lr=.001)
    for i in range(P['rf_steps']):
        t=torch.randperm(32,device=DEV)[:16].repeat(4)
        rx=torch.randint(10,16,t.shape,device=DEV)
        snr=torch.randint(5,26,t.shape,device=DEV).float()
        obs,target,_=link.packet(link.pilot.expand(len(t),-1),t,rx,snr,100000+i)
        h=rf(obs[:,1])
        ref=rf(target[:,1])
        logits=16*h@F.normalize(rf.centers,dim=1).T
        # Linear HSIC between device embedding and receiver indicator, plus transmitter retention.
        domain=F.one_hot(rx-10,6).float()
        cov=(h-h.mean(0)).T @ (domain-domain.mean(0))/len(t)
        loss=F.cross_entropy(logits,t)+.5*(1-(h*ref).sum(1)).mean()+6*cov.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    rf.eval().requires_grad_(False)
    torch.save(dict(codec=codec.state_dict(),rf=rf.state_dict()),OUT/'receivers.pt')
    return codec,rf


def load_backbones():
    data=torch.load(OUT/'receivers.pt',map_location=DEV,weights_only=True)
    codec,rf=Codec().to(DEV),Identity().to(DEV)
    for name,mod in [('codec',codec),('rf',rf)]:
        mod.load_state_dict(data[name]);mod.eval().requires_grad_(False)
    return codec,rf


@torch.no_grad()
def measure(img,link,codec,rf,receivers,id_start,image_start):
    local=torch.arange(8,device=DEV).repeat_interleave(16)
    tx=local+id_start
    pics=img[image_start:image_start+16].repeat(8,1,1,1)
    z=codec.encode(pics)
    data=[]
    harmed=[]
    for r in receivers:
        rx=torch.full_like(tx,r)
        snr=torch.full_like(tx,15,dtype=torch.float)
        obs=torch.stack([link.packet(z,tx,rx,snr,r*100+k)[0] for k in (1,2)])
        data.append(obs)
        anchor_tx=torch.arange(id_start,id_start+8,device=DEV).repeat_interleave(5)
        anchors=link.packet(link.pilot.expand(len(anchor_tx),-1),anchor_tx,torch.full_like(anchor_tx,r),
                            torch.full_like(anchor_tx,15,dtype=torch.float),400000+r)[0]
        prot=F.normalize(rf(anchors[:,1]).view(8,5,-1).mean(1),dim=1)
        def task(c):
            sem=(codec.decode(inverse(c[:,0]))-pics).square().mean()
            identity=F.cross_entropy(16*rf(c[:,1])@prot.T,local)
            return torch.stack((sem,identity))
        arm=obs[0]
        baseline=task(arm)
        diffs=[]
        for j in range(P['bands']):
            attenuated=arm.clone()
            attenuated[:,:,j]*=.25
            diffs.append(task(attenuated)-baseline)
        harmed.append(torch.stack(diffs,dim=1))
    power=lambda v:v.square().mean((0,3,4))
    within=torch.stack([power(a[0]-a[1]) for a in data]).mean(0)
    between=torch.stack([power(a[0]-b[1]) for a,b in itertools.combinations(data,2)]).mean(0)
    sensitivity=(between-within)/within.clamp_min(1e-8)
    task=torch.stack(harmed).mean(0)
    branches=[]
    for b in (0,1):
        sens=sensitivity[b].cpu().numpy()
        value=task[b].cpu().numpy()
        ordered=lambda x:np.argsort(np.argsort(x,kind='stable'),kind='stable')
        score=ordered(sens)+ordered(value)
        order=sorted(range(8),key=lambda j: (sens[j]>0 and value[j]>0,score[j],value[j],sens[j]),reverse=True)
        selected=sorted(order[:P['selected']])
        stable=sorted([i for i in range(8) if i not in selected],key=lambda i:sens[i])[:2]
        branches.append(dict(within=within[b].tolist(),between=between[b].tolist(),sensitivity=sens.tolist(),
                             importance=value.tolist(),selected=selected,stable=stable))
    return branches


if __name__=='__main__':
    seed(P['base_seed'])
    OUT.mkdir(exist_ok=True)
    img,_=images()
    link=Link()
    codec,rf=fit_backbones(img,link)
    print('codec and cross-receiver RF verifier trained',flush=True)
    a=measure(img,link,codec,rf,P['discovery_rx'],60,4500)
    b=measure(img,link,codec,rf,P['replication_rx'],70,4600)
    gate=[]
    for left,right in zip(a,b):
        common=sorted(set(left['selected'])&set(right['selected']))
        stable_common=sorted(set(left['stable'])&set(right['stable']))
        confirmed=[j for j in common if min(left['sensitivity'][j],right['sensitivity'][j],left['importance'][j],right['importance'][j])>0]
        gate.append(dict(overlap=common,both_positive=confirmed,stable_overlap=stable_common,
                         passed=len(confirmed)>=P['replication_min_common'] and len(stable_common)>=1))
    save_json(OUT/'band_study.json',dict(discovery=a,replication=b,gate=gate))
    print('band replication',gate,flush=True)

