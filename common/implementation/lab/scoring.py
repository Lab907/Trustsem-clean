"""Few-shot verification and a separate prototype-conditioned noise-prediction score."""
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from radio import DEV,P,ROOT,OUT,seed,sha,Link
from foundation import load_backbones
from paper_kernels import get_distances_numpy


class NoiseScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(97,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,48))

    def forward(self,state,proto,alpha):
        return self.net(torch.cat((state,proto,alpha),dim=-1))

    def scores(self,h,anchors,nonce):
        gen=torch.Generator(device=DEV).manual_seed(nonce)
        centers=F.normalize(anchors.mean(1),dim=1)
        normal=h*48**.5
        errors=0.
        for a in (.35,.70):
            eps=torch.randn(h.shape,generator=gen,device=DEV)
            noisy=(a**.5*normal+(1-a)**.5*eps)[:,None,:].expand(-1,len(centers),-1)
            cond=centers[None].expand_as(noisy)*48**.5
            guess=self(noisy,cond,noisy.new_full(noisy.shape[:2]+(1,),a))
            errors=errors+(guess-eps[:,None]).square().mean(-1)/2
        return h@centers.T-.25*errors


def train_noise():
    seed(7159)
    _,rf=load_backbones()
    m=NoiseScore().to(DEV)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015)
    link=Link()
    for i in range(P['mage_steps']):
        ids=torch.randperm(32,device=DEV)[:5]
        y=torch.randint(5,(64,),device=DEV)
        rx=P['train_rx'][i%6]
        snr=P['snr_db'][(i//6)%3]
        def embed(tx,n):
            obs=link.packet(link.pilot.expand(len(tx),-1),tx,torch.full_like(tx,rx),torch.full_like(tx,snr,dtype=torch.float),n)[0]
            return rf(obs[:,1])
        with torch.no_grad():
            h=embed(ids[y],5100000+i)*48**.5
            center=F.normalize(embed(ids.repeat_interleave(5),5200000+i).view(5,5,48).mean(1),dim=1)
            noise=torch.randn_like(h)
            a=torch.rand(len(y),1,device=DEV)*.7+.15
        pred=m(a.sqrt()*h+(1-a).sqrt()*noise,center[y]*48**.5,a)
        loss=F.mse_loss(pred,noise)
        opt.zero_grad();loss.backward();opt.step()
    torch.save(m.state_dict(),OUT/'noise_score.pt')


def identity_scores(h,anchors,rule,noise_model=None,nonce=0):
    if rule=='satiq':
        # Call SatIQ's released NumPy function and pool distances to the five real anchors.
        n=len(h)
        joined=torch.cat((h,anchors.flatten(0,1))).cpu().numpy()
        if not np.isfinite(joined).all() or (np.linalg.norm(joined,axis=1)<1e-8).any():
            raise ValueError("Invalid verification embedding")
        d=get_distances_numpy(joined)[:n,n:].reshape(n,len(anchors),-1)
        distances=torch.as_tensor(d.mean(-1),device=DEV)
        cls=-distances
    elif rule=='mage':
        cls=noise_model.scores(h,anchors,nonce)
    else:
        cls=h@F.normalize(anchors.mean(1),dim=1).T
    best,ix=cls.topk(2,dim=1)
    score=best[:,0] if rule=='satiq' else best[:,0]-best[:,1]
    return score,ix[:,0],(best[:,0]>best[:,1])&torch.isfinite(cls).all(1)


def lpips_model():
    assets=ROOT/'assets'
    trunk=assets/'hub/checkpoints/squeezenet1_1-b8a52dc0.pth'
    linear=assets/'squeeze.pth'
    if sha(trunk)!='b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b' or sha(linear)!='4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76':
        raise ValueError('LPIPS SqueezeNet weights changed')
    sys.path.insert(0,str(assets/'lpips-0.1.4-py3-none-any.whl'))
    import lpips
    torch.hub.set_dir(str(assets/'hub'))
    return lpips.LPIPS(net='squeeze',model_path=str(linear),verbose=False).to(DEV).eval().requires_grad_(False)


def quality(model,x,y):
    v=torch.arange(11,device=DEV)-5
    ker=(-.5*(v/1.5).square()).exp()
    ker=ker/ker.sum()
    w=torch.outer(ker,ker).expand(3,1,11,11).contiguous()
    def avg(z):return F.conv2d(z,w,groups=3)
    u,v=avg(x),avg(y)
    sx,sy=avg(x*x)-u*u,avg(y*y)-v*v
    cov=avg(x*y)-u*v
    ssim=((2*u*v+.01**2)*(2*cov+.03**2)/((u*u+v*v+.01**2)*(sx+sy+.03**2))).mean((1,2,3))
    loss=(x-y).square().mean((1,2,3))
    perceptual=model(x,y,normalize=True).flatten()
    return {'mse':loss,'psnr':-10*loss.log10(),'ssim':ssim,'lpips':perceptual}


if __name__=='__main__':train_noise()

