"""Independent RF classifier trained with synthetic feature examples; one-step noise training."""
import torch
from torch import nn
from torch.nn import functional as F

from train import (AdaptiveStep, DEV, EnvelopeDDPM, HERE, ImageDecoder, NoisePredictor, latent,
                   load_selected, sweep, training_bank)


class Fingerprint(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(52,128), nn.LayerNorm(128), nn.SiLU(),
                                      nn.Linear(128,64))
        self.centers = nn.Parameter(torch.randn(32,64))

    def forward(self, env):
        return F.normalize(self.features(env),dim=-1)


def load_models():
    data = torch.load(HERE/"weights.pt",map_location=DEV,weights_only=True)
    models = nn.ModuleDict(dict(decoder=ImageDecoder(), cad=AdaptiveStep(), cad_rf=AdaptiveStep(),
                                rgb_prior=NoisePredictor(3), rf_prior=NoisePredictor(8),
                                aug=EnvelopeDDPM())).to(DEV)
    models.load_state_dict(data["weights"])
    return models.eval(), data["scale"], data["pilot_scale"]


def adapt():
    sweep.e.seed(40819)
    models, scale, pscale = load_models()
    imgs, codes, (idx,eq,level,pre,clean,env,tx,rx) = training_bank(load_selected(1701))
    tr = torch.where(idx<4500)[0]
    rng = torch.Generator(device=DEV).manual_seed(834)
    with torch.no_grad():
        synth = torch.cat([models["aug"].draw(256,rng) for _ in range(16)])
    idnet = Fingerprint().to(DEV)
    opt = torch.optim.AdamW(idnet.parameters(),lr=.001)
    opt_cad = torch.optim.AdamW(list(models["cad"].parameters())+list(models["cad_rf"].parameters()),lr=.00015)
    cells = [[tr[(rx[tr]==r)&(tx[tr]==k)] for k in range(32)] for r in range(10,16)]
    labels = torch.arange(8,device=DEV).repeat_interleave(5)
    for step in range(1000):
        ir = step%6
        ids = torch.randperm(32,device=DEV)[:8]
        js=torch.stack([c[torch.randint(len(c),(10,),device=DEV)] for c in [cells[ir][k] for k in ids.tolist()]])
        base = env[js]/scale
        draws = synth[torch.randint(len(synth),(8,5),device=DEV)]
        anchor = F.normalize((idnet(base[:,:5])+idnet(base[:,:5]+draws)).mean(1),dim=1)
        q = idnet(base[:,5:].reshape(-1,52))
        logits = 16*q@F.normalize(idnet.centers).T
        loss=F.cross_entropy(20*q@anchor.T,labels)+F.cross_entropy(logits,ids.repeat_interleave(5))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step<600:
            j=tr[torch.randint(len(tr),(48,),device=DEV)]
            lc=0.
            s=torch.empty(len(j),1,1,1,device=DEV).uniform_(-3.5,.5).exp()
            for key, ref, received, noise in (("cad",latent(codes[idx[j]]),latent(eq[j]),level[j]),
                                             ("cad_rf",clean[j]/pscale,pre[j]/pscale,level[j]/pscale)):
                eps=torch.randn_like(ref)
                xt=ref+s*eps
                # x0 parameterization of the one-step reverse at the observed noise level.
                estimate=models[key](xt,s)
                lc=lc+F.mse_loss((xt-estimate)/s,eps)+F.mse_loss(models[key](received,noise),ref)
            opt_cad.zero_grad()
            lc.backward()
            opt_cad.step()
    torch.save(dict(idnet=idnet.state_dict(),cad=models["cad"].state_dict(),
                    cad_rf=models["cad_rf"].state_dict()),HERE/"adapters.pt")
    print("Historical adaptation complete",flush=True)


if __name__=="__main__":
    adapt()
