"""DeepCRF CNN and supervised contrastive pretraining for this waveform.

The original closed-set linear readout is replaced by a five-shot enrollment
readout so new transmitter identities can be evaluated without their query labels.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from measurements import DEV, HERE, Frontend, sweep


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList()
        for field in (1,3,5,"pool"):
            layers = []
            if field == "pool":
                layers.append(nn.MaxPool1d(3,1,1))
            layers.append(nn.Conv1d(64,16,1))
            if field in (3,5):
                layers.extend([nn.GELU(), nn.Conv1d(16,16,field,padding=field//2)])
            layers.extend([nn.LayerNorm((16,52),elementwise_affine=False),nn.GELU()])
            self.branches.append(nn.Sequential(*layers))

    def forward(self,x):
        return torch.cat([branch(x) for branch in self.branches],dim=1)


class DeepCRF(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1,64,(3,1),padding=(1,0)),
            nn.LayerNorm((64,52,2),elementwise_affine=False),nn.GELU(),
            nn.Conv2d(64,64,(3,2),padding=(1,0)),
            nn.LayerNorm((64,52,1),elementwise_affine=False),nn.GELU())
        self.encoder = nn.Sequential(Spatial(),Spatial(),nn.MaxPool1d(3,2,ceil_mode=True),
                                     nn.Flatten(),nn.Dropout(.5),nn.Linear(64*26,52))
        self.project = nn.Linear(52,52)

    def forward(self,h):
        h = h / h.mean(-1,keepdim=True)
        x = torch.view_as_real(h).unsqueeze(1)
        return self.encoder(self.stem(x).squeeze(-1))


def train():
    sweep.e.seed(181551)
    link = sweep.f.common.get_link()
    front = Frontend(link)
    model = DeepCRF().to(DEV).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00045)
    steps = 2400
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00005)
    # Four independent views of each historical TX, with independent simulated
    # channels, receiver IDs and noise levels. No new receiver or test ID is used.
    tx = torch.arange(32,device=DEV).repeat(4)
    eye = torch.eye(len(tx),dtype=torch.bool,device=DEV)
    positives = (tx[:,None]==tx[None,:]) & ~eye
    for step in range(steps):
        with torch.no_grad():
            rx = torch.randint(10,16,(len(tx),),device=DEV)
            snr = torch.empty(len(tx),device=DEV).uniform_(5,32)
            obs,_ = link.acquire(link.pilot.expand(len(tx),-1),tx,rx,snr,990000+step)
            h = front.response(obs)[:,front.order]
        z = F.normalize(model.project(model(h)),dim=1)
        logits = (z@z.T) / .07
        norm = torch.logsumexp(logits.masked_fill(eye,-torch.inf),dim=1)
        loss = (norm-(logits*positives).sum(1)/positives.sum(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step+1 in (800,1600,steps):
            print("DeepCRF",step+1,float(loss.detach()),flush=True)
    torch.save(model.cpu().state_dict(),HERE/"deepcrf.pt")


@torch.no_grad()
def score_fused(model, support, query):
    # Hold known-class cosine-kernel scores on an absolute scale: unrelated
    # transmitters can legitimately be far from all five enrolled identities.
    bank = F.normalize(model(support.reshape(-1,52)),dim=1).reshape(5,5,-1)
    embeds = torch.cat([F.normalize(model(x),dim=1) for x in query.reshape(-1,52).split(256)])
    features = embeds.reshape(len(query),query.shape[1],-1)
    similarity = torch.einsum("bnd,ksd->bnks",features,bank)
    log_kernel = torch.logsumexp((similarity-1)/.10,dim=-1) - math.log(5)
    return torch.logsumexp(log_kernel,dim=1) - math.log(query.shape[1])


if __name__ == "__main__":
    train()
