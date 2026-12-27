"""Paired t x registration-background experiment on the full pilot-projected receiver."""
import copy
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from full_timestep import trial as time_study

previous = time_study.previous
e, f, r, d, bands = previous.e, previous.f, previous.r, previous.d, previous.B
OUT = HERE / "results"
NEW = list(range(4800, 4816))
ARMS = {
    "neither": (False, False),
    "time": (True, False),
    "background": (False, True),
    "both": (True, True),
}


class InputProjection(torch.nn.Module):
    """Add a zero-initialized registration term to the original first convolution."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.registration = torch.nn.Conv1d(17, original.out_channels, original.kernel_size,
                                            padding=original.padding, bias=False).to(e.DEV)
        torch.nn.init.zeros_(self.registration.weight)

    def forward(self, values):
        width = self.original.in_channels
        native = self.original(values[:, :width].contiguous())
        return native + self.registration(values[:, width:].contiguous())


def context(net, arm, inputs, fixed, background):
    visible, with_background = ARMS[arm]
    assert net.hide_time == (not visible)
    native = f.get_context(net, inputs, fixed, "full")
    assert torch.equal(native[:, -6:], fixed[:, 6:])
    assert background.numel() == 515 and torch.isfinite(background).all()
    registration = F.pad(background, (0, 29)).reshape(1, 17, 32).expand(len(native), -1, -1)
    if not with_background:
        registration = torch.zeros_like(registration)
    return torch.cat((native, registration), dim=1)


def plan():
    old = f.read(time_study.OUT / "plan.json")
    hashes = dict(old["sources"])
    for path in (Path(__file__), Path(previous.__file__), r.PREV / "full_context_results/historical_features.pt",
                 time_study.OUT / "images.json", time_study.OUT / "plan.json"):
        hashes[str(path)] = e.sha(path)
    assert all(e.sha(Path(k)) == v for k,v in hashes.items())
    r.freeze(OUT / "plan.json", dict(groups={k:list(v) for k,v in ARMS.items()},
        replay=old["rx"], confirmation=NEW, new_tx=90016, hardware_seed=962211,
        seeds=list(f.SEEDS), snrs=list(f.SNRS), quality_mse=d.last.CUT, sources=hashes,
        primary="On the new 16 receivers compare background-only (t masked) versus time-only for joint passes at the historical frozen RF gate. Require positive in both 8-RX halves and both seeds and receiver-paired 95% lower bound above zero for a stable improvement.",
        other="Report both simple effects of background, both simple effects of timestep, their interaction, and image quality. The previous timestep cohort is a replication/diagnostic only. No threshold or arm selection from either cohort.",
        receiver="All four arms retain the native bounded pilot direction, already corrected local I/Q, short enrollment mean, references, channel, noise and coarse image. Same checkpoint, 108 paired historical AdamW updates, matched noise; native 8-step sampler, two draws, 16 terminal corrections per draw. t=off masks only the denoiser embedding. 515-D additional input only uses the 25 enrollment packets."))


def train(seed, codec, rf, bank, link, stat):
    e.seed(seed)
    original = time_study.ActiveReceiver(seed).model
    original.project = InputProjection(original.project)
    nets = {}
    for arm, (visible, _) in ARMS.items():
        net = copy.deepcopy(original).train().requires_grad_(True)
        net.hide_time = not visible
        nets[arm] = net
    target = OUT / f"weights_{seed}.pt"
    if target.exists():
        assert e.sha(target) == f.read(target.with_suffix(".json"))["sha256"]
        states = torch.load(target, map_location=e.DEV, weights_only=True)
        for arm, net in nets.items():
            net.load_state_dict(states[arm])
    else:
        opts = {k:torch.optim.AdamW(v.parameters(), lr=.00035, fused=e.DEV.type=="cuda") for k,v in nets.items()}
        e.seed(seed + 9296)
        for step in range(108):
            roster = torch.randperm(32, device=e.DEV)[:5]
            labels = torch.randint(5, (64,), device=e.DEV)
            ids = torch.randperm(4500, device=e.DEV)[:69]
            image = bank[ids[5:]]
            obs,truth,inputs,fixed,bg,anchors = previous.receive(link, codec, rf, stat, e.P["train_rx"][step%6],
                f.SNRS[(step//6)%3], bank[ids[:5]], image, roster, roster[labels], 4970000+2*step)
            desired = bands.cap(obs.bands, bands.gather(truth-obs.bands, bands.pick))-fixed
            eps = torch.randn_like(desired)
            t = torch.randint(e.P["diffusion_T"], (len(labels),), device=e.DEV)
            for arm, net in nets.items():
                loss, predicted = net.predict_training(desired/net.scale, context(net,arm,inputs,fixed,bg), t, eps)
                coeff = bands.put(obs.bands, bands.cap(obs.bands,fixed+predicted*net.scale))
                logits = torch.einsum("bd,kad->bka", rf(coeff[:,1]), anchors).mean(2)
                loss = loss + 2*F.mse_loss(codec.decode(e.inverse(coeff[:,0])),image) + .12*F.cross_entropy(14*logits,labels)
                opts[arm].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
                opts[arm].step()
            if (step+1)%36 == 0:
                print("trained",seed,step+1,flush=True)
        tmp = target.with_suffix(".tmp")
        torch.save({k:n.state_dict() for k,n in nets.items()}, tmp)
        os.replace(tmp, target)
        e.save_json(target.with_suffix(".json"), {"sha256":e.sha(target)})
    for arm,net in nets.items():
        assert bool(net.project.registration.weight.count_nonzero()) == ARMS[arm][1]
    return {("diffusion",arm):net.eval().requires_grad_(False) for arm,net in nets.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan()
    e.seed(72)
    bank,_ = e.images()
    codec,rf = e.load_backbones()
    stat = d.historical_features()
    link = r.get_link()
    nets = {s:train(s,codec,rf,bank,link,stat) for s in f.SEEDS}
    lp = e.lpips_model()
    for stage,rxs,tx,hw,source in (
        ("replay",time_study.RX,time_study.TX,961211,time_study.OUT),
        ("confirmation",NEW,90016,962211,OUT),
    ):
        dest = OUT / stage
        (dest/"test").mkdir(parents=True, exist_ok=True)
        with patch.object(previous.prior,"OUT",source), patch.object(previous.prior,"RX",rxs):
            pics = previous.prior.fresh_images()
        link = r.get_link()
        d.last.prev.paired.extend_link(link, hw, tx+16*len(rxs),max(rxs)+1)
        with patch.object(previous,"OUT",dest), patch.object(previous,"context",context):
            for i,rx in enumerate(rxs):
                known = torch.arange(5,device=e.DEV) + tx+16*i
                unknown = torch.arange(8,device=e.DEV) + tx+16*i+5
                for snr in f.SNRS:
                    previous.cell(rx,snr,pics[37*i:37*i+37],known,unknown,nets,link,codec,rf,stat,lp,"test")
                print(stage,rx,flush=True)


if __name__=="__main__":
    main()
