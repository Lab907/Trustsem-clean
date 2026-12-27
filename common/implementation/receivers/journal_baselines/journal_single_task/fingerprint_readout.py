"""Cross-task test: reconstruct solely from the RF baseline's frozen 52-D payload embedding."""
import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from iq_check import ComplexInputID, EnvelopeDDPM, get_data, paired, score_record
from train import DEV, HERE, SNRS, PilotFrontend, iq, latent, sweep
from evaluate_yin import count
from loss_weights import release
from radio import Codec
from yin import RGB


OUT = HERE / "fingerprint_readout"
OLD = "MSCBAM-DDPM-IQ"
NAME = "MSCBAM-DDPM-fingerprint52"
CONTROLS = ("SING-Zero", "SC-CAD2M", "TrustSem")


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def simulator_transmitter():
    # The harness recreates the same on-air codewords. Only the TX weights are installed.
    weights = torch.load(release.artifact(json_read(release.LOCK), "codec"),
                         weights_only=True, map_location=DEV)
    codec = Codec().to(DEV)
    del codec.decoder
    codec.encoder.load_state_dict({k[len("encoder."):]: v for k, v in weights.items()
                                   if k.startswith("encoder.")})
    return SimpleNamespace(codec=codec.eval().requires_grad_(False))


class ImageReadout(nn.Module):
    """Yin comparison's independent readout architecture, with a 52-D input."""
    def __init__(self):
        super().__init__()
        self.expand = nn.Sequential(nn.Linear(52,512), nn.SiLU(), nn.Linear(512,512))
        self.rgb = RGB().read

    def forward(self, fingerprint):
        if fingerprint.ndim != 2 or fingerprint.shape[1] != 52:
            raise ValueError("The image readout only takes 52-D RF fingerprints")
        return self.rgb(self.expand(fingerprint).reshape(-1,8,8,8))


@torch.no_grad()
def payload_features(identity, scale, front, raw):
    pre, payload, noise = front.observations(raw)
    # Same baseline front-end as the complete-payload experiment. No pilot is
    # subtracted from the payload, which has no known reference sequence.
    equalized = front.equalize(payload, front.channel(pre), noise)
    return identity(latent(equalized)/scale)


@torch.no_grad()
def historical_features(tx_harness, identity, scale):
    images = sweep.e.images()[0][:5000]
    codes = torch.cat([tx_harness.codec.encode(batch) for batch in images.split(128)])
    link = sweep.f.common.get_link()
    front = PilotFrontend(link.pilot)
    blocks = []
    for repeat in range(6):
        for i, code in enumerate(codes.split(128)):
            n = len(code)
            tx = torch.randint(32,(n,),device=DEV)
            rx = torch.randint(10,16,(n,),device=DEV)
            snr = (torch.full((n,),8.,device=DEV) if repeat == 0 else
                   torch.empty(n,device=DEV).uniform_(0,25))
            link.acquire(code,tx,rx,snr,980000+100*repeat+i)
            blocks.append(payload_features(identity,scale,front,link.estimator.raw))
    return images, torch.cat(blocks).reshape(6,len(images),52)


def fit_readout(harness, identity, scale):
    images, features = historical_features(harness,identity,scale)
    model = ImageReadout().to(DEV)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3800,eta_min=.00008)
    best = float("inf")
    trace = []
    for step in range(1,3801):
        indices = torch.randint(4500,(64,),device=DEV)
        repeats = torch.randint(6,(64,),device=DEV)
        prediction = model(features[repeats,indices])
        loss = F.mse_loss(prediction,images[indices])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 400 == 0 or step == 3800:
            model.eval()
            with torch.no_grad():
                val = torch.cat([model(x) for x in features[0,4500:].split(64)])
                mse = F.mse_loss(val,images[4500:]).item()
            trace.append(dict(step=step,validation_mse=mse))
            if mse < best:
                best, selected = mse, step
                torch.save(model.state_dict(),OUT/"readout.pt")
            model.train()
    save_json(OUT/"fit.json",dict(train_images=4500,validation_images=500,seed=40831,
                                  steps=3800,selected_step=selected,trace=trace))
    model.load_state_dict(torch.load(OUT/"readout.pt", weights_only=True,map_location=DEV))
    print("Selected readout",selected,best,flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(harness, identity, aug, state, readout):
    link, groups, sources = get_data("test",harness)
    front = PilotFrontend(link.pilot)
    original = json_read(HERE/"verified.json")
    frozen = json_read(HERE/"frozen_8db.json")
    rf_rule = json_read(HERE/"iq_choice.json")["selected"]
    summary = {}
    for snr in SNRS:
        key = str(snr)
        with np.load(HERE/f"iq_{snr:g}.npz") as archive:
            previous = archive["rf"]
        rows = previous.copy()
        all_mse = []
        for i,(rx,ids,support,query,truth) in enumerate(groups):
            nonce = 6000000+1000*rx+round(10*snr)//5
            sweep.e.acquire(link,support,ids[:5].repeat_interleave(5),rx,snr,nonce)
            enroll = front.observations(link.estimator.raw)[0]
            sweep.e.acquire(link,query,ids.repeat_interleave(32),rx,snr,nonce+1)
            raw = link.estimator.raw
            observed = front.observations(raw)[0]
            features = payload_features(identity,state["input_scale"],front,raw)
            mse = (readout(features[:160])-truth).square().mean((1,2,3))
            assert torch.isfinite(mse).all()
            all_mse.append(mse.cpu().numpy())
            # Replay authentication, independent of the image readout, and check every packet.
            h = identity(iq(torch.cat((enroll,observed)),front)/state["input_scale"])
            seed = sweep.sampling_seed(rx,snr,1701)
            var = aug.draw(500,torch.Generator(device=DEV).manual_seed(seed+2)).reshape(25,20,52)
            expanded = F.normalize(h[:25,None]+var*state["std"],dim=-1)
            gallery = torch.cat((h[:25,None],expanded),1).reshape(5,105,52)
            score = paired.match(gallery,h[25:])[rf_rule]
            rank = score_record(score,ids,torch.isfinite(score).all(1))
            block = rows[i*416:(i+1)*416]
            assert (block["rx"] == rx).all()
            np.testing.assert_array_equal(block["tx"],ids.repeat_interleave(32).cpu().numpy())
            np.testing.assert_array_equal(block["source"],np.tile(sources[i*37+5:(i+1)*37],13))
            for field in ("winner","valid"):
                np.testing.assert_array_equal(rank[field],block[field])
            np.testing.assert_allclose(rank["score"],block["score"],rtol=1e-6,atol=1e-6)
            for threshold in ([original[key]["cuts"][OLD],frozen["methods"][OLD]["threshold"]]
                              if snr==8 else [original[key]["cuts"][OLD]]):
                np.testing.assert_array_equal(rank["valid"]&(rank["score"]>threshold),
                                              block["valid"]&(block["score"]>threshold))
            block["image_ok"][:160] = (mse<=sweep.original.CUT).cpu().numpy()
        metrics = count(rows,original[key]["cuts"][OLD])
        assert metrics["tar"] == original[key]["methods"][OLD]["tar"]
        assert metrics["unknown"] == 56
        np.savez_compressed(OUT/f"rf_{snr:g}.npz",rf=rows,image_mse=np.concatenate(all_mse))
        summary[key]=dict(unknown=56,cuts={n:original[key]["cuts"][n] for n in CONTROLS},
                          methods={n:original[key]["methods"][n] for n in CONTROLS})
        summary[key]["methods"][NAME]=metrics
        summary[key]["cuts"][NAME]=original[key]["cuts"][OLD]
        if snr==8:
            m=frozen["methods"]
            frozen["methods"]={**{n:m[n] for n in CONTROLS},
                               NAME:{**m[OLD],"test":count(rows,m[OLD]["threshold"])}}
            save_json(OUT/"frozen_8db.json",frozen)
        print(snr,metrics,flush=True)
    save_json(OUT/"verified.json",summary)


if __name__=="__main__":
    sweep.e.seed(40831)
    OUT.mkdir(exist_ok=True)
    harness=simulator_transmitter()
    weights=torch.load(HERE/"iq_weights.pt",weights_only=True,map_location=DEV)
    identity=ComplexInputID().to(DEV).eval().requires_grad_(False)
    aug=EnvelopeDDPM().to(DEV).eval().requires_grad_(False)
    identity.load_state_dict(weights["identity"])
    aug.load_state_dict(weights["aug"])
    readout=fit_readout(harness,identity,weights["input_scale"])
    evaluate(harness,identity,aug,weights,readout)
