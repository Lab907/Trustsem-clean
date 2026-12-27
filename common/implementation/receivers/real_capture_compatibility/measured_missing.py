"""Real Wi-Fi fragment erasure recovery with a separately trained masked latent denoiser."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

import evaluate as m
from measured_review import ARCHIVE, OUT, save_rows
from radio import save_json
from section4.ingest.api import IMAGE_RE, ROW_RE, frame_length

SEED = 71234
STEPS = 600
DRAWS = 2
FLOOR = 0.0146621533
BATCH = 8


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_codec():
    cfg = m.read_json(m.PROJECT / "0_v17_core/configs/section4/20260919-215256-semantic-decoder.json")["profiles"]["rgb"]
    ckpt = Path(cfg["checkpoint"])
    assert m.sha(ckpt) == cfg["checkpoint_sha256"]
    sys.path.insert(0, str(ckpt.parents[1] / "src"))
    from jscc_payload.model import RGBJSCC
    codec = RGBJSCC()
    codec.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"), strict=True)
    return codec.to(m.DEV).eval().requires_grad_(False), ckpt.parents[1] / "data"


def measured_layouts(z, reference):
    # The reference codewords are used only here, to identify ground truth off-line.
    pieces = defaultdict(set)
    for ref in reference:
        raw = z.read(ref["member"])
        assert digest(raw) == ref["sha256"] and len(raw) == 65536
        for i in range(55):
            part = raw[1200*i:1200*i+frame_length(i)]
            pieces[i, digest(part)].add(int(ref["source_index"]))
    examples, full, excluded = [], Counter(), []
    inventory = Counter()
    for tx in m.PLAN["enrolled_transmitters"]:
        for rx in m.PLAN["evaluation_receivers"]:
            parent = f"data/tx-J{tx}/payload/rx-J{rx}/"
            n_image = None
            seen = set()
            for line in z.read(parent + "rounds.md").decode("utf-8-sig").splitlines():
                header = IMAGE_RE.fullmatch(line.strip())
                if header:
                    n_image = int(header.group(1))
                entry = ROW_RE.fullmatch(line.strip())
                if not entry:
                    continue
                rep, total, frame_text, count, planned = entry.groups()
                name = parent + f"{n_image}_round_{rep}_of_{total}.bin"
                assert name not in seen and n_image is not None and int(planned) == 55
                seen.add(name)
                ids = [int(i) for i in frame_text.split(",")] if int(count) else []
                assert len(ids) == int(count)
                inventory["logged"] += 1
                if not ids:
                    excluded.append(dict(member=name, reason="empty"))
                    continue
                raw = z.read(name)
                buf = np.zeros(65536, np.uint8)
                mask = np.zeros(65536, bool)
                possible = None
                offset = 0
                for i in ids:
                    size = frame_length(i)
                    chunk = raw[offset:offset+size]
                    offset += size
                    sl = slice(1200*i, 1200*i+size)
                    if mask[sl].any():
                        assert buf[sl].tobytes() == chunk
                    buf[sl] = np.frombuffer(chunk, np.uint8)
                    mask[sl] = True
                    options = pieces.get((i, digest(chunk)), set())
                    possible = options.copy() if possible is None else possible & options
                assert offset == len(raw)
                if len(possible) != 1:
                    excluded.append(dict(member=name, reason="ambiguous_or_unmatched"))
                    continue
                source = possible.pop()
                if mask.all():
                    full[source] += 1
                    continue
                latent, valid = m.unpack_payload(buf, mask, "zero")
                meta = dict(tx=tx, rx=rx, member=name, source=source, fragments=len(set(ids)))
                examples.append((meta, latent, valid))
    assert inventory["logged"] == sum(full.values()) + len(examples) + len(excluded)
    return examples, full, excluded


class Denoiser(nn.Module):
    def __init__(self, input_channels=50, output_channels=16):
        super().__init__()
        self.entry = nn.Conv2d(input_channels, 48, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.SiLU(), nn.Conv2d(48, 48, 3, dilation=d, padding=d),
                                                  nn.SiLU(), nn.Conv2d(48, 48, 1)) for d in (1, 2, 1))
        self.head = nn.Conv2d(48, output_channels, 1)

    def predict(self, inputs):
        h = self.entry(inputs)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)

    def forward(self, state, observed, mask, a, b):
        spatial = state[:, :1]
        return self.predict(torch.cat([state, observed, mask, a.expand_as(spatial), b.expand_as(spatial)], dim=1))


def training_latents(codec, bank, rows, test_indices):
    prohibited = {digest(bank[i].tobytes()) for i in test_indices}
    train = [int(r["bank_index"]) for r in rows if r["experiment_split"] == "source-train"
             and r["rgb_sha256"] not in prohibited and int(r["bank_index"]) not in test_indices]
    assert train and all(digest(bank[i].tobytes()) == rows[i]["rgb_sha256"] for i in train)
    assert not prohibited.intersection(rows[i]["rgb_sha256"] for i in train)
    def images(ix):
        return torch.from_numpy(bank[ix].transpose(0,3,1,2).copy()).to(m.DEV).float()/255
    with torch.no_grad():
        clean = torch.cat([codec.normalized_encode(images(train[i:i+16])) for i in range(0,len(train),16)])
    return clean, train


def fragment_ids():
    return (torch.arange(8192,device=m.DEV)//150).reshape(8,32,32).repeat_interleave(2,dim=0)


def train_prior(clean, train):
    model = Denoiser().to(m.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    # Fragment IDs on the wire follow [complex pair, row, column].
    ids = fragment_ids()
    history = []
    for step in range(STEPS):
        x = clean[torch.randint(len(clean),(24,),device=m.DEV)]
        t = torch.rand(len(x),1,1,1,device=m.DEV) * (math.pi/2)
        a, b = t.cos(), t.sin()
        drop = 0.04 + 0.85*torch.rand(len(x),1,device=m.DEV)
        keep = (torch.rand(len(x),55,device=m.DEV) >= drop)[:,ids].float()
        noise = torch.randn_like(x)
        state = keep*x + (1-keep)*(a*x+b*noise)
        vel = model(state, keep*x, keep, a, b)
        loss = ((1-keep)*(vel-(a*noise-b*x)).square()).sum()/(1-keep).sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        history.append(loss.item())
    path = OUT / "measured_mask_denoiser.pt"
    torch.save(dict(weights=model.state_dict(), seed=SEED, training_indices=train, steps=STEPS),path)
    return model.eval().requires_grad_(False), dict(images=len(train), steps=STEPS, seed=SEED,
               checkpoint_sha256=m.sha(path), train_first50=float(np.mean(history[:50])),
               train_last50=float(np.mean(history[-50:])))


def train_control(clean, train, gaussian):
    torch.manual_seed(SEED)
    model = Denoiser(32, 32 if gaussian else 16).to(m.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    ids = fragment_ids()
    # The two control models see the exact same clean examples and synthetic erasures.
    generator = torch.Generator(device=m.DEV).manual_seed(SEED+2)
    for _ in range(STEPS):
        idx = torch.randint(len(clean),(24,),device=m.DEV,generator=generator)
        x = clean[idx]
        rate = 0.04 + 0.85*torch.rand(len(x),1,device=m.DEV,generator=generator)
        keep = (torch.rand(len(x),55,device=m.DEV,generator=generator) >= rate)[:,ids].float()
        pred = model.predict(torch.cat([keep*x, keep],dim=1))
        if gaussian:
            mean, log_std = pred.chunk(2,dim=1)
            log_std = log_std.clamp(-5,3)
            error = 0.5*(mean-x).square()*(-2*log_std).exp() + log_std
        else:
            error = (pred-x).square()
        loss = (error*(1-keep)).sum()/(1-keep).sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.step()
    name = "gaussian" if gaussian else "mean"
    path = OUT / ("measured_mask_"+name+".pt")
    torch.save(dict(weights=model.state_dict(), seed=SEED, training_indices=train, steps=STEPS),path)
    return model.eval().requires_grad_(False), m.sha(path)


def decode(codec, z):
    return codec.decoder(torch.cat([z,torch.ones_like(z)],1))


@torch.no_grad()
def candidate_latents(model, z, keep, generator):
    outputs = []
    ts = torch.linspace(math.pi/2,0,9,device=z.device)
    for _ in range(DRAWS):
        noise = torch.randn(z.shape,device=z.device,generator=generator)
        state = keep*z + (1-keep)*noise
        for t, nxt in zip(ts[:-1], ts[1:]):
            a, b = t.cos(), t.sin()
            v = model(state,z,keep,a.reshape(1,1,1,1),b.reshape(1,1,1,1))
            clean, eps = a*state-b*v, b*state+a*v
            state = keep*z + (1-keep)*(nxt.cos()*clean+nxt.sin()*eps)
        assert torch.equal(state[keep.bool()],z[keep.bool()])
        outputs.append(state)
    return outputs


@torch.no_grad()
def candidates(model, codec, z, keep, generator):
    return [decode(codec,state) for state in candidate_latents(model,z,keep,generator)]


def observation_refine(codec, start, z, keep, steps):
    # Receiver-only image update: re-encode the candidate and compare received entries.
    def error(x):
        return ((codec.normalized_encode(x)-z).square()*keep).sum((1,2,3))/keep.sum((1,2,3))
    x = start.detach()
    step_size = x.new_full((len(x),1,1,1),0.005)
    checks = {}
    for step in range(steps):
        x.requires_grad_(True)
        err = error(x)
        grad, = torch.autograd.grad(err.sum(),x)
        with torch.no_grad():
            norm = grad.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-12)
            proposal = (x - step_size*grad/norm).clamp(0,1)
            ok = (error(proposal) < err).view(-1,1,1,1)
            x = torch.where(ok, proposal, x).detach()
            step_size = torch.where(ok,step_size,step_size/2)
        if step+1 in (16,32):
            checks[step+1] = x
    return checks


def summarize(rows):
    result = {}
    for method in sorted({r["method"] for r in rows}):
        subset = [r for r in rows if r["method"] == method]
        result[method] = dict(records=len(subset), images=len({r["source"] for r in subset}),
                              passed=sum(r["mse"] <= FLOOR for r in subset),
                              **{k:float(np.mean([r[k] for r in subset])) for k in ("psnr","ssim","lpips")})
    return result


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    OUT.mkdir(exist_ok=True)
    assert m.sha(ARCHIVE) == m.PLAN["archive_sha256"]
    codec, data_dir = load_codec()
    bank = np.load(data_dir / "selected_rgb_uint8.npy", mmap_mode="r")
    with (m.RESULTS / "image_metrics.csv").open(encoding="utf8") as f:
        reference = list(csv.DictReader(f))
    truth = m.read_json(m.PROJECT / "0_v17_core/configs/section4/20260919-222752-rgb-first100-source-reference.json")
    assert m.sha(data_dir / "selected_rgb_uint8.npy") == truth["source_hashes"][truth["source_bank"]]
    with (data_dir / "images_manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    with ZipFile(ARCHIVE) as z:
        examples, full, excluded = measured_layouts(z,reference)
    assert len({r["source_index"] for r in reference}) == 100
    for r in reference:
        i = int(r["source_index"])
        assert digest(bank[i].tobytes()) == truth["source_rows"][i]["rgb_sha256"]
    print("Matched partials",len(examples),"intact",sum(full.values()),"excluded",len(excluded),flush=True)
    clean, train = training_latents(codec,bank,manifest,{int(r["source_index"]) for r in reference})
    model, run = train_prior(clean,train)
    print("Trained prior",run,flush=True)
    mean_net, run["mean_sha256"] = train_control(clean,train,False)
    gauss_net, run["gaussian_sha256"] = train_control(clean,train,True)
    metric = m.lpips_model()
    rng = torch.Generator(device=m.DEV).manual_seed(SEED+1)
    gaussian_rng = torch.Generator(device=m.DEV).manual_seed(SEED+3)
    rows = []
    for start in range(0,len(examples),BATCH):
        batch = examples[start:start+BATCH]
        z = torch.from_numpy(np.stack([x[1] for x in batch])).to(m.DEV)
        keep = torch.from_numpy(np.stack([x[2] for x in batch])).to(m.DEV).float()
        with torch.no_grad():
            base = decode(codec,z)
            draws = candidates(model,codec,z,keep,rng)
            local = torch.cat([z,keep],dim=1)
            mean = decode(codec,z+(1-keep)*mean_net.predict(local))
            location, log_std = gauss_net.predict(local).chunk(2,dim=1)
            scale = log_std.clamp(-5,3).exp()
            gaussian_images = []
            for _ in range(DRAWS):
                noise = torch.randn(z.shape,device=z.device,generator=gaussian_rng)
                gaussian_images.append(decode(codec,z+(1-keep)*(location+noise*scale)))
        refined = observation_refine(codec,base,z,keep,32)
        corrected = [observation_refine(codec,x,z,keep,16)[16] for x in draws]
        preds = dict(zero=base,mean=mean,gaussian=torch.stack(gaussian_images).mean(0),
                     zero_obs16=refined[16],zero_obs32=refined[32],
                     diffusion=torch.stack(draws).mean(0),diffusion_obs16=torch.stack(corrected).mean(0))
        # Ground truth becomes available only for scoring the completed predictions.
        target = torch.from_numpy(bank[[x[0]["source"] for x in batch]].transpose(0,3,1,2).copy()).to(m.DEV).float()/255
        with torch.no_grad():
            for name,pred in preds.items():
                numbers = {k:v.cpu().tolist() for k,v in m.quality(metric,pred,target).items()}
                for j, (meta,_,_) in enumerate(batch):
                    rows.append(dict(**meta,method=name,**{k:v[j] for k,v in numbers.items()}))
        if start % 40 == 0:
            print("Evaluated",min(start+BATCH,len(examples)),flush=True)
    assert all(np.isfinite(r[k]) for r in rows for k in ("mse","psnr","ssim","lpips"))
    assert len(rows) == len(examples)*7
    save_rows(OUT / "semantic_events.csv",rows)
    complete_ref = {int(r["source_index"]):r for r in reference}
    complete_mean = {k:sum(n*float(complete_ref[i][k]) for i,n in full.items())/sum(full.values())
                     for k in ("psnr","ssim","lpips")}
    save_json(OUT / "semantic.json", dict(training=run, archive_sha256=m.PLAN["archive_sha256"],complete=sum(full.values()),
              complete_passed=sum(n for i,n in full.items() if float(complete_ref[i]["mse"]) <= FLOOR),
              complete_baseline_means=complete_mean, excluded=excluded, partial=len(examples), evaluated=summarize(rows),
              partial_by_rx={str(rx):summarize([r for r in rows if r["rx"]==rx]) for rx in m.PLAN["evaluation_receivers"]}))
    print(json.dumps(summarize(rows)),flush=True)


if __name__ == "__main__":
    main()

