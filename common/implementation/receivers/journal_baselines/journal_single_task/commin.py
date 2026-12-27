"""CommIN (ICASSP 2024, Alg. 1) receiver adaptation for the fixed CIFAR-100 wire format."""
import argparse
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt import load_models
from compare_composed import OUT as COMPOSED, collect, read_json
from fingerprint_readout import simulator_transmitter, get_data
from train import DEV, HERE, SNRS, PilotFrontend, sweep, training_bank

OUT = COMPOSED / "commin"
SEED = 42371


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


class LiftingPair(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        def subnet():
            return nn.Sequential(nn.Conv2d(channels+1, 24, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(24, channels, 3, padding=1))
        self.predict = subnet()
        self.update = subnet()

    def forward(self, coarse, detail, noise):
        detail = detail - self.predict(torch.cat((coarse, noise), 1))
        coarse = coarse + self.update(torch.cat((detail, noise), 1))
        return coarse, detail

    def inverse(self, coarse, detail, noise):
        coarse = coarse - self.update(torch.cat((detail, noise), 1))
        detail = detail + self.predict(torch.cat((coarse, noise), 1))
        return coarse, detail


class Degradation(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.pairs = nn.ModuleList([LiftingPair(channels), LiftingPair(channels)])

    def forward(self, image, noise):
        # Redundant full-resolution split keeps every observed RGB value available.
        coarse = F.avg_pool2d(image, 3, 1, 1, count_include_pad=False)
        detail = image - coarse
        for pair in self.pairs:
            coarse, detail = pair(coarse, detail, noise)
        return coarse, detail

    def inverse(self, coarse, detail, noise):
        for pair in reversed(self.pairs):
            coarse, detail = pair.inverse(coarse, detail, noise)
        return coarse + detail


def condition(level, image):
    return (level.clamp(.01, 6).log() / 4).expand(-1, 1, *image.shape[2:])


def fit(net, tx, decoder):
    with torch.no_grad():
        images, _, (index, eq, level, *_) = training_bank(tx)
        decoded = torch.cat([decoder(chunk) for chunk in eq.split(128)]) * 2 - 1
        train_ids, = torch.where(index < 4500)
        validation = torch.where(index >= 4500)[0][::5]
    opt = torch.optim.AdamW(net.parameters(), lr=.0006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3800, eta_min=.00005)
    best = math.inf
    log = []
    for step in range(1, 3801):
        batch = train_ids[torch.randint(len(train_ids), (32,), device=DEV)]
        clean = images[index[batch]] * 2 - 1
        coarse, _ = net(clean, condition(level[batch], clean))
        loss = F.mse_loss(coarse, decoded[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 3800:
            with torch.no_grad():
                errors = []
                for v in validation.split(64):
                    clean = images[index[v]] * 2 - 1
                    noise = condition(level[v], clean)
                    c, d = net(clean, noise)
                    torch.testing.assert_close(net.inverse(c, d, noise), clean, atol=2e-6, rtol=1e-5)
                    errors.append((c-decoded[v]).square().flatten(1).mean(1))
                error = float(torch.cat(errors).mean())
            log.append(dict(step=step, validation_mse=error))
            if error < best:
                best = error
                torch.save(net.state_dict(), OUT/"inn.pt")
            print("INN", step, error, flush=True)
    save("training.json", dict(seed=SEED, records=log, train_images=4500, validation_images=500,
                               selected_step=min(log, key=lambda x:x["validation_mse"])["step"]))


def reconstruct(observation, level, prior, net, steps, strength, generator):
    y = observation * 2 - 1
    noise = condition(level, y)
    x = torch.randn(y.shape, device=y.device, generator=generator)
    sigmas = torch.logspace(math.log10(5), math.log10(.015), steps, device=y.device)
    cumulative = (1 + sigmas.square()).reciprocal()
    for i, sigma in enumerate(sigmas):
        a = cumulative[i]
        prior_a = cumulative[i+1] if i+1 < steps else a.new_tensor(1.)
        ratio = a / prior_a
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            scaled = x/a.sqrt()
            x0 = (scaled - sigma*prior(scaled, sigma.expand(len(x),1,1,1))).clamp(-1,1)
            _, detail = net(x0, noise)
            constrained = net.inverse(y, detail, noise)
            grad, = torch.autograd.grad((constrained-x0).square().sum(), x)
        x = (ratio.sqrt()*(1-prior_a)*x.detach() + prior_a.sqrt()*(1-ratio)*x0.detach())/(1-a)
        if i+1 < steps:
            std = ((1-prior_a)*(1-ratio)/(1-a)).clamp_min(0).sqrt()
            x = x + std*torch.randn(x.shape, device=x.device, generator=generator)
        x = x - strength*grad
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite CommIN reconstruction")
    return ((x+1)/2).clamp(0,1)


@torch.no_grad()
def observations(link, groups, sources, snr, decoder):
    front = PilotFrontend(link.pilot)
    for i, (rx, ids, _, query, truth) in enumerate(groups):
        nonce = 6000000 + 1000*rx + round(10*snr)//5 + 1
        sweep.e.acquire(link, query, ids.repeat_interleave(32), rx, snr, nonce)
        pre, y, level = front.observations(link.estimator.raw)
        n = len(truth)
        eq = front.equalize(y[:n], front.channel(pre[:n]), level[:n])
        src = sources[37*i+5:37*(i+1)]
        yield rx, ids, src, decoder(eq), level[:n], truth


def draw(observation, level, models, net, steps, strength, seed):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    return torch.cat([reconstruct(y, s, models["rgb_prior"], net, steps, strength, generator)
                      for y,s in zip(observation.split(32), level.split(32))])


def report(rows, choice):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = ("Guo", "CommIN", "TrustSem")
    table = ["# Guo、CommIN 与新版 TrustSem 的同包比较", "",
             "RX33700–33715。每档 2,560 个合法包，测试 ROC 上各方法均误收 56/4,096 个未知包。"
             "每格为图像达标率 / RF 合法正确放行率 / 同包联合通过率（%）。图像线为 PSNR ≥ 18.338 dB。", "",
             "| SNR（dB） | Guo＋独立 RF | CommIN＋独立 RF | TrustSem |", "|---:|---:|---:|---:|"]
    for snr, row in rows.items():
        cells = [" / ".join(f"{row[n][k]*100/2560:.2f}" for k in ("images","correct","joint")) for n in names]
        table.append("| " + " | ".join([snr, *cells]) + " |")
    table.extend(["", "Guo 和 CommIN 读取同一完整载荷，身份判决复用同包同一套 MSCBAM-DDPM-IQ 的冻结输出。"
                  "按接收机、发射机和源图核对后，对两个达标标记逐包求交。Guo 与 TrustSem 使用上轮归档。", "",
                  f"CommIN 基于论文算法 1。本地使用 32×32 CIFAR-100、固定发送端、独立 RGB 解码器、"
                  f"紧凑 RGB 扩散先验及按前导估计噪声条件化的双层可逆网络。4 台开发接收机的 2、8、20 dB 用于选参，"
                  f"以达标数优先、平均 MSE 破平，选出 {choice['steps']} 步、梯度系数 {choice['strength']}。"
                  f"下游 RF 和测试结果均未用于选择 CommIN 超参数。", "",
                  "另测独立解码器的粗图（coarse）以及开发集选择的粗图与扩散输出加权平均（dev_blend）。"
                  f"后者的扩散权重为 {choice['extra_blend']}。评估按单次训练、本地适配解释，"
                  "原作者在 CelebA-HQ 上使用 1,000 步，关注感知质量。", "",
                  "[原论文](https://doi.org/10.1109/ICASSP48485.2024.10448462) · "
                  "[开发集选择](selection.json) · [全部计数及粗图消融](results.json) · [对照图](comparison.png)"])
    if (OUT/"blend.json").exists():
        extra = read_json(OUT/"blend.json")
        table.extend(["", "## 允许接收端混合粗图与扩散输出", "",
                      f"在相同开发包上同时选择步数、引导系数和混合比例，得到 {extra['steps']} 步、"
                      f"引导系数 {extra['strength']}、扩散占比 {extra['weight']:.0%}。"
                      "下表为这个额外本地选项的百分比。身份打分与上表的两条基线相同。", "",
                      "| SNR（dB） | 图像达标 | RF 正确放行 | 同包联合通过 |","|---:|---:|---:|---:|"])
        for s, row in extra["snr"].items():
            table.append("| " + " | ".join([s]+[f"{row[k]/25.6:.2f}" for k in ("images","correct","joint")])+" |")
        table.extend(["","[增强适配计数](blend.json)"])
    (OUT/"REPORT.md").write_text("\n".join(table)+"\n", encoding="utf8")
    if "Microsoft YaHei" in font_manager.get_font_names():
        plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    x = np.arange(len(rows))
    for ax, key, title in zip(axes, ("images","joint"), ("图像达标率", "同包联合通过率")):
        for i,(name,label,color) in enumerate(zip(names, ("Guo + 独立 RF", "CommIN + 独立 RF", "TrustSem"),
                                                  ("#506e95","#bc743a","#057e70"))):
            ax.bar(x+(i-1)*.25,[v[name][key]/25.6 for v in rows.values()],.24,label=label,color=color)
        ax.set(ylabel=title+"（%）",ylim=(0,105))
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(ncol=3,loc="lower right")
    axes[1].set(xticks=x, xticklabels=list(rows), xlabel="SNR（dB，各档等距显示）")
    fig.suptitle("同一批发送事件下的图像与联合表现｜每档未知误收 56/4,096")
    fig.tight_layout()
    fig.savefig(OUT/"comparison.png",dpi=160)
    plt.close(fig)


def selection(tx, models, net):
    link, groups, sources = get_data("development", tx)
    options = [(steps,zeta) for steps in (8,16,32) for zeta in (.05,.1,.2,.3,.5,.8)]
    options += [(steps,zeta) for steps in (64,128) for zeta in (.1,.2,.3)]
    totals = {op:[0,0.] for op in options}
    blend = {op:{w:[0,0.] for w in (0.,.25,.5,.75,1.)} for op in options}
    for snr in (2,8,20):
        for rx, _, _, y, s, truth in observations(link, groups[:4], sources, snr, models["decoder"]):
            for steps, strength in options:
                key = (steps, strength)
                result = draw(y, s, models, net, steps, strength, sweep.sampling_seed(rx,snr,1701))
                for w, item in blend[key].items():
                    mse = (torch.lerp(y,result,w)-truth).square().mean((1,2,3))
                    item[0] += int((mse <= sweep.original.CUT).sum())
                    item[1] += float(mse.double().sum())
                totals[key] = list(blend[key][1.])
        print("development", snr, "complete", flush=True)
    key = max(options, key=lambda k:(totals[k][0], -totals[k][1]))
    safeguard = max(blend[key], key=lambda w:(blend[key][w][0], -blend[key][w][1]))
    save("selection.json", dict(steps=key[0],strength=key[1],extra_blend=safeguard,
         dev_receivers=[g[0] for g in groups[:4]], dev_sources=list(map(int,sources[:148])),
         dev_tx=[j for g in groups[:4] for j in g[1].tolist()],
         results=[dict(steps=k[0],strength=k[1],pure=totals[k],blend=blend[k]) for k in options]))


def evaluate(mode, tx, models, net):
    if mode == "select":
        selection(tx, models, net)
        return
    choice = read_json(OUT/"selection.json")
    link, groups, sources = get_data("test", tx)
    assert set(choice["dev_receivers"]).isdisjoint(g[0] for g in groups)
    assert set(choice["dev_sources"]).isdisjoint(sources)
    assert set(choice["dev_tx"]).isdisjoint(j for g in groups for j in g[1].tolist())
    locked = read_json(COMPOSED/"wiener/results.json")
    if mode == "blend-test":
        # Select the best combination over the entire development grid, independent of the pure row.
        best = max(((count, -error, float(weight), candidate["strength"], candidate["steps"])
                    for candidate in choice["results"] for weight,(count,error) in candidate["blend"].items()),
                   key=lambda item:item[:2])
        _, _, weight, strength, steps = best
        counts = {}
        for snr in SNRS:
            label = f"{snr:g}"
            with np.load(HERE/f"iq_{label}.npz") as archive:
                auth = archive["rf"]
            images = auth.copy()
            for i,(rx,ids,src,y,s,truth) in enumerate(observations(link, groups, sources, snr, models["decoder"])):
                section = slice(i*416,(i+1)*416)
                np.testing.assert_array_equal(auth["rx"][section], rx)
                np.testing.assert_array_equal(auth["tx"][section],ids.repeat_interleave(32).cpu().numpy())
                np.testing.assert_array_equal(auth["source"][section], np.tile(src,13))
                result = draw(y,s,models,net,steps,strength,sweep.sampling_seed(rx,snr,1701))
                mse = (torch.lerp(y,result,weight)-truth).square().mean((1,2,3))
                images["image_ok"][i*416:i*416+len(truth)] = (mse<=sweep.original.CUT).cpu().numpy()
            counts[label], _ = collect(images, auth, locked[label]["thresholds"]["MSCBAM-DDPM-IQ"])
            assert counts[label]["unknown"] == 56 and counts[label]["correct"] == locked[label]["methods"]["Guo"]["correct"]
            print("blend", label, counts[label], flush=True)
        save("blend.json",dict(steps=steps,strength=strength,weight=weight,development_images=best[0],snr=counts))
        if (OUT/"results.json").exists():
            report(read_json(OUT/"results.json")["snr"], choice)
        return
    rows = {}
    for snr in SNRS:
        label = f"{snr:g}"
        with np.load(HERE/f"iq_{label}.npz") as archive:
            auth = archive["rf"]
        legal = auth["image_ok"] >= 0
        flags = {name: auth.copy() for name in ("CommIN","coarse","dev_blend")}
        psnr = {name:[] for name in flags}
        for i,(rx, ids, src, y, s, truth) in enumerate(observations(link,groups,sources,snr,models["decoder"])):
            result = draw(y,s,models,net,choice["steps"],choice["strength"],sweep.sampling_seed(rx,snr,1701))
            section = slice(i*416, (i+1)*416)
            np.testing.assert_array_equal(auth["rx"][section], rx)
            np.testing.assert_array_equal(auth["tx"][section], ids.repeat_interleave(32).cpu().numpy())
            np.testing.assert_array_equal(auth["source"][section], np.tile(src,13))
            np.testing.assert_array_equal(legal[section], np.arange(416)<len(truth))
            for name, image in (("CommIN",result),("coarse",y),("dev_blend",torch.lerp(y,result,choice["extra_blend"]))):
                mse = (image-truth).square().mean((1,2,3))
                flags[name]["image_ok"][i*416:i*416+len(truth)] = (mse<=sweep.original.CUT).cpu().numpy()
                psnr[name].extend((-10*mse.log10()).cpu().tolist())
        reference = locked[label]
        cut = reference["thresholds"]["MSCBAM-DDPM-IQ"]
        rows[label] = {}
        for name, records in flags.items():
            r, _ = collect(records,auth,cut)
            r["psnr"] = float(np.mean(psnr[name]))
            assert r["unknown"] == 56 and r["correct"] == reference["methods"]["Guo"]["correct"]
            rows[label][name] = r
        with np.load(HERE/"semantic_guidance"/f"Guo_{label}.npz") as archive:
            guo, _ = collect(archive["packets"], auth, cut)
            assert guo == reference["methods"]["Guo"]
        rows[label].update(Guo=guo, TrustSem=reference["methods"]["TrustSem"])
        np.savez_compressed(OUT/f"packets_{label}.npz", **{name:item["image_ok"] for name,item in flags.items()},
                            rx=auth["rx"], tx=auth["tx"], source=auth["source"])
        print("test", label, rows[label], flush=True)
    save("results.json",dict(paper="10.1109/ICASSP48485.2024.10448462", legal=2560, unknown=4096,
                            rf="MSCBAM-DDPM-IQ", snr=rows))
    report(rows, choice)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "select", "test", "blend-test"])
    mode = parser.parse_args().mode
    OUT.mkdir(exist_ok=True, parents=True)
    sweep.e.seed(SEED)
    tx = simulator_transmitter()
    models, _, _ = load_models()
    models.requires_grad_(False)
    net = Degradation().to(DEV)
    if mode == "train":
        fit(net, tx, models["decoder"])
    else:
        net.load_state_dict(torch.load(OUT/"inn.pt", map_location=DEV, weights_only=True))
        evaluate(mode, tx, models, net.eval().requires_grad_(False))


if __name__ == "__main__":
    main()
