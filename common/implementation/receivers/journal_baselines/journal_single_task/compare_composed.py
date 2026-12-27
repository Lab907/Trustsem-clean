"""Pair complete-payload reconstructions with the frozen independent I/Q authenticator."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "semantic_guidance"
OUT = ROOT / "composed_receivers"
CASES = ("Guo", "SGD-JSCC", "TrustSem")
TARGET = 56


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(image, auth, threshold):
    for field in ("rx", "tx", "source"):
        np.testing.assert_array_equal(image[field], auth[field])
    keys = np.unique(auth[["rx", "tx", "source"]])
    assert len(keys) == len(auth) == 6656
    legal = auth["image_ok"] >= 0
    np.testing.assert_array_equal(legal, image["image_ok"] >= 0)
    assert legal.sum() == 2560 and (~legal).sum() == 4096
    passed = auth["valid"] & (auth["score"] > threshold)
    correct = legal & passed & (auth["winner"] == auth["tx"])
    image_ok = image["image_ok"] == 1
    joint = image_ok & correct
    return dict(images=int(image_ok.sum()), correct=int(correct.sum()),
                unknown=int((~legal & passed).sum()), joint=int(joint.sum())), joint


def rate(count, n=2560):
    return f"{100*count/n:.2f}"


def plot(snr_rows, destination=None):
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if font in font_manager.get_font_names():
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(13, 5.4))
    fig.subplots_adjust(left=.07, right=.985, top=.78, bottom=.16)
    fig.text(.07,.925,"独立图像与 RF 接收机组合的同包联合通过率",fontsize=19,weight="bold")
    fig.text(.07,.855,"每档 2,560 个合法包，三种方法均误收 56 / 4,096 个未知包。阴影标出主工作点 8 dB。",fontsize=11)
    x = np.arange(len(snr_rows))
    ax.axvspan(5.56, 6.44, color="#e3f3ef")
    for i,(name, color, label) in enumerate(zip(CASES, ("#506e95","#bc743a","#057e70"),
                   ("Guo + MSCBAM-DDPM","SGD-JSCC + MSCBAM-DDPM","TrustSem"))):
        ax.bar(x+(i-1)*.235,[v[name]["joint"]/25.6 for v in snr_rows.values()],.22,
               label=label,color=color,zorder=2)
    ax.set(xticks=x,xticklabels=list(snr_rows),ylabel="同包联合通过率（%）",
           xlabel="SNR（dB，各档等距显示）",ylim=(0,105),xlim=(-.6,len(snr_rows)-.4))
    ax.grid(axis="y",color="#d9e1e6",lw=.6,zorder=0)
    ax.legend(ncols=3,loc="upper left",frameon=False,fontsize=9)
    fig.savefig(destination or OUT/"joint_snr.png",dpi=175)
    plt.close(fig)


def main():
    dev = read_json(ROOT/"iq_choice.json")
    rf_name = dev["primary"]
    assert rf_name == "MSCBAM-DDPM-IQ" and dev["selected"] == "distance"
    archived = read_json(ROOT/"verified.json")
    frozen = read_json(ROOT/"frozen_8db.json")["methods"]
    image_archive = read_json(IMAGES/"results.json")["snr"]
    snrs = sorted(archived, key=float)
    assert len(snrs) == 13 and set(snrs) == set(image_archive)
    results, frozen8, paired8, rows = {}, {}, {}, []
    for snr in snrs:
        with np.load(ROOT/f"iq_{snr}.npz") as z:
            rf = z["rf"]
        with np.load(ROOT/f"packets_{snr}.npz") as z:
            trust = z["TrustSem"]
        results[snr] = {}
        indications = {}
        for name in CASES:
            if name == "TrustSem":
                auth, image, key = trust, trust, name
            else:
                auth, key = rf, rf_name
                with np.load(IMAGES/f"{name}_{snr}.npz") as z:
                    image = z["packets"]
            for field in ("rx","tx","source"):
                np.testing.assert_array_equal(trust[field], auth[field])
            cut = archived[snr]["cuts"][key]
            result, indications[name] = collect(image, auth, cut)
            expected = archived[snr]["methods"][key]
            assert result["correct"] == expected["tar"]
            assert result["unknown"] == expected["unknown"] == TARGET
            if name == "TrustSem":
                assert result["joint"] == expected["joint"] and result["images"] == expected["image"]
            else:
                assert result["images"] == image_archive[snr][name]["metrics"]["image"]
            results[snr][name] = result
            rows.append(("matched_test_ROC",snr,name,cut,result))
            if snr == "8":
                cut = frozen[key]["threshold"]
                f, _ = collect(image, auth, cut)
                expected = frozen[key]["test"]
                assert f["correct"] == expected["tar"] and f["unknown"] == expected["unknown"]
                if name == "TrustSem":
                    assert f["joint"] == expected["joint"]
                frozen8[name] = f
                rows.append(("frozen_8dB_calibration",snr,name,cut,f))
        if snr == "8":
            for name in CASES[:2]:
                a, b = indications["TrustSem"], indications[name]
                paired8[name] = dict(only_trust=int((a & ~b).sum()),only_combination=int((b & ~a).sum()))
    OUT.mkdir(exist_ok=True)
    with (OUT/"counts.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("threshold_protocol","snr_dB","image_method","rf_method","rf_threshold","legal_total",
                         "unknown_total","image_pass","correct_accept","false_accept","joint_pass",
                         "image_pct","correct_pct","false_accept_pct","joint_pct"))
        for protocol,snr,name,cut,r in rows:
            writer.writerow((protocol,snr,name,rf_name if name!="TrustSem" else name,cut,2560,4096,
                             r["images"],r["correct"],r["unknown"],r["joint"],rate(r["images"]),
                             rate(r["correct"]),rate(r["unknown"],4096),rate(r["joint"])))
    plot(results)
    lines = ["# 完整载荷图像重建与独立前导认证的逐包组合","",
             "两条组合使用在开发集选定并冻结的 MSCBAM-DDPM 完整 I/Q 适配版与平方距离打分。"
             "注册时每身份 5 条实收前导，每个查询读 1 帧。Guo 使用 8 步、2 个候选，"
             "SGD-JSCC 使用本包粗图边缘引导、16 步。TrustSem 沿用同队列冻结的 8 dB 模型。","",
             "RX33700–33715。各档 2,560 个合法包、4,096 个未知包。按接收机、发射机及源图核对逐包记录，"
             "在图像 PSNR ≥ 18.338 dB 且正确识别并放行时计入联合通过。"
             "本次重用已保存的推理输出并重新配对，采用相同发送事件与独立接收网络。","",
             "## 测试 ROC 等误收比较","","每格依次为图像达标、RF 正确放行、联合通过百分比。未知误收均为 56/4,096。","",
             "| SNR（dB） | Guo + MSCBAM-DDPM | SGD-JSCC + MSCBAM-DDPM | TrustSem |","|---:|---:|---:|---:|"]
    for s,methods in results.items():
        cells = [" / ".join(rate(methods[n][m]) for m in ("images","correct","joint")) for n in CASES]
        lines.append("| "+" | ".join([s,*cells])+" |")
    lines += ["","## 8 dB 独立标定后冻结门槛","",
              "标定机 RX33004–33007，目标上限 14/1,024。下表给出测试集实际计数。","",
              "| 接收机方案 | 图像达标 | RF 正确放行 | 未知误收 | 联合通过 |","|---|---:|---:|---:|---:|"]
    for name,f in frozen8.items():
        label = name + " + MSCBAM-DDPM" if name != "TrustSem" else name
        lines.append("| "+" | ".join([label,*[str(f[k]) for k in ("images","correct","unknown","joint")]])+" |")
    lines += ["","## 8 dB 等误收下的配对差异",""]
    for name,p in paired8.items():
        lines.append(f"- 相对 {name} 组合，仅 TrustSem 联合通过 {p['only_trust']} 包，仅组合联合通过 {p['only_combination']} 包。")
    if (OUT/"latency.json").is_file():
        bench = read_json(OUT/"latency.json")
        lines += ["","## 8 dB 接收端开销","",
                  f"在 {bench['gpu']} 上，从同包两段前导和完整载荷到图像与认证判决计时。批量为 1，"
                  "两台接收机各预热三次，各取 13 条查询。测试排除发送、信道仿真、离线训练和注册建库。"
                  "独立 RF 组合缓存注册均值与尺度，TrustSem 沿用现有入口。参数计入接收侧部署的神经网络模块，"
                  "含组合建库的扩散器，以及 TrustSem 做 GDP 时使用的图像编码器。训练专用类别中心和固定矩阵不计入。",
                  "","| 方法 | 网络参数 | 单包中位时延（ms） | 四分位区间（ms） |","|---|---:|---:|---:|"]
        for name, timing in bench["results"].items():
            label = name + " + MSCBAM-DDPM" if name!="TrustSem" else name
            lines.append(f"| {label} | {timing['deployed_neural_parameters']:,} | {timing['median_ms']:.2f} | "
                         f"{timing['q25_ms']:.2f}–{timing['q75_ms']:.2f} |")
        lines += ["","[逐次计时记录](latency.json) · [计时实现](../benchmark_composed.py)"]
    lines += ["","[逐档计数与门槛](counts.csv) · [联合通过率图](joint_snr.png) · [逐包统计代码](../compare_composed.py)"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[8:]))


if __name__ == "__main__":
    main()
