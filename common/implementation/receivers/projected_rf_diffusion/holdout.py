"""One untouched cohort for the final algorithm, with code and split frozen before evaluation."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from receiver import ProjectedDiffusionReceiver, ROOT, f, study
from projected_rf_diffusion import CalibratedProjectedReceiver, evaluate as first, verify_score as checked
from projected_rf_diffusion.results_report import digest, save

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/holdout"
RECEIVERS = list(range(9300,9308))
HARDWARE, FIRST_TX, IMAGE = 643172, 180800, 643173


def report():
    plan = f.read(OUT/"plan.json")
    assert all(digest(Path(p))==h for p,h in plan["sources"].items())
    stats, hashes = [], {}
    methods = ("projected","unconstrained","final")
    for rx in RECEIVERS:
        for snr in f.SNRS:
            for seed in f.SEEDS:
                name = f"{rx}_{snr}_{seed}.npz"
                a, b = OUT/"third"/name, OUT/"final/third"/name
                hashes[name] = [digest(a),digest(b)]
                with np.load(a) as z,np.load(b) as v:
                    good = z["image_mse"]<=plan["quality_mse"]
                    np.testing.assert_array_equal(v["image_mse"],z["image_mse"])
                    rows = {}
                    for method in methods:
                        key = method+"_" if method!="final" else ""
                        pack = v if method=="final" else z
                        score, valid, winner = (pack[key+k] for k in ("score","valid","winner"))
                        if method=="final":
                            for k in ("score","valid","winner"):
                                np.testing.assert_array_equal(pack[k],z["projected_"+k])
                        accept = valid & (score>float(z["threshold"]))
                        hit = winner[:160]==np.arange(5).repeat(32)
                        eq = valid & (score>np.sort(score[160:][valid[160:]])[-6])
                        assert eq[160:].sum()==5
                        err = pack[key+"rf_mse"]
                        rows[method] = dict(legal=int((hit&accept[:160]).sum()),unknown=int(accept[160:].sum()),
                            joint=int((good&hit&accept[:160]).sum()),matched=int((good&hit&eq[:160]).sum()),
                            legal_mse=float(err[:160].mean()),unknown_mse=float(err[160:].mean()))
                    stats.append(dict(rx=rx,seed=seed,snr=snr,changed=int(v["actual"].sum()),arms=rows))
    totals = {}
    for method in methods:
        rows = [r["arms"][method] for r in stats]
        totals[method] = {k:(float(np.mean([x[k] for x in rows])) if "mse" in k else sum(x[k] for x in rows)) for k in rows[0]}
        totals[method]["worst_far"] = max(x["unknown"] for x in rows)/256
    ds = np.array([np.mean([r["arms"]["final"]["legal_mse"]-r["arms"]["projected"]["legal_mse"] for r in stats if r["rx"]==rx]) for rx in RECEIVERS])
    rng = np.random.default_rng(20261210)
    ci = np.quantile(ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(1),[.025,.975]).tolist()
    changed=sum(r["changed"] for r in stats)
    lower=sum(ds<0).item()
    save(OUT/"summary.json",dict(totals=totals,cells=stats,changed=changed,receivers_with_lower_legal_error=lower,
                                  legal_mse_difference_interval=ci))
    lines=["# 锁定实现后的第三批确认","",
           "RX9300–9307 使用新仿真硬件、发射机和 296 张另行冻结的 CIFAR-100 内容。5、15、25 dB 和两个训练种子，合计 7,680 条合法、12,288 条未知评估记录。两个种子共享同一接收事件。所有推理权重和阈值直接冻结沿用。","",
           "|方法|TAR|未知误收率|最差条件误收率|同包联合通过|事后每条件 5/256 误收下的联合通过|合法 RF MSE|未知 RF MSE|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,label in zip(methods,("固定前导投影","固定投影后直接写回扩散","固定投影＋认证分数约束的扩散")):
        r=totals[m]
        lines.append(f'|{label}|{r["legal"]:,}/7,680 ({r["legal"]/7680:.3%})|{r["unknown"]:,}/12,288 ({r["unknown"]/12288:.3%})|{r["worst_far"]:.3%}|{r["joint"]:,}|{r["matched"]:,}|{r["legal_mse"]:.8f}|{r["unknown_mse"]:.8f}|')
    improvement=1-totals["final"]["legal_mse"]/totals["projected"]["legal_mse"]
    lines+=["",f"新版实际修改了 {changed:,}/19,968 条记录的 RF 系数。合法包三个 RF 目标带相对仿真参考的平均 MSE 降低 {improvement:.2%}，{lower}/8 台接收机的均值下降。按接收机配对自举的 MSE 差（新版减固定投影）95% 区间为 [{ci[0]:.6f}, {ci[1]:.6f}]。总分数、匹配身份、有效标志和图像质量逐包验证。",""]
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf8")
    save(OUT/"verification.json",dict(packet_file_sha256=hashes,plan_sha256=digest(OUT/"plan.json"),
        summary_sha256=digest(OUT/"summary.json"),report_sha256=digest(OUT/"REPORT.md"),checked_cells=len(stats)))


def main():
    for p in (OUT/"third",OUT/"final/third"):
        p.mkdir(parents=True,exist_ok=True)
    study.e.seed(72)
    src = first.OUT
    with patch.multiple(first,HERE=OUT,OUT=OUT,NEW=RECEIVERS,IMAGE_SEED=IMAGE):
        images=first.confirmation_images()
    ours={r["sha256"] for r in f.read(OUT/"confirmation_images.json")}
    for previous in (src/"confirmation_images.json",first.previous.OUT/"images.json"):
        assert ours.isdisjoint(r["sha256"] for r in f.read(previous))
    initial=f.read(src/"plan.json")["sources"]
    files=[HERE/n for n in ("__init__.py","calibrated_receiver.py","evaluate.py","verify_score.py","receiver.py","holdout.py")]
    files += [OUT/"confirmation_images.json",src/"calibrated/plan.json"]
    plan=dict(receivers=RECEIVERS,hardware_seed=HARDWARE,tx_start=FIRST_TX,image_seed=IMAGE,
              sources={**initial,**{str(p):digest(p) for p in files}},quality_mse=study.d.last.CUT,
              criterion="Exact per-query score, identity, validity and joint preservation; separately measure changed RF coefficients and error vs transmitter reference.")
    f.common.freeze(OUT/"plan.json",plan)
    old={sd:ProjectedDiffusionReceiver(sd) for sd in f.SEEDS}
    new={sd:CalibratedProjectedReceiver(sd) for sd in f.SEEDS}
    link=f.common.get_link()
    first.previous.base.d.last.prev.paired.extend_link(link,HARDWARE,FIRST_TX+16*len(RECEIVERS),RECEIVERS[-1]+1)
    with patch.object(first,"OUT",OUT),patch.object(checked,"OUT",OUT/"final"):
        for i,rx in enumerate(RECEIVERS):
            ids=torch.arange(13,device=study.e.DEV)+FIRST_TX+16*i
            for snr in f.SNRS:
                pics=images[37*i:37*i+37]
                first.cell("third",rx,snr,ids,pics,link,old)
                checked.verify_cell("third",rx,snr,ids,pics,link,new)
            print("holdout",rx,flush=True)
    report()


if __name__=="__main__":
    main()
