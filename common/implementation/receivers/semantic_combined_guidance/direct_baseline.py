"""Supplement the locked experiment with raw reception and RF-projection-only baselines."""
from collections import defaultdict

import numpy as np
import torch

from run_combined import OUT, bands, e, f, fresh_batch, image_sets, p
from report_combined import digest, read, save_rows


def decision(score, valid, winner, threshold):
    accept = valid & (score > threshold)
    return accept[:160] & (winner[:160] == np.repeat(np.arange(5), 32)), int(accept[160:].sum())


@torch.no_grad()
def main():
    plan = read(OUT/"plan.json")
    lock = read(OUT/"lock.json")
    assert digest(OUT/"plan.json") == lock["plan"]
    assert digest(OUT/"fresh_images.json") == lock["fresh_images"]
    assert digest(p.OUT/"images.json") == plan["replay_images"]
    assert digest(f.OUT/"thresholds.json") == read(f.OUT/"lock.json")["cuts"]
    cuts = read(f.OUT/"thresholds.json")
    e.seed(72)
    bank, _ = e.images()
    replay, fresh = image_sets(bank)
    link = p.link_for_holdout()
    rng = np.random.default_rng(plan["hardware_seed"])
    for field, size in (("tx",plan["tx_start"]+16*len(plan["confirmation"])), ("rx",max(plan["confirmation"])+1)):
        old = getattr(link,field)
        extra = old.new_tensor(rng.normal(size=(size-len(old),12)))
        setattr(link,field,torch.cat((old,extra)))
    codec, rf = e.load_backbones()
    rows = []
    for cohort,images,make_batch in (("replay",replay,p.batch_for),("confirmation",fresh,fresh_batch)):
        for rx in plan[cohort]:
            for snr in plan["snr"]:
                obs,_,fixed,anchors,pics = make_batch(rx,snr,images,link,codec,rf)
                projected = bands.put(obs.bands,fixed)
                assert torch.equal(projected[:,0],obs.bands[:,0])
                decoded = codec.decode(e.inverse(obs.bands[:160,0]))
                raw_mse = (decoded-pics).square().flatten(1).mean(1).cpu().numpy()
                raw_psnr = -10*np.log10(np.maximum(raw_mse,1e-12))
                raw = f.common.scores(rf,obs.bands,anchors)
                locked = f.common.scores(rf,projected,anchors)
                for sd in plan["seeds"]:
                    key = f"{sd}/{snr}"
                    with np.load(OUT/"packets"/f"{sd}_{rx}_{snr}.npz") as z:
                        for k in ("score","winner","valid"):
                            assert np.array_equal(locked[k].cpu().numpy(),z[k])
                        raw_rf,raw_fa = decision(*(raw[k].cpu().numpy() for k in ("score","valid","winner")), cuts[key+"/direct"])
                        assert cuts[key+"/fixed"] == plan["rf_cuts"][key]
                        fixed_rf,fixed_fa = decision(z["score"],z["valid"],z["winner"],cuts[key+"/fixed"])
                        joint = fixed_rf & (z["both__mse"]<=plan["quality_mse"])
                        methods = [("raw",raw_mse,raw_psnr,raw_rf,raw_fa),("projection",raw_mse,raw_psnr,fixed_rf,fixed_fa)]
                        for arm in ("post8","both","post16","fixed32"):
                            methods.append((arm,z[arm+"__mse"],z[arm+"__psnr"],fixed_rf,fixed_fa))
                        for name,mse,psnr,legal,fa in methods:
                            mask = legal & (mse<=plan["quality_mse"])
                            rows.append(dict(cohort=cohort,rx=rx,snr=snr,seed=sd,method=name,
                                             joint=int(mask.sum()),rf=int(legal.sum()),fa=fa,
                                             psnr=float(psnr.mean(dtype=np.float64)),added=int((joint & ~mask).sum()),
                                             lost=int((mask & ~joint).sum())))
    assert len(rows)==2*16*3*2*6
    save_rows(OUT/"direct_baseline_by_condition.csv",rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"],row["method"]].append(row)
    labels = dict(raw="原始直接接收",projection="仅固定 RF 前导投影",post8="扩散＋末端 8 次",
                  both="扩散＋每步引导＋末端 8 次",post16="扩散＋末端 16 次",fixed32="固定 RF 投影＋确定性末端 32 次")
    lines = ["# 补测原始直接接收基线","",
             "在上一轮的冻结观测协议上重放两组接收事件。原始直接接收使用实收系数、原图像解码器、原始 RF 评分和历史直接接收阈值。仅固定 RF 前导投影保留原始语义系数，并切换到生成实验共用的 RF 判决。所有方法使用同一批注册包、查询及图像达标线。"]
    for cohort,label in (("replay","上一轮 16 台"),("confirmation","新 16 台")):
        lines.extend(["",f"## {label}","",
                      "|方法|联合通过 /15360|组合相对该方法新增 / 丢失|TAR|未知误收率|平均 PSNR (dB)|",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm,title in labels.items():
            values=groups[cohort,arm]
            total=lambda k:sum(row[k] for row in values)
            lines.append(f"|{title}|{total('joint')}|{total('added')} / {total('lost')}|{100*total('rf')/15360:.3f}%|{100*total('fa')/24576:.3f}%|{np.mean([r['psnr'] for r in values]):.4f}|")
    lines.extend(["","每组包括两种子共用的 7,680 次不同合法接收事件，共 15,360 条合法评估记录。按原标定规则分别使用已归档的 RF 阈值，本次没有重新拟合。所有 192 个条件的固定 RF 分数、最近身份与有效位均与先前归档逐包相同。原始直接接收与仅投影两行是事后补充对照。"])
    report="\n".join(lines)+"\n"
    (OUT/"DIRECT_BASELINE.md").write_text(report,encoding="utf8")
    print(report.encode("ascii","backslashreplace").decode())


if __name__=="__main__":
    main()
