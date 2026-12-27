"""Reconstruct joint decisions from the archived per-packet image errors and RF scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
PREV=HERE.parent/"semantic_step_guidance/results"
FIT=HERE.parent/"fixed_projection_gdp/results"
LABELS=dict(each8="扩散，逐步引导 8 次",post8="扩散，末端 8 次",
            both="扩散，逐步 8 次＋末端 8 次",post16="扩散，末端 16 次",
            fixed8="直接接收，末端 8 次",fixed16="直接接收，末端 16 次",fixed32="直接接收，末端 32 次")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_rows(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compute(cohort,receivers,plan):
    data=[]
    paired=[]
    scores_by_event={}
    fair={sd:{} for sd in plan["seeds"]}
    for rx in receivers:
        for snr in plan["snr"]:
            for sd in plan["seeds"]:
                name=f"{sd}_{rx}_{snr}.npz"
                with np.load(OUT/"packets"/name) as z:
                    score,valid,winner=(z[k] for k in ("score","valid","winner"))
                    assert len(score)==416 and np.isfinite(score).all()
                    signature=hashlib.sha256(score.tobytes()+valid.tobytes()+winner.tobytes()).hexdigest()
                    assert signature==scores_by_event.setdefault((rx,snr),signature)
                    historical=plan["rf_cuts"][f"{sd}/{snr}"]
                    passed=valid & (score>historical)
                    rf=(winner[:160]==np.repeat(np.arange(5),32)) & passed[:160]
                    fa=int(passed[160:].sum())
                    mask={}
                    image_flags={}
                    for arm in plan["arms"]:
                        mse=z[arm+"__mse"]
                        assert len(mse)==160 and np.allclose(-10*np.log10(mse),z[arm+"__psnr"],atol=7e-6)
                        image_flags[arm]=mse<=plan["quality_mse"]
                        mask[arm]=image_flags[arm]&rf
                        data.append(dict(cohort=cohort,rx=rx,seed=sd,snr=snr,arm=arm,
                                         images=int(image_flags[arm].sum()),rf=int(rf.sum()),
                                         fa=fa,joint=int(mask[arm].sum()),
                                         **{k:float(z[arm+"__"+k].mean(dtype=np.float64)) for k in ("psnr","ssim","lpips")}))
                    for arm in plan["arms"]:
                        if arm!="both":
                            paired.append(dict(cohort=cohort,rx=rx,seed=sd,snr=snr,reference=arm,
                                               added=int((mask["both"]&~mask[arm]).sum()),
                                               lost=int((mask[arm]&~mask["both"]).sum())))
                    fair[sd][rx,snr]=[image_flags[k] for k in ("fixed8","fixed16","fixed32")]
                    if cohort=="replay":
                        with np.load(PREV/"packets"/name) as old:
                            for k in ("score","valid","winner"):
                                assert np.array_equal(old[k],z[k]), (name,k)
                            for k,prior in (("each8","each"),("post8","post8_each_draw"),("fixed8","fixed8")):
                                assert np.array_equal(image_flags[k],old[prior+"__mse"]<=plan["quality_mse"]), (name,k)
    first,second=plan["seeds"]
    for key,val in fair[first].items():
        assert np.array_equal(val,fair[second][key])
    return data,paired


def summary(rows):
    cells=len(rows)
    total=lambda k:sum(r[k] for r in rows)
    return dict(joint=total("joint"),images=total("images"),rf=total("rf"),fa=total("fa"),
                tar=100*total("rf")/(cells*160),far=100*total("fa")/(cells*256),
                worst=100*max(r["fa"] for r in rows)/256,within1=sum(r["fa"]<=2 for r in rows),
                **{k:float(np.mean([r[k] for r in rows])) for k in ("psnr","ssim","lpips")})


def main(partial):
    plan=read(OUT/"plan.json")
    lock=read(OUT/"lock.json")
    assert lock==dict(plan=digest(OUT/"plan.json"),fresh_images=digest(OUT/"fresh_images.json"))
    assert plan["previous_plan"]==digest(PREV/"plan.json") and plan["replay_images"]==digest(PREV/"images.json")
    assert plan["runner"]==digest(HERE/"run_combined.py")
    assert not set(plan["replay"]).intersection(plan["confirmation"])
    assert {x["sha256"] for x in read(PREV/"images.json")}.isdisjoint(x["sha256"] for x in read(OUT/"fresh_images.json"))
    assert len({x["sha256"] for x in read(OUT/"fresh_images.json")})==592
    earlier=read(PREV/"plan.json")
    for source,checksum in earlier["sources"].items():
        assert digest(Path(source))==checksum
    for sd,checksum in plan["frozen_weights"].items():
        assert digest(FIT/f"weights_{sd}.pt")==checksum
        for snr in plan["snr"]:
            bounds=[]
            for rx in read(FIT/"plan.json")["historical_fit"]:
                with np.load(FIT/"packets"/f"{sd}_{rx}_{snr}.npz") as z:
                    unknown=z["fixed__score"][160:][z["fixed__valid"][160:]]
                    bounds.append(np.sort(unknown)[::-1][5])
            assert max(bounds)==plan["rf_cuts"][f"{sd}/{snr}"]
    data=[]
    pairs=[]
    phases=["replay"] if partial else ["replay","confirmation"]
    result={}
    output=["# 双阶段语义观测引导与相同梯度预算对照","",
            "语义扩散的两个候选从相同的两份初始噪声出发。组合方法在八步反向去噪的每个干净估计上进行一次观测引导，再对每个完整候选校正八次，最后平均两个候选的语义残差。末端 16 次对照使用相同的扩散权重与初始噪声，并在每个候选结束时完成全部 16 次校正。两者每包各调用观测梯度 32 次。直接接收的确定性对照从本包的观测系数出发。","",
            "语义带 1、2、4 可更新，RF 使用固定前导投影。每次尝试将候选图重新编码并经估计信道预测实收载荷，在残差幅度限制内，仅接纳降低该包观测误差的更新。每个新发射机用五包注册，按训练种子和信噪比沿用历史 RF 阈值。语义达标线为 "+f"{-10*np.log10(plan['quality_mse']):.3f} dB。原图只用于离线评价。",""]
    for cohort in phases:
        ids=plan[cohort]
        rows,paired=compute(cohort,ids,plan)
        data+=rows
        pairs+=paired
        metrics={a:summary([r for r in rows if r["arm"]==a]) for a in plan["arms"]}
        if cohort=="replay":
            assert [metrics[a]["joint"] for a in ("each8","post8","fixed8")]==[14111,14186,14192]
        result[cohort]=dict(metrics=metrics, contrasts={})
        ref=metrics["both"]
        output.extend([f"## {'上一轮队列复测' if cohort=='replay' else '新队列确认'} · RX{ids[0]}–{ids[-1]}","",
                       "|方法|每包梯度次数|前八台联合|后八台联合|联合合计 / 15360|图像达标|平均 PSNR (dB)|SSIM|LPIPS|",
                       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for a in plan["arms"]:
            m=metrics[a]
            joint_a=sum(r["joint"] for r in rows if r["arm"]==a and r["rx"] in ids[:8])
            output.append(f"|{LABELS[a]}|{plan['gradients_per_query'][a]}|{joint_a}|{m['joint']-joint_a}|{m['joint']}|{m['images']}|{m['psnr']:.4f}|{m['ssim']:.5f}|{m['lpips']:.5f}|")
        output.extend(["",f"各方法共用冻结 RF 判决。TAR {ref['tar']:.3f}%（{ref['rf']}/15360），未知误收率 {ref['far']:.3f}%（{ref['fa']}/24576），最差条件 {ref['worst']:.3f}%，误收率≤1%的条件 {ref['within1']}/96。","",
                       "|组合方法相对各对照|新增联合|丢失联合|净变化|按接收机自举的联合通过率差 95% 区间（百分点）|","|---|---:|---:|---:|---:|"])
        boot=np.random.default_rng(612819).integers(0,8,(20000,2,8))
        for a in plan["arms"]:
            if a=="both":
                continue
            items=[r for r in paired if r["reference"]==a]
            diffs=np.array([sum(r["added"]-r["lost"] for r in items if r["rx"]==i) for i in ids])
            samples=(diffs[:8][boot[:,0]].sum(1)+diffs[8:][boot[:,1]].sum(1))*100/15360
            low,high=np.percentile(samples,[2.5,97.5])
            gain,loss=[sum(r[k] for r in items) for k in ("added","lost")]
            assert gain-loss==ref["joint"]-metrics[a]["joint"]
            result[cohort]["contrasts"][a]=dict(gain=gain,loss=loss,net=gain-loss,low_pp=low,high_pp=high)
            output.append(f"|{LABELS[a]}|{gain}|{loss}|{gain-loss:+d}|[{low:+.3f}, {high:+.3f}]|")
        output.append("")
        output.extend(["|信噪比|组合联合通过 / 5120|比末端 8 次|比末端 16 次|","|---|---:|---:|---:|"])
        for snr in plan["snr"]:
            quantities={a:sum(r["joint"] for r in rows if r["snr"]==snr and r["arm"]==a)
                        for a in ("both","post8","post16")}
            joint=quantities["both"]
            output.append(f"|{snr} dB|{joint}|{joint-quantities['post8']:+d}|{joint-quantities['post16']:+d}|")
        output.append("")
    if partial:
        print(json.dumps(result["replay"],ensure_ascii=True))
        return
    fresh=result["confirmation"]
    combined=fresh["metrics"]["both"]
    vs8=fresh["contrasts"]["post8"]
    vs16=fresh["contrasts"]["post16"]
    output[2:2]=[f"在另取的 16 台仿真接收机上，组合方法联合通过 {combined['joint']}/15360。相对仅末端 8 次净变化 {vs8['net']:+d} 条，相对相同梯度预算的仅末端 16 次净变化 {vs16['net']:+d} 条。三个方案逐包共用同一个 RF 放行决定。",""]
    output.extend(["## 复核与适用范围","",
        "每组含 16 台仿真接收机、5/15/25 dB、两组训练种子。两种子共享接收事件，因此每组的 15,360 条合法评估记录来自 7,680 次不同的合法接收事件。两组使用分开的接收机、发射机和 CIFAR-100 测试图像。置信区间在两批八台接收机内分别重抽接收机，保留两种子和三个信噪比的配对。梯度次数统计观测校正调用量，实际耗时未测。","",
        "已独立复核旧队列三项对照的逐包图像达标标志、RF 分数、匹配身份和有效位，按冻结的阈值重新计算全部联合判决。结果仅覆盖当前仿真链路、强度、步数和质量线。","",
        "运行本实验目录中的 run_combined.py 生成冻结队列和逐包结果，运行 report_combined.py 重算本报告。运行环境沿用原工程的 CIFAR-100 数据、冻结权重和接收机。"])
    save_rows(OUT/"conditions.csv",data)
    save_rows(OUT/"paired.csv",pairs)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    (OUT/"REPORT.md").write_text("\n".join(output)+"\n",encoding="utf8")
    print("Reconstructed",len(data),"condition/method rows.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay-only",action="store_true")
    main(parser.parse_args().replay_only)
