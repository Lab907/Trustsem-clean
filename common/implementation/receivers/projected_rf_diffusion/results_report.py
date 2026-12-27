"""Independent aggregation from stored RF scores; needs only NumPy."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


METHODS = ("projected","unconstrained","protected")
LABELS = dict(projected="固定投影",unconstrained="固定投影＋直接写回扩散",protected="固定投影＋按认证结果选择扩散幅度")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    os.replace(tmp,path)


def report(out,plan):
    assert all(digest(Path(p))==h for p,h in plan["sources"].items())
    labels = np.arange(5).repeat(32)
    result = {}
    files = {}
    lines = ["# 固定投影后使用 RF 扩散的验证", "",
        "每包两次八步反向采样，共享模型同时输出语义和 RF 修正。语义沿用每候选 16 次末端校正。RF 将扩散修正叠加在固定投影上，对选定三带限幅后取两个候选的平均。三个方法共用真实注册包、冻结身份模型和原投影阈值。", "",
        "新方法从完整扩散修正开始。用真实注册包重算身份和分数，仅采用能保持投影路径匹配身份、有效标志和冻结阈值放行决定的幅度。依次尝试 1、1/2、1/4、1/8，否则采用原投影系数。线上只使用接收观测和注册包。", "",
        "主检验覆盖每个接收机、种子、信噪比的逐包决策；同时测试图像输出逐像素一致、重新编码最终 RF 系数能复算线上评分、未选 RF 带逐位一致。RF MSE 是三个目标带相对保留发射机硬件特征的仿真参考系数的均方误差，仅用于离线评价。", ""]
    for stage in ("replay","confirm"):
        cells = []
        expected = {f"{rx}_{snr}_{sd}.npz" for rx in plan[stage] for snr in plan["snrs"] for sd in plan["seeds"]}
        assert {p.name for p in (out/stage).glob("*.npz")}==expected
        for rx in plan[stage]:
            for sd in plan["seeds"]:
                for snr in plan["snrs"]:
                    p = out/stage/f"{rx}_{snr}_{sd}.npz"
                    files[f"{stage}/{p.name}"] = digest(p)
                    with np.load(p,allow_pickle=False) as z:
                        img = z["image_mse"]<=plan["quality_mse"]
                        cutoff = float(z["threshold"])
                        steps = z["step"]
                        changed = z["changed_coefficients"]
                        assert np.isin(steps,[0,*plan["strengths"]]).all() and not changed[steps==0].any()
                        flags = {}
                        record = dict(rx=rx,seed=sd,snr=snr,image_pass=int(img.sum()),methods={},
                            steps={str(s):int((steps==s).sum()) for s in [*plan["strengths"],0]},
                            changed_legal=int(changed[:160].sum()),changed_unknown=int(changed[160:].sum()))
                        for m in METHODS:
                            score,valid,winner = (z[m+"_"+k] for k in ("score","valid","winner"))
                            assert score.shape==valid.shape==winner.shape==(416,) and np.isfinite(score).all()
                            gate = valid & (score>cutoff)
                            true = winner[:160]==labels
                            hit = true & gate[:160]
                            matched_cut = np.sort(score[160:][valid[160:]])[-6]
                            empirical = valid & (score>matched_cut)
                            assert empirical[160:].sum()==5
                            flags[m] = (winner,valid,gate)
                            err = z[m+"_rf_mse"]
                            assert err.shape==(416,) and np.isfinite(err).all()
                            record["methods"][m] = dict(legal=int(hit.sum()),unknown=int(gate[160:].sum()),
                                joint=int((img&hit).sum()),matched_joint=int((img&true&empirical[:160]).sum()),
                                legal_rf_mse=float(err[:160].mean()),unknown_rf_mse=float(err[160:].mean()))
                        for a,b in zip(flags["projected"],flags["protected"]):
                            np.testing.assert_array_equal(a,b)
                        record["changed_scores"] = int(np.count_nonzero(z["protected_score"]!=z["projected_score"]))
                        if "archived_image_mse" in z:
                            old = z["archived_image_mse"]<=plan["quality_mse"]
                            record["archive_image_flag_changes"] = int(np.count_nonzero(old!=img))
                            hit = flags["projected"][2][:160] & (flags["projected"][0][:160]==labels)
                            record["archive_joint"] = int((old&hit).sum())
                        cells.append(record)
        def aggregate(rows):
            totals = {}
            for m in METHODS:
                ms = [c["methods"][m] for c in rows]
                totals[m] = dict(legal=sum(x["legal"] for x in ms),unknown=sum(x["unknown"] for x in ms),
                    joint=sum(x["joint"] for x in ms),matched_joint=sum(x["matched_joint"] for x in ms),
                    legal_rf_mse=float(np.mean([x["legal_rf_mse"] for x in ms])),
                    unknown_rf_mse=float(np.mean([x["unknown_rf_mse"] for x in ms])),
                    worst_far=max(x["unknown"] for x in ms)/256)
            return totals
        totals = aggregate(cells)
        n = len(cells)
        known,unknown = n*160,n*256
        steps = {str(s):sum(c["steps"][str(s)] for c in cells) for s in [*plan["strengths"],0]}
        changed = sum(c["changed_legal"]+c["changed_unknown"] for c in cells)
        score_changes = sum(c["changed_scores"] for c in cells)
        assert changed>0 and score_changes>0
        by_rx = {rx:aggregate([c for c in cells if c["rx"]==rx]) for rx in plan[stage]}
        mse_deltas = np.array([t["protected"]["legal_rf_mse"]-t["projected"]["legal_rf_mse"] for t in by_rx.values()])
        draws = np.random.default_rng(20261210).integers(len(mse_deltas),size=(10000,len(mse_deltas)))
        ci = np.quantile(mse_deltas[draws].mean(1),[.025,.975]).tolist()
        result[stage] = dict(cells=cells,totals=totals,by_receiver=by_rx,
            by_snr={s:aggregate([c for c in cells if c["snr"]==s]) for s in plan["snrs"]},
            step_counts=steps,actually_changed=changed,changed_scores=score_changes,legal_records=known,unknown_records=unknown,
            legal_rf_mse_difference_ci=ci,receivers_with_lower_legal_rf_mse=int((mse_deltas<0).sum()))
        lines += ["## "+("原 16 台复核" if stage=="replay" else "另外 16 台确认"),"",
                  f"合法 {known:,} 条、未知 {unknown:,} 条评估记录；两个模型种子共享接收事件。","",
                  "|方法|合法正确放行 / TAR|未知误收 / FAR|最差条件 FAR|同包联合通过|合法 RF MSE|事后等误收联合通过|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for m,t in totals.items():
            lines.append(f'|{LABELS[m]}|{t["legal"]:,} / {t["legal"]/known:.3%}|{t["unknown"]:,} / {t["unknown"]/unknown:.3%}|{t["worst_far"]:.3%}|{t["joint"]:,}|{t["legal_rf_mse"]:.8f}|{t["matched_joint"]:,}|')
        lines += ["",f"采用幅度（全部 {known+unknown:,} 条）的计数为 {steps}。实际改变 RF 系数 {changed:,} 条，实际改变分数 {score_changes:,} 条。逐条件、逐包的冻结门槛放行与身份变化均为 0。合法 RF MSE 在 {int((mse_deltas<0).sum())}/{len(by_rx)} 台下降；按接收机成组自举的平均差值 95% 区间为 [{ci[0]:.8f}, {ci[1]:.8f}]。",""]
        if stage=="replay":
            lines += [f'按原归档 160 条合法记录单独解码的图像达标标志，与在线 416 条一批有 {sum(c["archive_image_flag_changes"] for c in cells)} 处差异；其固定投影联合通过为 {sum(c["archive_joint"] for c in cells):,} 条。上表全部方法在同一在线批次逐像素比较。',""]
    lines += ["冻结门槛下的身份和放行相同是推理规则的性质。认证结果不能据此声称优于投影。最后一列对每个评估条件事后取 5/256 误收，考察分数排序，属于单独诊断。",""]
    save(out/"summary.json",result)
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf8")
    save(out/"verification.json",dict(cells=len(files),packet_hashes=files,plan_sha256=digest(out/"plan.json"),
         summary_sha256=digest(out/"summary.json"),report_sha256=digest(out/"REPORT.md"),
         tested=["frozen per-query winner/valid/accept equality", "fresh and replay same-batch semantic output equality",
                 "online rescore from emitted RF bands", "protected RF band equality", "strict cutoff and ties", "nonfinite RF fallback"]))


if __name__=="__main__":
    root = Path(__file__).resolve().parent/"results"
    report(root,json.loads((root/"plan.json").read_text(encoding="utf8")))
