"""Re-run the simultaneous RF projection/diffusion arm of the original four-method table."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from receiver import ROOT, f, study
from projected_rf_diffusion import CalibratedProjectedReceiver, evaluate as first
from projected_rf_diffusion.results_report import digest, save

OUT = first.OUT/"main_table"
BASE = ROOT/"plain_system_controls/results"
OLD = ROOT/"rf_projection_seven/results"
GDP = first.OUT/"semantic_gdp_pair"
NAMES = dict(direct="直接接收",plain_mean="确定性条件均值",plain_gaussian="可学习条件高斯",
             full="固定 RF 前导投影＋受认证分数约束的 RF 扩散＋语义扩散＋每候选 16 次 GDP 校正")
QUALITY = ("psnr","ssim","lpips")


def row(mse, quality, scores, threshold, image_cut):
    accepted = scores["valid"] & (scores["score"]>threshold)
    correct = accepted[:160] & (scores["winner"][:160]==np.arange(5).repeat(32))
    images = mse<=image_cut
    assert images.shape==(160,) and accepted.shape==(416,)
    joint = correct & images
    result = {key:float(quality[key].mean(dtype=np.float64)) for key in QUALITY}
    result.update(images=int(images.sum()),hit=int(correct.sum()),unknown=int(accepted[160:].sum()),joint=int(joint.sum()))
    return result,joint


@torch.no_grad()
def evaluate():
    plan = f.read(BASE/"plan.json")
    prior = f.read(BASE/"summary.json")
    original_hashes = f.read(OLD/"summary.json")["fresh"]["sources"]
    gdp_hashes = f.read(GDP/"verification.json")["packet_file_sha256"]
    old_cuts,plain_cuts = f.read(OLD/"thresholds.json"),f.read(BASE/"thresholds.json")
    for path,h in plan["hashes"].items():
        assert digest(Path(path))==h
    check = f.read(GDP/"plan.json")
    assert (plan["test"],plan["seeds"],plan["snrs"],plan["quality_mse"])==(
        check["receivers"]["replay"],check["seeds"],check["snrs"],check["quality_mse"])
    with patch.multiple(first.previous.prev.prior,OUT=OLD,RX=plan["test"]):
        pictures = first.previous.prev.prior.fresh_images()
    e = study.e
    e.seed(72)
    nets = {sd:CalibratedProjectedReceiver(sd) for sd in plan["seeds"]}
    lp = e.lpips_model()
    codec = next(iter(nets.values())).codec
    link = f.common.get_link()
    first.previous.base.d.last.prev.paired.extend_link(link,plan["hardware"],plan["tx"]+16*len(plan["test"]),plan["test"][-1]+1)
    cells = []
    for i,rx in enumerate(plan["test"]):
        ids = torch.arange(13,device=e.DEV)+plan["tx"]+16*i
        pics = pictures[37*i:37*i+37]
        queries = pics[5:].repeat(13,1,1,1)
        for snr in plan["snrs"]:
            nonce = 6000000+rx*1000+snr*2
            support,_ = e.acquire(link,codec.encode(pics[:5].repeat(5,1,1,1)),ids[:5].repeat_interleave(5),rx,snr,nonce)
            raw = link.estimator.raw
            obs,truth = e.acquire(link,codec.encode(queries),ids.repeat_interleave(32),rx,snr,nonce+1)
            for sd,net in nets.items():
                assert net.candidates==2 and net.corrections==16
                name = f"{rx}_{snr}_{sd}.npz"
                src,ctrl,ref = OLD/"fresh/test"/name,BASE/"test"/name,GDP/"replay"/name
                assert digest(src)==original_hashes[str(src)] and digest(ctrl)==prior["source_hashes"][name]
                assert digest(ref)==gdp_hashes["replay/"+name]
                res = net.receive(obs,support.bands,ids[:5].tolist(),snr,sd*10000+rx*100+snr,
                                  net.enrollment_background(support,raw),diagnostics=True)
                metrics = {k:v.cpu().numpy() for k,v in e.quality(lp,res["image"][:160],queries[:160]).items()}
                new_scores = {k:res[key].cpu().numpy() for k,key in (("score","score"),("winner","winner_index"),("valid","valid"))}
                arms,flags = {},{}
                with np.load(src) as original,np.load(ctrl) as control,np.load(ref) as archived:
                    for k,v in new_scores.items():
                        np.testing.assert_array_equal(v,original["fixed__"+k])
                        np.testing.assert_array_equal(v,archived[k])
                    for k,v in metrics.items():
                        np.testing.assert_array_equal(v,archived["g16_"+k])
                    cut = plan["quality_mse"]
                    np.testing.assert_array_equal(metrics["mse"]<=cut,original["diffusion_frozen__mse"]<=cut)
                    assert res["threshold"]==old_cuts[f"{sd}/{snr}/fixed"]
                    arms["full"],flags["full"]=row(metrics["mse"],metrics,new_scores,res["threshold"],cut)
                    for method,prefix,pack,cuts in (("direct","direct",original,old_cuts),
                                                    ("plain_mean","mean",control,plain_cuts),
                                                    ("plain_gaussian","gaussian",control,plain_cuts)):
                        quality = {k:pack[prefix+"__"+k] for k in QUALITY}
                        scores = {k:pack["direct__"+k] for k in new_scores}
                        arms[method],flags[method]=row(pack[prefix+"__mse"],quality,scores,cuts[f"{sd}/{snr}/direct"],cut)
                pairs = {k:[int((flags["full"]&~m).sum()),int((m&~flags["full"]).sum())] for k,m in flags.items() if k!="full"}
                changed = (res["rf_bands"]!=res["projected_rf"]).flatten(1).any(1)
                targets=f.BANDS.pick[1]
                errors = {k:float((res[k][:160,targets]-truth[:160,1,targets]).double().square().mean())
                          for k in ("rf_bands","projected_rf")}
                cells.append(dict(rx=rx,snr=snr,seed=sd,arms=arms,pairs=pairs,rf_errors=errors,changed=int(changed.sum())))
        print("Paired main table",rx,flush=True)
    return cells,prior


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cells,prior = evaluate()
    assert len(cells)==96
    rows,pairs = {},{}
    lines = ["# 原 16 台接收机的完整系统主表","",
        "RX5200–5215，5、15、25 dB，训练种子 1701 和 2879。两个种子共享接收事件，共 15,360 条合法和 24,576 条未知评估记录。图像达标线为 18.338 dB。","",
        "三组基础方法沿用原表逐包输出。完整方法重新运行双分支接收机，先做固定 RF 前导投影，再运行带认证分数约束的 RF 扩散。语义分支每包生成两个候选，各做 16 次 GDP 末端校正。各方法沿用原历史标定门槛。","",
        "|方法|PSNR ↑（dB）|SSIM ↑|LPIPS ↓|图像达标数 ↑|RF 合法通过率 TAR ↑|未知误收率 ↓|同包联合通过 ↑|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,label in NAMES.items():
        arm = [c["arms"][k] for c in cells]
        r = {m:float(np.mean([v[m] for v in arm])) for m in QUALITY}
        r.update({m:sum(v[m] for v in arm) for m in ("images","hit","unknown","joint")})
        r.update(tar=100*r["hit"]/15360,far=100*r["unknown"]/24576,joint_pct=100*r["joint"]/15360)
        rows[k] = r
        if k!="full":
            for field,v in r.items():
                np.testing.assert_allclose(v,prior["overall"][k][field],rtol=1e-12,atol=1e-12)
            a,b=np.sum([c["pairs"][k] for c in cells],axis=0).tolist()
            pairs[k] = dict(gained=a,lost=b,net=a-b)
        lines.append(f'|{label}|{r["psnr"]:.4f}|{r["ssim"]:.5f}|{r["lpips"]:.5f}|{r["images"]:,}|{r["tar"]:.3f}%|{r["far"]:.3f}%|{r["joint"]:,}（{r["joint_pct"]:.3f}%）|')
    errors = {k:float(np.mean([c["rf_errors"][k] for c in cells])) for k in ("rf_bands","projected_rf")}
    changed = sum(c["changed"] for c in cells)
    d = pairs["direct"]
    lines+=["",f'与直接接收逐包相比，新增 {d["gained"]} 条、丢失 {d["lost"]} 条，净增 {d["net"]} 条联合通过。相对原表完整方法，联合通过标志、图像达标标志、RF 分数和身份逐包一致。两版图像质量指标在表中显示精度一致。',"",
            f'RF 扩散实际改变 {changed:,}/39,936 条记录的 RF 系数。合法查询三个目标带相对仿真发射机参考的平均均方误差由 {errors["projected_rf"]:.8f} 降至 {errors["rf_bands"]:.8f}。认证分数约束使这项 RF 恢复变化保留原投影的认证结果。',""]
    save(OUT/"summary.json",dict(methods=rows,paired=pairs,rf_legal_mse=errors,rf_changed=changed,cells=cells))
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()
