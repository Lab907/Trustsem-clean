"""Paired counterfactual on the archived 512-real receiver. Only the physical echo lag varies."""
import csv
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from global_fixed_weights import search as exp
from compact_inputs.factory import load_compact
from projected_rf_diffusion import main_table as table

RX=exp.PLAN["test"][::2]
LAGS=(2,1,3,4)
OUT=HERE/"results"


class EchoDelay(TorchFunctionMode):
    """Override only the three explicit 2-sample propagation shifts during acquisition."""
    def __init__(self,lag):
        super().__init__()
        self.lag=lag
        self.calls=0

    def __torch_function__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func is torch.Tensor.roll:
            assert len(args)==2 and args[1]==2 and kwargs=={"dims":-1} and args[0].shape[-1]==256
            self.calls+=1
            return func(args[0],self.lag,**kwargs)
        return func(*args,**kwargs)


def acquire(link,lag,*args):
    mode=EchoDelay(lag)
    with mode:
        observation,_=exp.e.acquire(link,*args)
    assert mode.calls==3,mode.calls
    return observation


def digest(vals):
    return {k:v.detach().cpu().numpy() for k,v in vals.items()}


def pack(quality,scores,threshold):
    accepted=scores["valid"] & (scores["score"]>threshold)
    image=quality["mse"]<=exp.CUT
    hit=accepted[:160] & (scores["winner"][:160]==exp.LABELS)
    return dict(**quality,image=image,hit=hit,unknown=accepted[160:],joint=image&hit)


@torch.no_grad()
def measure():
    exp.e.seed(72)
    ref=exp.f.read(exp.ex.OUT/"original_cohort_table.json")
    assert ref["compact"]["joint"]==13940
    saved={(x["rx"],x["snr"],x["seed"]):x for x in ref["cells"]}
    nets={sd:load_compact(sd) for sd in exp.SEEDS}
    codec=nets[exp.SEEDS[0]].codec
    lp=exp.e.lpips_model()
    link=exp.f.common.get_link()
    assert tuple(link.estimator.delays)==tuple(range(-3,4))
    cuts=exp.f.read(table.OLD/"thresholds.json")
    plan=exp.PLAN
    prior=exp.ex.first.previous.prev.prior
    with patch.multiple(prior,OUT=table.OLD,RX=plan["test"]):
        pictures=prior.fresh_images()
    exp.ex.first.previous.base.d.last.prev.paired.extend_link(link,plan["hardware"],plan["tx"]+16*len(plan["test"]),plan["test"][-1]+1)
    begin=monotonic()
    for lag in LAGS:
        folder=OUT/f"lag_{lag}"
        folder.mkdir(parents=True,exist_ok=True)
        for rx in RX:
            i=plan["test"].index(rx)
            pics=pictures[37*i:37*(i+1)]
            ids=torch.arange(13,device=exp.e.DEV)+plan["tx"]+16*i
            query=pics[5:].repeat(13,1,1,1)
            zp=codec.encode(pics[:5].repeat(5,1,1,1))
            zq=codec.encode(query)
            for snr in plan["snrs"]:
                if all((folder/f"{rx}_{snr}_{sd}.npz").exists() for sd in nets):
                    continue
                nonce=6000000+rx*1000+2*snr
                sup=acquire(link,lag,zp,ids[:5].repeat_interleave(5),rx,snr,nonce)
                raw=link.estimator.raw
                obs=acquire(link,lag,zq,ids.repeat_interleave(32),rx,snr,nonce+1)
                direct=codec.decode(exp.e.inverse(obs.bands[:,0]))
                dq=digest(exp.e.quality(lp,direct[:160],query[:160]))
                for sd,net in nets.items():
                    bg=net.enrollment_background(sup,raw)
                    out=net.receive(obs,sup.bands,ids[:5].tolist(),snr,exp.seed_args(rx,snr,sd),bg)
                    fq=digest(exp.e.quality(lp,out["image"][:160],query[:160]))
                    sc=digest({k:out[key] for k,key in (("winner","winner_index"),("score","score"),("valid","valid"))})
                    fs=pack(fq,sc,out["threshold"])
                    anchors=net.rf(sup.bands[:,1]).reshape(5,5,-1)
                    ds=pack(dq,digest(exp.f.common.scores(net.rf,obs.bands,anchors)),cuts[f"{sd}/{snr}/direct"])
                    name=f"{rx}_{snr}_{sd}.npz"
                    if lag==2:
                        r=saved[rx,snr,sd]
                        for key,label in (("joint","joint"),("image","images"),("hit","hit"),("unknown","unknown")):
                            assert int(fs[key].sum())==r[label],(name,key,int(fs[key].sum()),r[label])
                        with np.load(table.OLD/"fresh/test"/name) as old:
                            archived=pack({"mse":old["direct__mse"]},{k:old["direct__"+k] for k in ("valid","score","winner")},cuts[f"{sd}/{snr}/direct"])
                            for key in ("joint","image","hit","unknown"):
                                np.testing.assert_array_equal(ds[key],archived[key])
                    dest=folder/name
                    tmp=dest.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp,**{prefix+"_"+k:v for prefix,group in (("direct",ds),("full",fs)) for k,v in group.items()})
                    tmp.replace(dest)
            print("delay",lag,"RX",rx,round(monotonic()-begin,1),flush=True)


def report():
    lines=["# 副径延迟对冻结接收机的影响","",
           "采用此前讨论的 512 维常规三层、语义带 1/2/4 和 RF 带 1/2/7 的定稿权重。该版本原 16 台机基准为 13,940/15,360。从原队列按编号隔一台取一台，使用 RX5200、5202、5204、5206、5208、5210、5212、5214。每个延迟下有 7,680 条合法、12,288 条未知评估记录。两个种子共享 3,840 个合法接收事件。","",
           "固定注册和查询图、设备、信道路数、复增益、噪声抽样、5/15/25 dB 设定、模型和各路径的历史门槛。按原仿真器对各段信号实际功率缩放噪声。对注册包、查询包的两段前导及载荷同步更改循环延迟。七抽头估计器始终采用 −3 至 +3 的位置。每个 2 点延迟单元的完整系统计数均与原归档对齐，直接路径也逐包对齐。","",
           "| 延迟（采样点） | 接收路径 | PSNR（dB） | 图像达标 | TAR | 未知误收率 | 同包联合通过 | 相对本路径延迟 2 点 |","|---:|---|---:|---:|---:|---:|---:|---:|"]
    summary={}
    details=[]
    for lag in sorted(LAGS):
        summary[lag]={}
        for path,title in (("direct","直接接收"),("full","完整方法")):
            cells=[]
            for rx in RX:
                for snr in exp.PLAN["snrs"]:
                    for sd in exp.SEEDS:
                        name=f"{rx}_{snr}_{sd}.npz"
                        with np.load(OUT/f"lag_{lag}"/name) as f,np.load(OUT/"lag_2"/name) as b:
                            d={k:f[path+"_"+k] for k in ("psnr","joint","image","hit","unknown")}
                            base=b[path+"_joint"]
                            assert np.isfinite(d["psnr"]).all()
                            change=int(d["joint"].sum())-int(base.sum())
                            rf_only=int((d["hit"] & b[path+"_image"]).sum())-int(base.sum())
                            cells.append(dict(rx=rx,snr=snr,seed=sd,lag=lag,path=path,psnr=float(d["psnr"].mean(dtype=float)),joint=int(d["joint"].sum()),images=int(d["image"].sum()),hit=int(d["hit"].sum()),unknown=int(d["unknown"].sum()),delta=change,
                                              rf_first=rf_only,image_second=change-rf_only,
                                              added=int((d["joint"] & ~base).sum()),lost=int((base & ~d["joint"]).sum())))
            details.extend(cells)
            r={k:sum(row[k] for row in cells) for k in ("joint","images","hit","unknown","delta","added","lost","rf_first","image_second")}
            r["psnr"]=float(np.mean([row["psnr"] for row in cells]))
            r["tar"]=100*r["hit"]/(len(cells)*160)
            r["far"]=100*r["unknown"]/(len(cells)*256)
            r["delta_by_snr"]={str(s):sum(c["delta"] for c in cells if c["snr"]==s) for s in exp.PLAN["snrs"]}
            summary[lag][path]=r
            lines.append(f"| {lag} | {title} | {r['psnr']:.4f} | {r['images']:,} | {r['tar']:.3f}% | {r['far']:.3f}% | {r['joint']:,} | {r['delta']:+d} |")
    lines+=["","| 延迟（采样点） | 完整方法相对 2 点的 5 dB 联合通过差 | 15 dB | 25 dB | 新增通过 | 丢失通过 |","|---:|---:|---:|---:|---:|---:|"]
    for lag,r in summary.items():
        v=r["full"]
        a,b,c=v["delta_by_snr"].values()
        lines.append(f"| {lag} | {a:+d} | {b:+d} | {c:+d} | {v['added']} | {v['lost']} |")
    lines+=["", "### 完整方法的逐包归因", "",
            "以 2 点为参照，先固定每个包在 2 点时的图像达标结果，仅替换 RF 正确放行标志。随后再替换图像达标标志。两步变化相加得到最终联合通过差。", "",
            "| 延迟（点） | 仅换 RF 判决 | 再换图像结果 | 合计 |","|---:|---:|---:|---:|"]
    for lag,data in summary.items():
        v=data["full"]
        assert v["rf_first"]+v["image_second"]==v["delta"]==v["added"]-v["lost"]
        lines.append(f"| {lag} | {v['rf_first']:+d} | {v['image_second']:+d} | {v['delta']:+d} |")
    exp.save(OUT/"summary.json",summary)
    with (OUT/"per_condition.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=details[0])
        w.writeheader()
        w.writerows(details)
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print({lag:r["full"]["joint"] for lag,r in summary.items()},flush=True)


if __name__=="__main__":
    measure()
    report()
