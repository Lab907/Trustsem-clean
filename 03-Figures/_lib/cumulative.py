from matplotlib import pyplot as plt
from _lib.render import pct
from common import config as c


def chain_page(rows):
    assert tuple(r["stage"] for r in rows) == c.CHAIN_STAGES
    names = [("＋" if i else "") + c.CHAIN_LABELS[r["stage"]] for i, r in enumerate(rows)]
    names[-2] = names[-2].replace("与受约束", "与\n受约束")
    fig = plt.figure(figsize=(595.28/72, 841.89/72), facecolor="white")
    ink, accent, soft = "#153746", "#006C65", "#42616B"
    fig.text(.065,.943,"TrustSem   /   实验方案",color=accent,weight="bold",fontsize=10)
    fig.text(.065,.896,"8 dB 下各接收模块的累计贡献",color=ink,fontsize=21,weight="bold")
    fig.text(.065,.85,"表 3　同一批合法包上的图像、RF 与联合通过",fontsize=13,weight="bold",color=ink)
    fig.text(.065,.804,"首批 8 dB 仿真（种子 412188），每行 2,560 个合法包，图像质量线为 PSNR ≥ 18 dB。\n各行在同一批 4,096 个未知测试包上分别定门槛，均误收 56 包。各结构训练 3,500 步。",color=soft,fontsize=9.8,linespacing=1.55)
    ax=fig.add_axes([.065,.39,.87,.375])
    ax.axis("off")
    cells=[]
    for label,r in zip(names,rows):
        counts=[f'{int(r[key]):,}\n({pct(r[key],r["legal"])})' for key in ("image","rf","joint")]
        changes=[r["gained"] or "—",r["lost"] or "—",("0" if int(r["delta_joint"]) == 0 else f'{int(r["delta_joint"]):+d}') if r["delta_joint"] != "" else "—"]
        cells.append([label,*counts,*changes])
    table=ax.table(cellText=cells,colLabels=["累计启用的模块","图像 P(A)","RF P(B)","同包联合 J","新增","丢失","净增"],
                   colWidths=[.284,.151,.145,.154,.088,.088,.09],cellLoc="center",bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("#C4D3D5"); cell.set_linewidth(.5)
        cell.set_facecolor("#D5E9E5" if i==0 else "#E6F2EE" if i==5 else "#F1F3F5" if i in (2,4,6) else "white")
        cell.set_text_props(color=accent if i in (0,5) else ink,weight="bold" if i in (0,5) else "normal")
    fig.text(.065,.352,"新增、丢失按相邻两行逐包计数。净增＝新增−丢失，单位为包。",color=soft,fontsize=9.5)
    fig.text(.065,.298,"共享骨干与 RF 组合的逐包结果",fontsize=13,color=ink,weight="bold")
    notes=[
        ("共享骨干","加入共享骨干后多 1 个图像达标包，该包未获 RF 正确放行。原有联合通过包全部保留，\n因此本步新增、丢失与净增均为 0。"),
        ("RF 组合","固定 RF 投影与受约束 RF 扩散同时开启，新增 92 包、丢失 67 包，联合净增 25 包。\n分任务双输出头再净增 3 包。添加顺序按本批结果选择。"),
        ("权重口径","五步累计后，联合通过由 2,199 增至 2,237 包（85.90% → 87.38%），净增 38 包。\n正文主实验使用论文定稿权重，8 dB 联合通过为 2,256 包。")]
    for y,(title,body) in zip([.245,.167,.089],notes):
        fig.text(.065,y,title,color=accent,fontsize=10,weight="bold")
        fig.text(.20,y,body,color=ink,fontsize=9,linespacing=1.55)
    return fig
