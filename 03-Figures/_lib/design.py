"""Paper supplement for the three matched design comparisons."""
from matplotlib import pyplot as plt


def design_page(rows):
    fig = plt.figure(figsize=(595.28/72, 841.89/72), facecolor="white")
    ink, teal, muted = "#183747", "#007469", "#486270"
    names = ["共享骨干、双头（参照）", "独立骨干、各一头", "共享骨干、共用头权重", "两支均固定前三带"]
    fig.text(.077, .945, "TrustSem     /     仿真消融", fontsize=10, color=teal, weight="bold")
    fig.text(.077, .898, "骨干共享、输出头与小波选带", fontsize=22, color=ink, weight="bold")
    fig.text(.077, .859, "表 3b　8 dB 相同训练预算下的单因素对照", fontsize=13, color=ink, weight="bold")
    fig.text(.077, .818, "16 台接收机，每行评估相同的 2,560 个合法包。图像达标线为 18 dB。\n每行在测试 ROC 上对齐到 56 / 4,096 个未知误收；每个任务修正 96 个复系数。",
             fontsize=9.7, color=muted, linespacing=1.55)
    ax = fig.add_axes([.077, .626, .846, .151])
    ax.axis("off")
    headers = ["结构或选带", "参数量", "图像达标", "RF 正确放行", "同包联合"]
    body = []
    for name, row in zip(names, rows):
        counts = [f'{int(row[k]):,}\n{100*int(row[k])/int(row["legal"]):.2f}%' for k in ("image","rf","joint")]
        body.append([name, f'{int(row["parameters"]):,}', *counts])
    table = ax.table(cellText=body, colLabels=headers, cellLoc="center",
                     colWidths=[.30,.13,.18,.20,.19], bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (i,j),cell in table.get_celld().items():
        cell.set_linewidth(.45)
        cell.set_edgecolor("#CBD9DC")
        cell.set_facecolor("#DCEDE8" if i==0 else "#F0F6F4" if i==1 else "white")
        cell.set_text_props(color=teal if i==0 else ink, weight="bold" if i<=1 else "normal")
    fig.text(.077,.573,"参照方案相对各对照的联合通过率差",fontsize=13,color=ink,weight="bold")
    fig.text(.077,.543,"点为同批实测差，横线为按接收机配对重抽样 20,000 次的 95% 区间。",fontsize=9.5,color=muted)
    plot = fig.add_axes([.29,.377,.43,.126])
    plot.axvline(0, color="#96ABB0", linewidth=1)
    points = []
    for i,row in enumerate(rows[1:]):
        pos=2-i
        d=100*int(row["reference_delta"])/int(row["legal"])
        lo,hi=(float(row[k]) for k in ("lo95_pp","hi95_pp"))
        points += [lo,hi]
        plot.plot([lo,hi],[pos,pos],color=teal,lw=2.2)
        plot.scatter([d],[pos],s=33,color=teal,zorder=3)
        plot.text(1.03,pos,f"{d:+.2f}  [{lo:+.2f}, {hi:+.2f}]",transform=plot.get_yaxis_transform(),
                  fontsize=8.8,va="center",color=ink,clip_on=False)
    lower,upper=min(points+[0.]),max(points+[0.])
    pad=max(.15,(upper-lower)*.1)
    plot.set(xlim=(lower-pad,upper+pad),ylim=(-.5,2.5),yticks=[2,1,0],
             yticklabels=["与独立骨干比", "与共用头权重比", "与固定前三带比"],xlabel="参照减对照（百分点）")
    plot.tick_params(axis="both", labelsize=8.5)
    plot.tick_params(axis="y", length=0,pad=8)
    plot.spines["left"].set_visible(False)
    deltas = [int(r["reference_delta"]) for r in rows[1:]]
    fig.text(.077,.32,"联合通过包数差（参照减对照）　骨干 {:+d} 包　／　输出头 {:+d} 包　／　选带 {:+d} 包".format(*deltas),
             fontsize=9.4,color=teal,weight="bold")
    fig.text(.077,.279,"各行改变了什么",fontsize=13,color=ink,weight="bold")
    notes=[
        ("骨干","独立骨干仍可读取两支状态，各有一个任务输出头。"),
        ("输出头","共用头让两支读取同一组 6 通道输出权重；双头允许两组权重独立学习。"),
        ("选带","参照的语义带为 0、7、2，RF 带为 4、0、6。固定前三带组从训练到测试\n均使用 0、1、2，保留相同的小波分解、候选数与 GDP 校正。")]
    for y,(label,txt) in zip([.24,.20,.16],notes):
        fig.text(.077,y,label,fontsize=10,color=teal,weight="bold")
        fig.text(.176,y,txt,fontsize=9.3,color=ink,va="baseline",linespacing=1.55)
    fig.text(.077,.073,"结构对照共用表 4 的 3,500 步训练预算与单个训练种子。原表 3 的定稿权重另计。\n选带曾使用本批接收机；区间反映接收机间差异，未计入重新训练或重新选带的波动。",
             fontsize=8.5,color=muted,linespacing=1.5)
    return fig
