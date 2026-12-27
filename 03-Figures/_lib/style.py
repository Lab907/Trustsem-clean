from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np

from common.config import MODELS as METHODS

COLORS = ("#286BB2", "#8653A1", "#B96A15", "#00766D")
MARKS = ("s", "^", "D", "o")
LINES = ("--", "-.", ":", "-")
TITLES = {
    "joint": "同包联合通过率",
    "image_given_rf": "RF 正确放行后的图像达标率",
    "rf_given_image": "图像达标后的 RF 正确放行率",
    "image": "单项图像达标率",
    "rf": "单项 RF 合法正确放行率",
}
LABELS = {
    "joint": "P(A ∩ B)",
    "image_given_rf": "P(A|B)",
    "rf_given_image": "P(B|A)",
    "image": "P(A)",
    "rf": "P(B)",
}


def setup():
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            break
    else:
        raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC to render Chinese labels.")
    plt.rcParams.update(
        {
            "font.family": name,
            "font.size": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#BCCACC",
            "xtick.color": "#425B64",
            "ytick.color": "#425B64",
            "text.color": "#183747",
        }
    )


def rate_axis(ax, snrs, key):
    ax.set_axisbelow(True)
    ax.axvspan(7.1, 8.9, color="#E7F3EF", linewidth=0, zorder=0)
    ax.grid(axis="y", color="#DDE6E8", linewidth=0.7)
    ax.set(
        xticks=snrs,
        xlim=(-1.15, 25.15),
        yticks=[0, 25, 50, 75, 100],
        ylim=(0, 104),
        ylabel="通过率（%）",
        xlabel="信噪比 SNR（dB）",
    )
    ax.set_title(f"{TITLES[key]}   {LABELS[key]}", loc="left", weight="bold", pad=8)


def rates(rows, keys):
    fig, axes = plt.subplots(
        len(keys), 1, figsize=(9.8, 3.75 * len(keys)), squeeze=False, constrained_layout=True
    )
    snrs = sorted({int(i["snr_db"]) for i in rows})
    for ax, key in zip(axes[:, 0], keys):
        rate_axis(ax, snrs, key)
        for j, method in enumerate(METHODS):
            values = {int(r["snr_db"]): r[key + "_pct"] for r in rows if r["method"] == method}
            y = np.array([float(values[s]) if values[s] else np.nan for s in snrs])
            ax.plot(
                snrs,
                y,
                label=method,
                color=COLORS[j],
                marker=MARKS[j],
                linestyle=LINES[j],
                markersize=4,
                linewidth=1.8,
            )
        handles, labels = ax.get_legend_handles_labels()
        if any(not r[key + "_pct"] for r in rows):
            from matplotlib.lines import Line2D

            handles.append(Line2D([], [], color="#425B64", marker="x", linestyle="none"))
            labels.append("条件分母为零")
        ax.legend(
            handles,
            labels,
            ncol=5,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0, 1.26),
            fontsize=9,
        )
    return fig


def convergence(rows):
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    x = [int(r["step"]) for r in rows]
    y = [float(r["total_loss"]) for r in rows]
    ax.plot(x, y, color=COLORS[-1], lw=2, label="TrustSem")
    ax.scatter(x[-1], y[-1], color=COLORS[-1], s=32)
    for index, offset in [(0, (10, 0)), (-1, (-30, 10))]:
        ax.annotate(
            f"{y[index]:.4f}",
            (x[index], y[index]),
            xytext=offset,
            textcoords="offset points",
            color=COLORS[-1],
            fontsize=9,
        )
    ax.set(xlabel="联合训练更新步数", ylabel="验证总损失", xlim=(-40, 3900), ylim=(0, 1.10))
    ax.set_xticks([0, 1000, 2000, 3000, 3800])
    ax.grid(axis="y", color="#DDE6E8")
    ax.legend(frameon=False)
    return fig
