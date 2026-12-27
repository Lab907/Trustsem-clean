"""Draw only from the supplied table or figure CSV."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors
from matplotlib.patches import Rectangle
import numpy as np
from common import config as c
from _lib.style import setup, convergence, rates


def pct(a, b):
    if not int(b):
        return "未定义"
    return f'{(Decimal(int(a))*100/int(b)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP):.2f}%'


def counted(a, b):
    return f"{int(a):,}/{int(b):,} ({pct(a,b)})"


def heat(rows):
    budgets = sorted({int(r["budget_unknown"]) for r in rows})
    ps = sorted({int(r["psnr_db"]) for r in rows})
    vals = {(int(r["budget_unknown"]), int(r["psnr_db"])): r for r in rows}
    z = np.array([[float(vals[b, p]["joint_pct"]) for p in ps] for b in budgets])
    fig, ax = plt.subplots(figsize=(8.2, 6.3), layout="constrained")
    color = colors.LinearSegmentedColormap.from_list("joint", ["#F0F7F4", "#7FB9A9", "#006357"])
    im = ax.imshow(z, aspect="auto", origin="lower", cmap=color, vmin=45, vmax=100)
    ax.set(
        xticks=range(len(ps)),
        xticklabels=ps,
        yticks=range(len(budgets)),
        yticklabels=[f'{float(vals[b,ps[0]]["budget_pct"]):.2f}% ({b})' for b in budgets],
        xlabel="图像 PSNR 门槛（dB）",
        ylabel="未知误收预算（% 和包数）",
        title="8 dB 下的同包联合通过率",
    )
    for i, b in enumerate(budgets):
        for j, p in enumerate(ps):
            ax.text(
                j,
                i,
                f'{z[i,j]:.2f}%\n{int(vals[b,p]["joint"]):,}',
                ha="center",
                va="center",
                fontsize=9,
                color="white" if z[i, j] >= 79 else "#183747",
            )
    ax.add_patch(
        Rectangle(
            (ps.index(c.SIM_PSNR) - 0.48, budgets.index(c.BUDGET) - 0.48),
            0.96,
            0.96,
            fill=False,
            edgecolor="#D67C22",
            linewidth=2.4,
        )
    )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).set_label("联合通过率（%）")
    return fig


def table_content(stem, rows):
    if stem.startswith(("tableS2", "tableS3")):
        title = (
            "附表 S2　同包联合与两项条件通过率"
            if stem.startswith("tableS2")
            else "附表 S3　图像与 RF 两分支单项通过率"
        )
        cols = ["SNR (dB)", *c.MODELS]
        return title, cols, [[r["snr_db"], *[r[m] for m in c.MODELS]] for r in rows]
    if stem.startswith("table1"):
        return "实验配置", ["参数", "设置"], [[r["parameter"], r["value"]] for r in rows]

    def hit(r, k):
        return f'{int(r[k]):,} ({pct(r[k],r["legal"])})'

    if stem.startswith(("table2a", "table2b")):
        return (
            f'测试数据种子 {rows[0]["seed"]}',
            ["dB", "方法", "PSNR", "SSIM", "LPIPS", "图像", "RF", "联合"],
            [
                [
                    r["snr_db"],
                    r["method"],
                    f'{float(r["psnr"]):.4f}',
                    f'{float(r["ssim"]):.5f}',
                    f'{float(r["lpips"]):.6f}',
                    *[hit(r, k) for k in ("image", "rf", "joint")],
                ]
                for r in rows
            ],
        )
    if stem.startswith("table2c"):
        cells = {
            (
                int(r["snr_db"]),
                r["method"],
            ): f'{float(r["delta_pp"]):+.2f} [{float(r["lo95_pp"]):+.2f}, {float(r["hi95_pp"]):+.2f}]'
            for r in rows
        }
        return (
            "换种子后的联合通过率差与配对 95% 区间（百分点）",
            ["dB", *c.MODELS],
            [[s, *[cells[s, m] for m in c.MODELS]] for s in sorted({key[0] for key in cells})],
        )
    if stem.startswith("table4"):
        return (
            "8 dB 单包交付与推理开销",
            ["去噪器结构", "参数量", "图像", "RF", "联合", "毫秒/包"],
            [
                [
                    ("共享骨干，双输出头" if r["arm"] == "shared" else "独立骨干，各一输出头"),
                    f'{int(r["parameters"]):,}',
                    *[hit(r, k) for k in ("image", "rf", "joint")],
                    f'{float(r["median_ms"]):.2f}',
                ]
                for r in rows
            ],
        )
    if stem.startswith("table6"):
        return (
            "8 dB 子带单槽替换",
            ["分支", "有序组合", "Δ图像", "ΔRF", "联合", "Δ联合", "新增", "丢失"],
            [
                [
                    dict(center="定稿", semantic="语义", rf="RF")[r["branch"]],
                    r["bands"],
                    *[
                        r[k]
                        for k in (
                            "delta_image",
                            "delta_rf",
                            "joint",
                            "delta_joint",
                            "gained",
                            "lost",
                        )
                    ],
                ]
                for r in rows
            ],
        )
    if stem.startswith("table5"):
        return (
            "Wi-Fi 实采图像质量与条件通过率",
            ["方法", "PSNR", "SSIM", "LPIPS", "P(A|B)", "P(B|A)", "联合 J"],
            [
                [
                    r["method"],
                    f'{float(r["psnr"]):.4f}',
                    f'{float(r["ssim"]):.5f}',
                    f'{float(r["lpips"]):.6f}',
                    *[counted(r["joint"], r[k]) for k in ("rf", "image", "legal")],
                ]
                for r in rows
            ],
        )
    return (
        "Wi-Fi 实采单项与联合通过率",
        ["方法", "图像 P(A)", "RF P(B)", "联合 J"],
        [
            [r["method"], *[counted(r[k], r["legal"]) for k in ("image", "rf", "joint")]]
            for r in rows
        ],
    )


def paper_table(stem, rows):
    title, cols, values = table_content(stem, rows)
    supplement = stem.startswith(("tableS2", "tableS3"))
    width = 10.6 if supplement else max(7, len(cols) * 1.55)
    height = (1.46 if supplement else 1.05) + 0.32 * (1 + len(values))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.035, top=0.96)
    ax.text(
        0, 1, title, transform=ax.transAxes, va="top", fontsize=13, weight="bold", color="#183747"
    )
    heading_space = 0.46
    if supplement:
        metrics = (
            "J  /  P(A|B)  /  P(B|A)"
            if stem.startswith("tableS2")
            else "P(A)  /  P(B)"
        )
        ax.text(
            0, 1 - 0.32 / height,
            f"每格依次为 {metrics}（%）。A 为图像达标，B 为 RF 身份判对且放行。",
            transform=ax.transAxes, va="top", fontsize=9.5, color="#425B64",
        )
        heading_space = 0.77
    tbl = ax.table(
        cellText=values,
        colLabels=cols,
        cellLoc="center",
        bbox=(0, 0, 1, 1 - heading_space / height),
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width(list(range(len(cols))))
    for (i, j), cell in tbl.get_celld().items():
        cell.set_linewidth(0.35)
        cell.set_edgecolor("#CBD9DC")
        cell.set_facecolor("#DCEDE8" if i == 0 else "#F3F7F7" if i % 2 == 0 else "white")
        if i == 0:
            cell.set_text_props(weight="bold", color="#006357")
        elif supplement and int(values[i - 1][0]) == c.REFERENCE_DB:
            cell.set_facecolor("#E3F2ED")
            cell.set_text_props(weight="bold", color="#00594F")
    return fig


def draw(stem, directory=None):
    directory = Path(directory or c.OUT)
    with (directory / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    setup()
    if stem.startswith("fig1"):
        fig = convergence(rows)
    elif stem.startswith("fig2"):
        fig = rates(rows, ["joint", "image_given_rf", "rf_given_image"])
    elif stem.startswith("fig3"):
        fig = rates(rows, ["image"])
    elif stem.startswith("fig4"):
        fig = rates(rows, ["rf"])
    elif stem.startswith("fig5"):
        fig = heat(rows)
    elif stem.startswith("table3b"):
        from _lib.design import design_page
        fig = design_page(rows)
    elif stem.startswith("table3-module"):
        from _lib.cumulative import chain_page
        fig = chain_page(rows)
    else:
        fig = paper_table(stem, rows)
    for fmt in ("eps", "pdf", "png"):
        fig.savefig(directory / (stem + "." + fmt), dpi=180, facecolor="white")
    plt.close(fig)
