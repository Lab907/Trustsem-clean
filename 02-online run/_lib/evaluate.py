"""Compute paper metrics from individual frozen observations and measured timings."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
from common import config as c


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def threshold(scores, budget):
    values = np.sort(scores)[::-1]
    cutoff = float(values[budget])
    if (values > cutoff).sum() != budget:
        raise ValueError("Tied scores prevent the requested operating point.")
    return cutoff


def flags(a, budget=c.BUDGET):
    legal = a["image_ok"] >= 0
    cutoff = threshold(a["score"][~legal & a["valid"]], budget)
    image = a["image_ok"] == 1
    rf = legal & a["valid"] & (a["score"] > cutoff) & (a["tx"] == a["winner"])
    assert (legal.sum(), (~legal).sum()) == (c.LEGAL, c.UNKNOWN)
    return image, rf, image & rf, cutoff


def metrics(a):
    image, rf, joint, cutoff = flags(a)
    values = dict(legal=c.LEGAL, image=int(image.sum()), rf=int(rf.sum()), joint=int(joint.sum()))
    return values, joint, cutoff


def simulation(stem, inputs):
    rows = []
    for snr in c.SNR:
        with np.load(inputs / "simulation" / f"packets_snr{snr}.npz") as bank:
            for method in c.MODELS:
                counts, _, _ = metrics(bank[method])
                a, b, j = (counts[x] for x in ("image", "rf", "joint"))
                row = dict(snr_db=snr, method=method, **counts)
                if stem.startswith("fig2"):
                    row.update(
                        joint_pct=100 * j / c.LEGAL,
                        image_given_rf_pct=100 * j / b if b else "",
                        rf_given_image_pct=100 * j / a if a else "",
                    )
                elif stem.startswith("fig3"):
                    row["image_pct"] = 100 * a / c.LEGAL
                else:
                    row["rf_pct"] = 100 * b / c.LEGAL
                rows.append(row)
    return rows


def simulation_supplement(stem, inputs):
    """Tabulate the simulation curve counts by SNR, in percent to two decimals."""
    if stem.startswith("tableS2"):
        ratios = (("joint", "legal"), ("joint", "rf"), ("joint", "image"))
    else:
        ratios = (("image", "legal"), ("rf", "legal"))
    by_snr = {}
    for record in simulation("fig2", inputs):
        snr = record["snr_db"]
        row = by_snr.setdefault(snr, {"snr_db": snr})
        values = []
        for numerator, denominator in ratios:
            if record[denominator]:
                percent = Decimal(record[numerator]) * 100 / record[denominator]
                values.append(str(percent.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)))
            else:
                values.append("未定义")
        row[record["method"]] = " / ".join(values)
    return list(by_snr.values())


def heatmap(inputs):
    rows = []
    with np.load(inputs / "simulation" / f"packets_snr{c.REFERENCE_DB}.npz") as z:
        a, mse = z[c.MODELS[-1]], z["trust_mse"]
        for budget in c.RISK_GRID:
            _, rf, _, cut = flags(a, budget)
            for quality in c.QUALITY_GRID:
                j = int((rf & (mse <= 10 ** (-quality / 10))).sum())
                rows.append(
                    dict(
                        budget_unknown=budget,
                        budget_pct=100 * budget / c.UNKNOWN,
                        psnr_db=quality,
                        threshold=cut,
                        joint=j,
                        joint_pct=100 * j / c.LEGAL,
                    )
                )
    return rows


def seed_test(stem, inputs):
    rows = []
    draws = np.random.default_rng(c.BOOTSTRAP_SEED).integers(
        0, len(c.RECEIVERS), (c.BOOTSTRAP_DRAWS, len(c.RECEIVERS))
    )
    for snr in c.RETEST_DB:
        totals = {}
        for i, seed in enumerate(c.DATA_SEEDS):
            with np.load(inputs / "retest" / f"seed_{seed}_snr{snr}.npz") as z:
                for method in c.MODELS:
                    a = z[method]
                    result, joint, _ = metrics(a)
                    totals[i, method] = np.array([joint[a["rx"] == rx].sum() for rx in c.RECEIVERS])
                    if stem.startswith(("table2a", "table2b")[i]):
                        quality = {
                            k: float(a[k][a["image_ok"] >= 0].mean(dtype=np.float64))
                            for k in ("psnr", "ssim", "lpips")
                        }
                        rows.append(dict(seed=seed, snr_db=snr, method=method, **quality, **result))
        if stem.startswith("table2c"):
            for method in c.MODELS:
                diff = (totals[1, method] - totals[0, method]) * (100 * len(c.RECEIVERS) / c.LEGAL)
                lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
                rows.append(
                    dict(snr_db=snr, method=method, delta_pp=diff.mean(), lo95_pp=lo, hi95_pp=hi)
                )
    return rows


def paired(stem, inputs):
    is_band = stem.startswith("table6")
    rows = []
    with np.load(inputs / ("bands.npz" if is_band else "ablation-grouped.npz")) as z:
        if is_band:
            chosen = [c.SEMANTIC_BANDS, c.RF_BANDS]
            encode = lambda pair: "/".join("".join(map(str, g)) for g in pair)
            keys = [encode(chosen)]
            meta = [("center", "", "")]
            for side, group in enumerate(chosen):
                for idx, old in enumerate(group):
                    for new in sorted(set(range(2**c.LEVELS)) - set(group)):
                        pair = [list(x) for x in chosen]
                        pair[side][idx] = new
                        keys.append(encode(pair))
                        meta.append((("semantic", "rf")[side], old, new))
        else:
            keys = c.CHAIN_STAGES
        reference = None
        for i, key in enumerate(keys):
            a = z[key]
            vals, joint, cut = metrics(a)
            header = (
                dict(stage=key)
                if not is_band
                else dict(branch=meta[i][0], removed=meta[i][1], added_band=meta[i][2], bands=key)
            )
            row = dict(**header, **vals, threshold=cut)
            if reference is not None:
                for name in ("rx", "tx", "source"):
                    np.testing.assert_array_equal(previous[name], a[name])
                row.update(
                    gained=int((joint & ~reference).sum()), lost=int((reference & ~joint).sum())
                )
                row["delta_joint"] = row["gained"] - row["lost"]
            else:
                row.update(
                    gained=0 if is_band else "",
                    lost=0 if is_band else "",
                    delta_joint=0 if is_band else "",
                )
            if is_band:
                row.update(
                    delta_image=vals["image"] - rows[0]["image"] if i else 0,
                    delta_rf=vals["rf"] - rows[0]["rf"] if i else 0,
                )
            rows.append(row)
            if i == 0 or not is_band:
                reference, previous = joint, a
    return rows


def architecture(inputs):
    timing = json.loads((inputs / "timing.json").read_text())
    with np.load(inputs / "architecture.npz") as z:
        return [
            dict(
                arm=k,
                steps=timing["step"],
                parameters=timing["parameters"][k],
                **metrics(z[k])[0],
                median_ms=(float(np.median(timing["ms"][k])) if "ms" in timing
                           else float(timing["published_median_ms"][k])),
            )
            for k in c.ARCH
        ]


def capture(inputs):
    scores = records(inputs / "capture-scores.csv")
    quality = {(r["method"], r["id"]): r for r in records(inputs / "capture-legal.csv")}
    rows = []
    for m in c.MODELS:
        group = [r for r in scores if r["method"] == m]
        legal = [r for r in group if int(r["tx"]) in (1, 2)]
        unknown = [r for r in group if int(r["tx"]) not in (1, 2)]
        assert len(unknown) == c.CAPTURE_UNKNOWN and all(int(r["rx"]) == 6 for r in unknown)
        assert len(legal) == len({r["id"] for r in legal}) == c.CAPTURE_LEGAL
        cut = threshold(
            np.array([float(r["score"]) for r in unknown if r["valid"] == "True"]), c.CAPTURE_BUDGET
        )
        q = {
            k: np.array([float(quality[m, r["id"]][k]) for r in legal])
            for k in ("psnr", "ssim", "lpips")
        }
        a = q["psnr"] >= c.CAPTURE_PSNR
        b = np.array(
            [
                r["valid"] == "True" and r["tx"] == r["winner"] and float(r["score"]) > cut
                for r in legal
            ]
        )
        rows.append(
            dict(
                method=m,
                **{k: v.mean() for k, v in q.items()},
                legal=len(legal),
                image=int(a.sum()),
                rf=int(b.sum()),
                joint=int((a & b).sum()),
                threshold=cut,
                image_given_rf_pct=100 * (a & b).sum() / b.sum() if b.any() else "",
                rf_given_image_pct=100 * (a & b).sum() / a.sum() if a.any() else "",
                joint_pct=100 * (a & b).mean(),
                image_pct=100 * a.mean(),
                rf_pct=100 * b.mean(),
            )
        )
    return rows


def design_ablation(inputs):
    sizes = json.loads((inputs / "design_sizes.json").read_text(encoding="utf8"))
    draws = np.random.default_rng(c.BOOTSTRAP_SEED).integers(0, len(c.RECEIVERS), (c.BOOTSTRAP_DRAWS, len(c.RECEIVERS)))
    rows = []
    with np.load(inputs / "design.npz") as data:
        ref = data["shared"]
        _, _, reference_joint, _ = flags(ref)
        for k in (*c.ARCH, *c.DESIGN_CONTROLS):
            a = data[k]
            for field in ("rx", "tx", "source"):
                np.testing.assert_array_equal(a[field], ref[field])
            image, rf, joint, cut = flags(a)
            gained = reference_joint & ~joint
            lost = joint & ~reference_joint
            diff = gained.astype(int) - lost.astype(int)
            per_rx = [diff[a["rx"] == rx].sum() for rx in c.RECEIVERS]
            lo, hi = np.percentile(np.asarray(per_rx)[draws].mean(1) * 100/c.LEGAL_PER_RX, [2.5, 97.5])
            rows.append(dict(variant=k, steps=c.ARCH_STEPS, parameters=sizes[k], legal=c.LEGAL, unknown=c.UNKNOWN,
                             false_accept=c.BUDGET, score_threshold=cut, image=int(image.sum()), rf=int(rf.sum()),
                             joint=int(joint.sum()), joint_pct=100*joint.sum()/c.LEGAL, reference_gained=int(gained.sum()),
                             reference_lost=int(lost.sum()), reference_delta=int(diff.sum()), lo95_pp=lo, hi95_pp=hi))
    return rows


def settings():
    return [
        dict(parameter=key, value=value)
        for key, value in [
            ("仿真数据", "CIFAR-100"),
            ("信噪比（dB）", ", ".join(map(str, c.SNR))),
            ("主工作点及注册 SNR（dB）", c.REFERENCE_DB),
            ("测试接收机", len(c.RECEIVERS)),
            ("每档合法包 / 未知包", f"{c.LEGAL:,} / {c.UNKNOWN:,}"),
            ("每个身份的注册包 / 单次查询包", f"{c.ENROLLMENT} / {c.QUERY}"),
            ("复数载荷符号数", c.SYMBOLS),
            ("Haar 层数 / 每带复系数数", f"{c.LEVELS} / {c.BAND_SIZE}"),
            ("语义 / RF 有序子带", f"{c.SEMANTIC_BANDS} / {c.RF_BANDS}"),
            ("每支修正系数数", len(c.SEMANTIC_BANDS) * c.BAND_SIZE),
            ("候选数 / 每个语义候选的 GDP 步数", f"{c.CANDIDATES} / {c.GDP_STEPS}"),
            ("图像通过 A", f"仿真 PSNR ≥ {c.SIM_PSNR} dB，实采 ≥ {c.CAPTURE_PSNR} dB"),
            ("RF 通过 B", "合法发射机身份判对且放行，无效或并列判决拒绝"),
            ("Guo / CommIN 打分", "距离比"),
            ("MSCBAM-DDPM 打分", "标准化平方距离"),
            ("TrustSem 打分", "最近本机模板的负距离"),
            (
                "各法在测试集的误收预算",
                f"仿真 {c.BUDGET}/{c.UNKNOWN:,}，实采 J6 {c.CAPTURE_BUDGET}/{c.CAPTURE_UNKNOWN}",
            ),
            ("联合训练种子 / 步数", f"{c.TRAIN_SEED} / {c.TRAIN_STEPS:,}"),
            ("联合训练损失权重", str(c.WEIGHTS)),
        ]
    ]


def run(stem, inputs=c.INPUT, out=c.OUT):
    if stem.startswith("fig1"):
        data = json.loads((inputs / "training.json").read_text())
        rows = []
        for item in data["trace"]:
            total = np.dot(c.WEIGHTS, np.array(item["losses"]) / c.SCALES)
            np.testing.assert_allclose(total, item["total"], rtol=1e-6)
            rows.append(
                dict(
                    step=item["step"],
                    **dict(zip(("image_loss", "rf_loss", "diffusion_loss"), item["losses"])),
                    total_loss=item["total"],
                )
            )
    elif stem.startswith(("fig2", "fig3", "fig4")):
        rows = simulation(stem, inputs)
    elif stem.startswith(("tableS2", "tableS3")):
        rows = simulation_supplement(stem, inputs)
    elif stem.startswith("fig5"):
        rows = heatmap(inputs)
    elif stem.startswith("table1"):
        rows = settings()
    elif stem.startswith("table2"):
        rows = seed_test(stem, inputs)
    elif stem.startswith("table3b"):
        rows = design_ablation(inputs)
    elif stem.startswith(("table3", "table6")):
        rows = paired(stem, inputs)
    elif stem.startswith("table4"):
        rows = architecture(inputs)
    else:
        rows = capture(inputs)
        if stem.startswith("tableS1"):
            rows = [
                {
                    k: r[k]
                    for k in (
                        "method",
                        "legal",
                        "image",
                        "rf",
                        "joint",
                        "image_pct",
                        "rf_pct",
                        "joint_pct",
                    )
                }
                for r in rows
            ]
    write(out / (stem + ".csv"), rows)
