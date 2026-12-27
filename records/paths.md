# 原版与整理版的位置

| 对象 | 本机绝对路径 |
| --- | --- |
| 原研究工程 | `C:\Users\zhf\Desktop\ZHNAGYU\code_代码0918\2-Gen-Transitive-Wavelet-PLA-final` |
| 本次依据的定稿目录 | `C:\Users\zhf\Desktop\ZHNAGYU\code_代码0918\2-Gen-Transitive-Wavelet-PLA-final\output\定稿选带072-406` |
| 已有迁移副本，提供部分冻结模型、训练轨迹及原始依赖 | `D:\newTrust` |
| 本次新建的独立工程 | `C:\Users\zhf\Desktop\ZHNAGYU\code_代码0918\2-Gen-Transitive-Wavelet-PLA-final\TrustSem-clean` |

## 原研究工程的一级目录

- `0_v17_core/`
- `20260921-024024-trustsem-pv1/`
- `2_v18_paper_bundle/`
- `checkpoints/`
- `dual_wavelet_lab/`
- `newcode/`
- `output/`
- `outputs/`
- `research/`
- `Section 6/`
- `tmp/`

原算法及对照实现位于 `research/condition_combinations_3017/` 和 `dual_wavelet_lab/`，最近一版的仿真逐包记录与图表在 `output/定稿选带072-406/`；实采及骨干对照在该目录的子目录中。旧迁移副本的一级目录如下。

- `algorithms/`
- `config/`
- `data/`
- `experiments/`
- `figures/`
- `models/`
- `records/`
- `reports/`
- `results/`

## 新版的一级目录

- `01-offline training/`
- `02-online run/`
- `03-Figures/`
- `04-Output Data/`
- `common/`
- `data/`
- `records/`

根目录中 `README.md` 给出运行顺序，`requirements.txt` 记录环境。逐文件来源见 [source-map.csv](source-map.csv)。这些绝对路径供本机溯源，运行入口按新工程自身位置寻址。
