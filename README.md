# TrustSem 论文复现工程

[当前实验方案（表 3 合并 RF 模块，10 页）](records/paper.pdf) · [含独立结构对照（11 页）](records/paper-with-design.pdf)。仿真用包内估计 SNR 选择用于匹配的指纹，≤ 6 dB 用 8 维子带指纹，> 6 dB 用 48 维身份网络指纹。实采 J5、J6 使用各自的本机特征。语义子带按槽位依次为 **0、7、2**，RF 子带为 **4、0、6**。四种方法共用发送事件，比较 Guo、CommIN、MSCBAM-DDPM 和 TrustSem。查某一张图、某个表或它的输入，请从 [图表入口索引](records/figure-index.md) 进入。

| 一级目录 | 用途 |
| --- | --- |
| `common/` | [公共参数](common/config.py)、收发模型、两种去噪骨干及冻结实现的依赖映射 |
| `01-offline training/` | 训练联合模型、共享与独立骨干对照、Wi-Fi 图像适配器。输出写入独立目录 |
| `02-online run/` | 每个论文图表一个 Python 入口，生成同名 CSV。数值实验默认加载冻结权重推理；用 `--replay` 可从逐包记录重算 |
| `03-Figures/` | 每个图表一个同名 Python 入口。读取 CSV，生成 EPS、PDF 和 PNG。公共样式在 `_lib/` |
| `04-Output Data/` | 17 份 CSV 和对应的 EPS、PDF、PNG，冻结权重在 `checkpoints/` |
| `data/` | CIFAR-100、本次 Wi-Fi 采集归档、实采注册及载荷输入、配套编解码器资料 |
| `records/` | 逐包输入、训练轨迹、论文、来源与校验记录。原有参考实现的许可及说明在 `upstream/` |

## 运行

以下 PowerShell 命令在本目录运行。原实验环境为 Windows、Python 3.9、PyTorch 2.8 与 CUDA 12.6；完整推理与训练使用 NVIDIA GPU。数值汇总和绘图可在 CPU 上运行。中文图表建议安装微软雅黑。完整复现使用 [固定版本清单](requirements.txt)。

```powershell
python -m pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt

# 1. 从定稿逐包记录重新计算图 2 的数据
python "02-online run/fig2-joint-and-conditional.py" --replay
# 2. 只改线型或图例时运行这一条即可
python "03-Figures/fig2-joint-and-conditional.py"
# 3. 从模型权重和接收输入重新跑图 2，将结果写入指定目录
python "02-online run/fig2-joint-and-conditional.py" --infer --output ".work/recheck"
# 4. 检查每个入口及输出、重新计算全部 CSV 并与交付版比较
python "records/verify.py" --replay
```

一次重新生成整套图表可用以下两条命令。模型推理按每个实验单独运行。图 2、3、4 基于同一批推理记录，附表 S2、S3 按信噪比和方法列出这些记录的百分比，图 5 使用其中的 8 dB 档。推理结束时会打印逐包记录目录。在线入口的 `--inputs` 接受含 `simulation/`、`retest/` 或相应逐包文件的目录，可复用已有推理批次。

```powershell
Get-ChildItem "02-online run/*.py" | ForEach-Object { python $_.FullName --replay; if ($LASTEXITCODE) { throw $_.Name } }
Get-ChildItem "03-Figures/*.py" | ForEach-Object { python $_.FullName; if ($LASTEXITCODE) { throw $_.Name } }
```

离线训练示例见下。每个入口处理一种确实需要训练的模型，多个图表共用一个模型时，训练一次即可。`--smoke` 仅执行短程前向与参数更新。完整训练须去掉该参数并指定另一空目录。既有冻结模型直接用于论文重放。完整联合训练写出的 `training.json` 可直接作为图 1 在线入口的输入，例如 `python "02-online run/fig1-validation-loss.py" --inputs ".work/full-joint" --output ".work/recheck"`。

```powershell
python "01-offline training/fig1-validation-loss.py" --smoke --output ".work/short-joint"
python "01-offline training/table4-backbone-cost.py" --smoke --output ".work/short-backbones"
python "01-offline training/table5-capture-quality.py" --smoke --output ".work/short-wifi"
```

## 实验口径

- 仿真主工作点为 8 dB，曲线从 0 至 24 dB 每 2 dB 一档。每档 16 台接收机、2,560 个合法包、4,096 个未知包。图像质量线为 18 dB。每法每档在测试分数上选门槛，使未知误收为 56 包。这些工作点用于等误收比较。
- 图像通过记为 A，RF 身份正确且放行记为 B。联合通过数逐包统计 A 与 B 同时成立的事件。P(A|B) 用 RF 正确放行数作分母，P(B|A) 用图像达标数作分母。分母为零时标为未定义。
- 实采以同一轮次对齐图像与前导，质量线为 36 dB，使用 1,254 个合法轮次。562 个未知轮次都在 J6。各方法在 J6 对齐到 8 个未知误收，并把同一方法的门槛应用到 J5。J5 的未知误收率没有实测分母。
- 仿真通过 `--infer` 重建相应发射与接收事件，文献基线的图像恢复沿用原实验为其配套的发送编码器。实采完整分片沿用原配套解码参考；缺片轮次重放恢复模型。图 1 从实际训练验证轨迹计算，表 1 从配置生成。逐包归档的单项达标标记对应上述定稿质量线。如要改变质量线开展新实验，应重新推理或根据逐包质量值重判。
- [表 3](<04-Output Data/table3-module-ablation.pdf>) 采用首批 8 dB（种子 412188）和 3,500 步结构对照权重，依次加入语义扩散与 GDP、分任务选带、共享骨干、固定 RF 投影与受约束 RF 扩散、分任务双输出头。全开联合通过为 2,237；主实验定稿权重的 2,256 单独报告。
- [表 3b](<04-Output Data/table3b-design.pdf>) 与表 4 共用 3,500 步重训参照，分别比较共享骨干、分任务输出权重、分任务选带。
- 图 1 使用 3,800 步联合训练的轨迹。表 4 比较各训练 3,500 步的共享与独立骨干。正式 CSV 保留论文实测时延，新设备推理时间随硬件与运行负载变化。
- `common/runtime.py` 从工程内部构造可删除的 `.work/engine/` 相对目录，让原收发实现能按它预期的位置读取注册库及权重。在 Windows 上若安装目录很深，可用 `$env:TRUSTSEM_WORK = "D:\TrustSem-work"` 指定较短的临时目录。移动整个工程时应当一并保留 `data/`、`records/` 及权重目录。

[原版与新版的路径和一级大纲](records/paths.md) · [来源映射](records/source-map.csv) · [复现核查](records/validation.md)
