# ATGD 复现指南

[English](README.md) · [论文 DOI](https://doi.org/10.1109/JIOT.2026.3764394) · [图表与命令](docs/STUDIES.md) · [补充实验](docs/SUPPLEMENT.md) · [验证记录](docs/VALIDATION.md)

**When Structure Speaks: A Causality-Motivated Topology Defense for Graph Neural Networks in IoT Systems**<br>
Yiqi Deng、Chen Yi、Wei Dai、Dawei Li、Guoai Xu，IEEE Internet of Things Journal，2026。

ATGD 用拓扑敏感性建模（TSM）估计边分数，再用双通道图净化（GPDCF）融合观测图与筛选图上的预测。复现从根目录的 `run.py` 开始。主实验不依赖旧权重，也无需安装 DeepRobust 或 PyG。

## 先检查环境

推荐 Python 3.12。以下命令在仓库根目录执行。Windows PowerShell 可用 `py -3.12 -m venv .venv` 创建环境，用 `.\.venv\Scripts\Activate.ps1` 激活。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --dataset toy --device cpu --offline --epochs 2 --seeds 1 2 --out results/smoke
```

合成数据仅用于检查流程。使用 NVIDIA 显卡时先安装与系统兼容的 PyTorch 2.5.1，再安装其余依赖。模型使用稠密邻接矩阵，先跑单个种子评估显存。

## 从一个真实条件开始

```bash
python run.py --dataset cora --attack meta --budget 5 --check
python run.py --dataset cora --attack meta --budget 5 --seeds 1 --offline --out results/pilot
python run.py --dataset cora --attack meta --budget 5 --offline --out results/main
python summarize.py results/main > summary.csv
```

首条命令按需下载并校验文件。若已获得配套私人归档，可将其中的 `data/` 复制到仓库根目录，执行 `python grid.py --offline` 校验全部 39 份输入。联网时可直接执行 `python grid.py` 准备缓存。加上 `--train` 才会训练全部 330 个模型。

结果保存在 `results/main/cora/meta5/`。配置、依赖版本和输入哈希见 `config.json`，划分和准确率按种子保存。重复运行相同条件请更换输出目录。默认使用种子 1–10，报告百分数和总体标准差。原始逐次划分未随论文提供。

## 论文实验索引

| 论文位置 | 入口 | 复现范围 |
|---|---|---|
| 表 I、II，图 2 | `run.py`、`grid.py` | Cora、CiteSeer、Polblogs 的 ATGD 主结果。Metattack 的 5 代表 5%，Nettack 的 5 代表每个目标节点 5 次扰动，仅在目标节点上评估。 |
| 图 3–5、表 X | [实验命令](docs/STUDIES.md) | 组件消融、边特征导出、五组参数扫描和三种骨干。补建的实验已注明实现差异。 |
| 表 III–V | [额外基准与压力测试](docs/SUPPLEMENT.md) | 保留 PR-BCD、TDGIA、异配图和防御感知评测代码。需要原始扰动图、预测或训练记录。 |
| 表 VI、VII | [损失与融合](docs/STUDIES.md) | 核对 20 轮主实验与 50 轮补充实验的不同划分。 |
| 表 VIII、IX | `research/diagnostics.py`、`supplementary_experiments/mechanisms/tsm_confirm.py` | 代表性种子、保留率、删边敏感性和重新拟合。 |
| 表 XI、XII | [时间与显存](docs/STUDIES.md) | 可记录新运行的开销。缺少原硬件环境及完整 Pubmed 对照输入。 |

补充实验先安装 `requirements-research.txt`。参考网格的模型检查点和主实验的结果文件用途不同。Pubmed 稀疏扩展仅覆盖原图及 25% 扰动，使用另外的模型与训练流程。它不能替代表 II 的完整 Pubmed 曲线。

## 会影响结果的实现差异

- 论文式 (14) 写作 Frobenius 范数平方，原程序使用未平方的范数。默认保留代码行为。
- 原大矩阵更新对随机 SVD 的右因子取行，可能与原矩阵形状不匹配。默认 `--svd legacy` 会发出警告并记录回退次数。可用 `--svd transposed` 独立测试转置右因子的版本。两者结果应分开报告。
- 主实验按验证准确率选择分类器及净化图，测试时用最终 TSM 和结构估计量计算融合分数。同步保存策略是独立补实验。
- 论文表 VIII 的 Polblogs 25% 单种子结果为 85.58%，已有 CPU 复测为 83.54%。表 II 同条件的十次均值为 85.83%。三者含义不同。

## 文件与版本

[来源清单](docs/source-inventory.csv) 记录原包全部 382 条文件路径、哈希与去向。原路径列保留日期以便追溯。可执行目录已统一改名。旧权重、第三方快照和历史脚本单独归档，不随主仓库自动加载。未代作者选择开源许可证。
