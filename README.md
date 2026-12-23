# ATGD

**When Structure Speaks: A Causality-Motivated Topology Defense for Graph Neural Networks in IoT Systems**

Yiqi Deng, Chen Yi, Wei Dai, Dawei Li, and Guoai Xu<br>
*IEEE Internet of Things Journal*, 2026

[中文复现指南](README.zh-CN.md) · [Paper](https://doi.org/10.1109/JIOT.2026.3764394) · [Reproduction guide](docs/REPRODUCTION.md) · [Supplementary experiments](docs/SUPPLEMENT.md) · [Validation results](docs/VALIDATION.md) · [Citation](#citation)

ATGD defends graph neural networks against structural poisoning. Given node features and an observed graph, the **Topological Sensitivity Modeling (TSM)** scores edges using learned node representations and seven structural features. **Graph Purification via Dual-Channel Filtering (GPDCF)** combines predictions from the observed and purified graphs.

This release trains the ATGD classifier from scratch on **Cora, CiteSeer, and Polblogs**. It covers clean graphs and precomputed Metattack and Nettack perturbations. The [experiment protocol](docs/REPRODUCTION.md) describes the data splits, hyperparameters, and scope of the release.

## Quick start

Run the following commands from the repository root with Python 3.12. The first training run uses a synthetic graph and needs no dataset download.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --dataset toy --device cpu --offline --epochs 2 --seeds 1 2 --out results/smoke
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell. For CUDA, see [installation notes](docs/REPRODUCTION.md#environment).

## Replicate a Table II condition

The first command downloads and verifies the Cora graph and its 5% Metattack counterpart. The second runs 20 epochs for each of ten seeds. The third checks and summarizes the saved results.

```bash
python run.py --dataset cora --attack meta --budget 5 --check
python run.py --dataset cora --attack meta --budget 5 --offline --out results/main
python summarize.py results/main
```

| Cora · 5% Metattack | Test accuracy, mean ± standard deviation |
|---|---:|
| Paper, Table II | 82.52 ± 1.16% |
| Independent CPU replication, seeds 1–10 | 82.58 ± 0.60% |

The means differ by 0.06 percentage points. The spreads differ by 0.56 points. The original per-run splits were unavailable. See the [per-seed measurements](docs/VALIDATION.md) before comparing results.

## Run other experiments

| Task | Command |
|---|---|
| Clean CiteSeer | `python run.py --dataset citeseer` |
| Polblogs under 25% Metattack | `python run.py --dataset polblogs --attack meta --budget 25` |
| Cora under Nettack, one edit per target | `python run.py --dataset cora --attack nettack --budget 1` |
| Validate all 33 conditions | `python grid.py` |
| Train all 330 models using the verified cache | `python grid.py --train --offline` |
| Export the full grid to CSV | `python summarize.py results/grid > summary.csv` |

Use `--seeds 1` for a single run. Each training command needs a new output directory for the selected condition. To repeat an experiment, pass a different `--out` path.

### Figures and backbone studies

Use [the study guide](docs/STUDIES.md) for component ablations, edge statistics, hyperparameter sweeps, loss and fusion controls, and backbone changes. The experiment launcher previews conditions by default. Add `--train` to execute a selection.

```bash
python experiments.py fig3
python experiments.py fig5
python experiments.py table10
python edge_features.py --budget 25 --seed 10
```

**Numerical compatibility.** The source implementation uses an unsquared Frobenius norm and a legacy low-rank update. On the ten-seed Cora replication, a shape mismatch triggered the original shrinkage fallback at every epoch. The runner logs this count. Use `--svd transposed` in a separate output directory to evaluate the corrected factor orientation. See [implementation details](docs/REPRODUCTION.md#training-and-model-selection).

## Supplementary experiments

The [supplementary guide](docs/SUPPLEMENT.md) maps the paper to the scripts and lists prerequisites in execution order. Start with the [Table VIII diagnostics and Table IX replication](docs/VALIDATION.md#supplementary-validation) for public-data examples.

| Research area | Code |
|---|---|
| Validation refinement, label diffusion, synchronized training and replication | [Refinement](supplementary_experiments/atgd_validation_refinement/) |
| Matched Cora and CiteSeer comparisons | [STABLE](supplementary_experiments/stable_matched/) |
| Sparse Pubmed, heterophily, PR-BCD, TDGIA and extra baselines | [Follow-up studies](supplementary_experiments/benchmarks/) |
| Edge scoring, held-out heterophily, native and robustness retests | [Retests](supplementary_experiments/robustness_checks/) |
| TSM refitting, independent confirmation, loss objectives and stress tests | [Mechanism studies](supplementary_experiments/mechanisms/) |
| GCNSVD, RGCN and ProGNN interface checks | [DeepRobust](supplementary_experiments/baseline_checks/) |

[Research runtime](research/) · [ATGD-Het extension](atgd_het/) · [Source inventory](docs/source-inventory.csv)

The original ZIP omitted some perturbed graphs, archived predictions and the Pubmed inputs. The supplementary guide lists them explicitly. The sparse Pubmed extension covers clean and 25% only. Full hardware tables and all external baseline rows have not been reproduced.

## Repository guide

| Path | Contents |
|---|---|
| [atgd/model.py](atgd/model.py) | TSM, dual-channel GCN, structure estimation, training, and evaluation |
| [atgd/utils.py](atgd/utils.py) | Graph convolution and proximal updates |
| [atgd/data.py](atgd/data.py) | Public data retrieval, integrity checks, graph preprocessing, and splits |
| [run.py](run.py) · [grid.py](grid.py) · [summarize.py](summarize.py) | Single-condition training, benchmark sweep, and CSV export |
| [tests](tests/) | Offline tests for data integrity, splits, proximal updates, and result aggregation |

## Citation

If you use ATGD in your research, please cite the paper.

```bibtex
@article{deng2026structure,
  author  = {Deng, Yiqi and Yi, Chen and Dai, Wei and Li, Dawei and Xu, Guoai},
  title   = {When Structure Speaks: A Causality-Motivated Topology Defense for Graph Neural Networks in {IoT} Systems},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  doi     = {10.1109/JIOT.2026.3764394}
}
```

## Acknowledgments and rights

The data pipeline follows [DeepRobust](https://github.com/DSE-MSU/DeepRobust) conventions and uses public inputs from [gnn-meta-attack](https://github.com/danielzuegner/gnn-meta-attack) and [Pro-GNN](https://github.com/ChandlerBang/Pro-GNN). The graph convolution layer follows [pygcn](https://github.com/tkipf/pygcn). Please credit the corresponding projects and follow their terms when using their resources.

No open-source license is granted with this release. The paper, datasets, and third-party software remain subject to their respective terms.
