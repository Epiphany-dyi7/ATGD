# Validation record

## Cora · 5% Metattack

A CPU run with the v1.2.0 release model completed 20 epochs for each of ten distinct seeds. The resulting test accuracy was **82.58 ± 0.60%**, against **82.52 ± 1.16%** in Table II. The observed mean differs by +0.06 percentage points. The table below reports measurements from the ten-seed replication. It does not recover the original training splits.

`python run.py --dataset cora --attack meta --budget 5 --seeds 1 2 3 4 5 6 7 8 9 10`

| Seed | Best validation (%) | Test (%) |
|---:|---:|---:|
| 1 | 84.3373 | 82.6459 |
| 2 | 80.7229 | 81.9920 |
| 3 | 81.1245 | 81.9920 |
| 4 | 85.9438 | 84.0543 |
| 5 | 85.5422 | 82.6459 |
| 6 | 80.7229 | 82.5453 |
| 7 | 88.7550 | 81.9416 |
| 8 | 80.7229 | 82.4447 |
| 9 | 83.9357 | 82.3944 |
| 10 | 84.3373 | 83.0986 |

The summary uses population standard deviation across seeds. The CPU environment used Python 3.12.16 on macOS arm64, PyTorch 2.5.1 and four Torch threads. See [configuration](validation-config.json) for input hashes and parameters. All ten runs were repeated with the cleaned release. See [raw measurements](cora-meta5.csv). Each recorded 20 legacy SVD fallbacks across 20 epochs.

## Other checks

- Verified all 33 public graph conditions and split integrity offline after downloading 39 files. [Input check](input-check.txt) columns are dataset, condition, budget, node count, observed undirected edge count and changed undirected edge count.
- Ran one training epoch and test evaluation for CiteSeer Nettack budget 1 and Polblogs Metattack 25%, both with seed 1. These checks establish execution only.
- Ran a two-seed, two-epoch synthetic test and checked source-class parity and split handling.
- The remaining ten-run conditions, CUDA execution and hosted GitHub Actions have not been validated here.

### Release checks

The v1.2.0 checks included 13 offline unit tests, 9 ATGD-Het tests, one-epoch Cora runs for the three Table X adapters at 5%, the no-TSM control at 5%, and both severe-attack inputs at β = 0.01. The Polblogs one-epoch check used the transposed SVD option. The Fig. 4 example exported 1,222 inserted and 5,024 retained Cora edges. These small runs establish execution only. A new 50-epoch CiteSeer 15% reference run returned 70.97% and an exact logit replay on CPU.

## Supplementary validation

The detailed Table VIII and IX measurements below were retained from the earlier local validation of the same source archive. They were not rerun as full grids in v1.2.0.

The CPU checks below used the same pinned environment with psutil 7.2.2. They are independent measurements. See the [commands and inputs](SUPPLEMENT.md).

### Table IX · Edge-deletion sensitivity

For each of four conditions, we trained three predictors using seeds 591, 592 and 593. Each run used 900 fitting edges and 500 separate evaluation edges. The jobs were split by dataset and budget. No training hyperparameter was changed. The table reports Spearman's ρ as mean ± sample standard deviation. Larger values indicate stronger agreement with absolute loss changes after edge deletion.

| Dataset | Budget | Original TSM | Degree | Refitted TSM | Paper, refitted TSM |
|---|---:|---:|---:|---:|---:|
| Cora | 10% | −0.007 ± 0.288 | 0.151 ± 0.034 | 0.292 ± 0.005 | 0.306 ± 0.019 |
| Cora | 20% | −0.031 ± 0.196 | 0.145 ± 0.052 | 0.316 ± 0.022 | 0.317 ± 0.038 |
| CiteSeer | 10% | −0.166 ± 0.110 | 0.274 ± 0.082 | 0.339 ± 0.033 | 0.329 ± 0.048 |
| CiteSeer | 20% | −0.193 ± 0.059 | 0.271 ± 0.018 | 0.375 ± 0.019 | 0.384 ± 0.009 |

The refitted scorer had the highest mean correlation in all four conditions. [All 36 scorer records](table-ix.csv) include signed correlations and top-decile overlap. This experiment measures ranking, not classification accuracy.

### Table VIII · Representative seed

[Six measured runs](table-viii.csv) used seed 10 and 20 epochs. Retention counts observed edges present in the validation-selected purified graph. The final gate is measured separately. The CSV was assembled from the stored run records.

| Dataset | Budget | Test accuracy | Paper accuracy | Selected graph retention |
|---|---:|---:|---:|---:|
| Cora | 5% | 82.85% | 82.85% | 99.765% |
| Cora | 15% | 82.29% | 82.29% | 100.000% |
| Cora | 25% | 78.62% | 78.62% | 100.000% |
| Polblogs | 5% | 89.26% | 89.26% | 98.986% |
| Polblogs | 15% | 85.79% | 85.79% | 100.000% |
| Polblogs | 25% | 83.54% | 85.58% | 98.914% |

Polblogs at 25% differed by −2.04 percentage points and retained 98.914% of input edges versus 100% in the paper. The reason is unresolved. The original execution environment and exact intermediate states were unavailable.

### Additional checks

- A 50-epoch CiteSeer 15% run with seed 1 produced 70.97% accuracy. Replaying its checkpoint gave zero maximum absolute logit difference. The 500-edge probe completed on that checkpoint.
- GCNSVD, RGCN and ProGNN each returned finite 64 × 3 logits in the synthetic CPU test with DeepRobust 0.2.11. We used the extracted distribution and its graph dependencies in an isolated directory. The complete optional installation was not tested from a clean environment.
- Offline tests cover a small STABLE contrastive fit, separate dataset settings, sparse Pubmed logits and gradient equivalence on synthetic inputs, and ATGD-Het fixtures. Full matched STABLE runs, archived attack replays, full Pubmed, SNAP-Patents, validation sweeps and GPU execution remain unverified.
