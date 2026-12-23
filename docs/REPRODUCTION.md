# Reproducing the ATGD benchmarks

[README](../README.md) · [Measured results](VALIDATION.md) · [Reference configuration](validation-config.json)

## Environment

The CPU validation used Python 3.12.16 on macOS arm64 with four PyTorch threads. The [requirements](../requirements.txt) pin PyTorch 2.5.1, NumPy 1.26.4, SciPy 1.13.1, NetworkX 3.3, and scikit-learn 1.5.1. The training entry point works without DeepRobust, PyTorch Geometric, or pretrained weights.

For NVIDIA systems, install a compatible PyTorch 2.5.1 wheel from the [PyTorch version guide](https://pytorch.org/get-started/previous-versions/) before installing the requirements. Check the active interpreter and device with the following commands.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

The runner selects CUDA when available and CPU otherwise. Use `--device cpu` with run.py to force CPU execution. The dense adjacency and edge-neighborhood tensors can consume substantial memory. Run one condition first to check capacity. The toy graph uses label-derived features and serves only as an execution check.

## Data preparation

The first run downloads the requested inputs to `data/`. Each file is checked against [39 SHA-256 digests](../atgd/inputs.json). To prepare a separate machine, download the entire cache once, copy the directory to that machine, and verify it offline.

```bash
python grid.py --data data
python grid.py --data data --offline
```

The raw graphs come from [gnn-meta-attack](https://github.com/danielzuegner/gnn-meta-attack/tree/master/data). The [Pro-GNN repository](https://github.com/ChandlerBang/Pro-GNN) supplies perturbed adjacency matrices, target lists, and fixed splits. The loader symmetrizes the clean graph, removes self-loops, and selects the largest connected component in node order. Perturbations must match that component. See the [input verification log](input-check.txt) for edge counts by condition.

| Dataset | Nodes in paper Table I | Nodes used | Clean undirected edges | Classes |
|---|---:|---:|---:|---:|
| Cora | 2,708 | 2,485 | 5,069 | 7 |
| CiteSeer | 3,327 | 2,110 | 3,668 | 6 |
| Polblogs | 1,222 | 1,222 | 16,714 | 2 |

Polblogs has no raw node features. The loader constructs an identity matrix before component selection. Selecting its rows leaves 1,490 feature columns for 1,222 nodes. Creating a new identity matrix after component selection would change the model initialization.

## Evaluation protocol

| Input | Budget values | Split and evaluation |
|---|---|---|
| Clean | 0 | Stratified 10% training, 10% validation, 80% test |
| Metattack | 5, 10, 15, 20, 25 percent | Same seed-dependent splits as clean. The perturbation stays fixed across seeds. |
| Nettack | 1, 2, 3, 4, 5 edits per target | Fixed Pro-GNN split. Only the supplied test targets count toward accuracy. |

The runner checks that every changed Nettack edge touches a listed target. It rejects duplicate or overlapping indices. Fixed targets avoid accidental overlap with training or validation nodes when changing seeds. For Metattack, evaluating a fixed perturbed graph on new splits measures transfer across splits.

The default seed list is 1 through 10. Earlier research wrappers sometimes repeated seed 10. The release seeds Python, NumPy, and PyTorch before initializing each model. Hardware, library versions, and stochastic operations can still affect results. The main experiments in the paper used an NVIDIA A800.

## Training and model selection

| Setting | Value |
|---|---|
| Backbone | Full-batch dual-channel GCN, hidden width 16, dropout 0.5 |
| Schedule | 20 epochs, one structure update and two classification updates per epoch |
| Classifier and TSM | Adam, learning rate 0.01, weight decay 0.0005 |
| Structure | SGD, learning rate 0.01, momentum 0.9, clipping to [0, 1] |
| Regularization | λ₁ = 0.0005, λ₂ = 1.5, β = 0.01 |
| Edge gate | Threshold 0.5 + 0.3 times the mean sensitivity |
| Low-rank update | Rank 100 and two power iterations for matrices larger than 500 along either axis |

The original implementation selects the classifier and purified graph by validation accuracy. Test evaluation uses those saved values together with the final TSM and structure estimate. No test labels are used to select the epoch.

For numerical comparability, the large-matrix update retains the research implementation's indexing of the third output of `torch.svd_lowrank` and its support mask. PyTorch returns V. The code takes its leading rows as a right factor, which differs from the usual reconstruction with V transposed. For a square N × N adjacency and rank 100, this generally produces an N × 100 reconstruction. Multiplying it by the N × N support mask raises a shape error. The historical fallback shrinks the full matrix by a scalar derived from its Frobenius norm. This release emits a warning and records the number of fallbacks in each result. CUDA out-of-memory errors are re-raised.

The opt-in `--svd transposed` mode uses Vᵀ with the rank-100 approximation and support mask. It does not silently fall back. It changes the numerical method, so report its results separately. Eq. (14) uses a squared norm. The archived objective and both release modes use the unsquared Frobenius norm. In the original estimator the TSM is a registered child, so the structure optimizer and L1 update also visit its parameters. This behavior is retained for comparison.

```bash
python run.py --dataset cora --attack meta --budget 5 --seeds 1 --svd transposed --out results/transposed
```

## Outputs and repeat runs

For `--out results/main --dataset cora --attack meta --budget 5`, the output tree is as follows.

```text
results/main/cora/meta5/
├── config.json        # CLI arguments, model settings, versions, hashes, edge changes
├── seed1/
│   ├── result.json    # best validation accuracy, test accuracy, elapsed seconds
│   └── split.npz      # train, val, test node indices
├── ...                # one directory per seed
└── summary.json       # n, mean_pct, std_pct, ddof
```

The per-seed JSON also records fit time, seconds per epoch, peak CUDA bytes and SVD fallback count. Accuracy is expressed in percent. The runner uses population standard deviation across seeds (`ddof=0`). A single run has zero reported spread by definition. The CSV exporter recomputes the mean and standard deviation and checks each summary before writing any rows.

If a run stops midway, preserve its output and select a fresh `--out` directory for the rerun. If a download fails, check connectivity to raw.githubusercontent.com. A checksum error signals a changed or damaged input. Compare the file with the manifest before retrying with a clean cache.

## Coverage

The main grid covers 33 conditions with ten runs each. See the [supplementary guide](SUPPLEMENT.md) for independent experiments, checkpoint dependencies, additional datasets, and the precise boundaries of the archived comparisons. The [validation record](VALIDATION.md) distinguishes measured results from paper references.
