# Component studies and parameter sweeps

[Main protocol](REPRODUCTION.md) · [Supplementary protocols](SUPPLEMENT.md) · [Measured results](VALIDATION.md)

The commands below use the same loader and training loop as the main benchmark. These are controlled reruns. The archived programs often combine argument parsing, dataset-specific paths and training at import time. The adapters here isolate the study variable and keep the same split convention across variants. Compare runs within one protocol.

## Fig. 3 · Component ablations

Preview the 72 conditions first. The second command runs four one-seed models at one budget. The third exports completed conditions only. Use a fresh output root for a full experiment.

```bash
python experiments.py fig3
python experiments.py fig3 --dataset cora --budget 5 --seeds 1 --train --out results/pilot
python experiments.py fig3 --csv --out results/pilot > components.csv
python experiments.py fig3 --train --offline
```

| Case | Change from the shared model |
|---|---|
| full | TSM and dual-channel GCN |
| no-tsm | Both channels use the observed normalized graph, with constant sensitivity 1 and an unweighted reconstruction penalty. This follows the ab1 source. |
| single | Both GCN layers use the selected graph. The channel coefficient is 1, as in ab2. |
| similarity | Replace seven topological inputs by standardized cosine similarity and Euclidean distance on endpoint attributes. The learned endpoint embeddings remain. |

The similarity variant implements the description in Fig. 3. Its exact historical training script could not be identified. Do not substitute this row for the separate ATGD-heu baseline without checking the scoring rule.

## Fig. 4 · Edge-feature comparison

```bash
python edge_features.py --budget 25 --seed 10 --offline
```

The CSV in `results/features/` contains one row per observed undirected Cora edge. An inserted edge exists only in the perturbed graph. A retained edge exists in both. Deleted edges have no observed score and are excluded. Adamic–Adar and normalized edge betweenness use the observed graph with 50 sampled sources for betweenness. Cosine and L2 use raw attributes. The paper does not uniquely specify the input representation, scaling, sampling or budget for this figure. The command is an example for comparing distributions and does not reconstruct the published axes.

## Fig. 5 · One-factor sensitivity

```bash
python experiments.py fig5
python experiments.py fig5 --case beta_0.01 --seeds 1 --train --offline --out results/pilot
python experiments.py fig5 --train --offline
python experiments.py fig5 --csv > sweeps.csv
```

The 56 conditions cross Cora Metattack 25% and Nettack 5 with the [sweep values](../experiments.py). Each point resets all other parameters to the main defaults. The paper reports ranges and selected values. Intermediate points are release choices informed by the two archived hyperparameter scripts. Use validation data for model selection.

| CLI parameter | Role | Default |
|---|---|---:|
| `--lambda-1` | L1 weight | 0.0005 |
| `--lambda-2` | Nuclear update weight | 1.5 |
| `--beta` | Adaptive penalty | 0.01 |
| `--recon-k` | Offset in k − W | 2 |
| `--gate-c` | Coefficient in 0.5 + c × mean(W) | 0.3 |

## Tables VI and VII · Loss and fusion

For the 50-epoch studies, use the [reference grid and native ablation sequence](SUPPLEMENT.md#reference-checkpoints-and-controls). For a separate 20-epoch comparison, these commands illustrate the controls. Each output root is unique.

```bash
python run.py --dataset cora --attack meta --budget 15 --mapping off --out results/no-recon
python run.py --dataset cora --attack meta --budget 15 --beta 0 --out results/no-adapt
python run.py --dataset cora --attack meta --budget 15 --recon-k 1 --out results/one-minus
python run.py --dataset cora --attack meta --budget 15 --mapping exp --out results/exp
python run.py --dataset citeseer --attack meta --budget 5 --fusion equal --beta 0 --out results/equal
python run.py --dataset citeseer --attack meta --budget 5 --fusion edge-mean --out results/edges
python run.py --dataset citeseer --attack meta --budget 5 --fusion dense-mean --out results/dense
```

The default MLP receives a mean over all matrix entries including zeros. The supplementary native direct control also uses this dense statistic. In the paper, the direct control refers to the mean of scored edges. The optional edge-mean variant averages over nonzero entries of the estimated adjacency and uses this statistic for both fusion and the gate. Table VIII input-edge diagnostics use a separate observed-edge mask. Keep these quantities distinct.

## Table X · Alternative backbones

```bash
python experiments.py table10
python experiments.py table10 --train --offline
python experiments.py table10 --csv > backbones.csv
```

The 18 conditions use Cora and Polblogs at 0%, 5% and 10%. The [adapters](../atgd/variants.py) implement the structure of the archived Cora GAT and GraphSAGE drivers in PyTorch. GAT shares an eight-head first layer and has separate one-head outputs. GraphSAGE uses two independent two-layer mean aggregators. Both use nonzero adjacency support, including self-loops. Initialization and reduction order can differ from the original PyG operators. This grid covers ATGD rows only. The WGTL and vanilla rows require separate baseline implementations.

## Tables XI and XII · Resource measurements

`run.py` stores elapsed seconds for initialization and fitting, seconds per epoch, and peak CUDA allocated bytes for each seed. CPU runs report null for GPU memory. CUDA timing synchronizes before and after fitting. The [research runtime](../research/runtime.py) also records topology timings with caching. These timing boundaries differ from the component profiler in Table XI. Table XII used dense Pubmed and ProGNN. The sparse Pubmed extension is a separate experiment. The source archive does not establish an exact reproduction of the two hardware tables.
