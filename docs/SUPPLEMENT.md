# Supplementary experiments

[Overview](../README.md) · [Validation and discrepancies](VALIDATION.md) · [Source inventory](source-inventory.csv)

All commands start at the repository root. The six research groups are under [supplementary_experiments](../supplementary_experiments/). The two STABLE drivers share one implementation with separate [Cora and CiteSeer settings](../supplementary_experiments/stable_matched/settings.json). The main classifier is shared with the 20-epoch benchmark. The supplementary runtime adds topology caching, instrumentation and replayable checkpoints.

## Choose a starting point

| Paper material | Implementation and scope |
|---|---|
| Table I, Table II and Fig. 2 | [Main runner](../run.py) for clean, Metattack and Nettack on three graphs. The sparse Pubmed study below covers two conditions only. Matched STABLE uses three seeds on two graphs. |
| Table III | Archived PR-BCD and TDGIA evaluations, including matched extra baselines. Original graphs and control predictions are required. |
| Table IV | Chameleon and Squirrel multihop comparisons on splits 0–2. The later held-out study uses splits 3–9. |
| Table V | Fixed-graph stress evaluation. Report native and refined results separately. The evaluation script does not reconstruct the original attack search. |
| Table VI | Native loss and mapping ablations. Focus on Cora 15% and CiteSeer 5%. The soft fixed-support study is a separate experiment. |
| Table VII | CiteSeer 5% fusion controls. The native direct mode consumes the dense score mean. Keep the fixed-weight controls with and without regularization distinct. |
| Table VIII | [Seed 10 diagnostics](../research/diagnostics.py) on Cora and Polblogs. Record selected-graph retention separately from the final gate. |
| Table IX | [Independent confirmation](../supplementary_experiments/mechanisms/tsm_confirm.py) at 10% and 20%. The 15% and 25% study is exploratory. |
| Figs. 3–5 and Table X | [Controlled reruns](STUDIES.md) for three component ablations, edge statistics, parameter sweeps and two alternative backbones. |
| Tables XI and XII | [Timing boundaries](STUDIES.md#tables-xi-and-xii--resource-measurements) and separate sparse Pubmed study. Exact profiler and dense Pubmed comparisons remain unverified. |

## Environment and public inputs

Use Python 3.12 and a fresh environment as in the [main guide](REPRODUCTION.md). The commands below use POSIX shell variables. On Windows, replace each variable with its directory path. Use a new working copy for independent repeats. Some scripts lock selections, reuse saved runs or refuse to overwrite a directory. Never load untrusted PyTorch checkpoints. Leave Python assertions enabled.

```bash
python -m pip install -r requirements-research.txt
python grid.py
python grid.py --offline
python -m unittest discover -s tests -v
python -m pytest -q atgd_het/tests

S=supplementary_experiments
R=$S/atgd_validation_refinement
F=$S/benchmarks
W=$S/robustness_checks
M=$S/mechanisms
```

Keep the cache in the default `data/` directory. The grid verifies 39 files. It does not download the historical archives listed below. The supplementary split follows DeepRobust 0.2.11 rounding. Train/validation/test counts are 247/249/1988 for Cora and 210/211/1688 for CiteSeer, leaving one node unused in each graph. The main runner assigns every node. Do not mix the two sets of splits or checkpoints.

### Independent experiments

These commands can run separately after the public data check. No earlier checkpoint is required.

```bash
python research/diagnostics.py
python "$M/tsm_confirm.py"
python "$M/objectives.py"
python "$W/native.py"
```

- **Diagnostics** use 20 epochs, seed 10 and three budgets. See `research/diagnostics/summary.csv`.
- **TSM confirmation** trains 12 fresh 50-epoch predictors using seeds 591–593. It fits the scorer on 900 edges and evaluates 500 disjoint edges. Test nodes are the intersection of the three original test sets. The metric is Spearman correlation with absolute change in mean negative log likelihood. See `tsm_confirm/per_seed.csv` and `summary.csv` next to the script.
- **Objectives** selects a soft fixed-support configuration using seeds 1–2 and assesses it on seeds 541–543 for 90 epochs. **Native** retests loss scaling, mappings and fusion on seeds 431–433. Each script writes a validation table, locked configuration and assessment rows under its own directory.

### Reference checkpoints and controls

```bash
python research/run_grid.py --phase mechanism --datasets cora citeseer --seeds 1 2 3
python research/probe_scores.py --condition meta15 --edges 500
```

The first step trains 50 epochs per model on clean, 5%, 15% and 25% Metattack graphs. Allow several GB for dense checkpoints. The release adds CiteSeer control runs needed downstream. Look under `research/runs/<dataset>/seed<seed>/<condition>/<mode>/` for `model.pt`, `split.npz`, `logits.npy`, `result.json` and the training log. A 20-epoch main-run summary cannot substitute for this bundle. The second command creates `learned/score_validation/per_edge.csv` for each 15% graph. Subsequent probes exclude these edges.

This is a fresh run against the shared model. The original audit bundles and historical source ZIP were absent. Two historical configuration files are indexed separately. The runner records the current implementation hashes. It makes no claim that the historical audit passed.

### 1. Matched STABLE and validation refinement

Run both datasets before evaluating refinement. Each STABLE run checks the graph, node indices, labels and predictions from the reference checkpoint. The contrastive stage allows up to 10,000 epochs with patience 20. The classifier uses 200 epochs. The 25% condition retains the original hyperparameters sourced from the 20% configuration.

```bash
python "$S/stable_matched/run_matched.py" --dataset cora
python "$S/stable_matched/run_matched.py" --dataset citeseer
python "$S/stable_matched/run_matched.py" --dataset cora --verify-only
python "$S/stable_matched/run_matched.py" --dataset citeseer --verify-only
python "$R/run_refinement.py"
python "$R/run_refinement.py" --evaluate
python "$R/run_label_diffusion.py"
python "$R/run_synchronized.py"
python "$R/run_synchronized.py" --evaluate
python "$R/run_replication.py"
python "$R/run_replication.py" --evaluate
python "$F/run_archived_benchmarks.py" heldout
```

- STABLE writes separate `stable_matched/cora/` and `stable_matched/citeseer/` reports. `--verify-only` replays saved weights and checks the selected epoch. The shared code adapts the [STABLE implementation](https://github.com/likuanppd/STABLE) identified in the attachment as commit `b3c5a37cda042600dfe611b0f6f9c29cfec701e8`. CPU device handling and sparse conversions have been adapted.
- Refinement locks one validation-selected head per dataset before evaluation. Label diffusion consumes that selection and per-seed predictions. Synchronized training checkpoints the predictor and estimator together. Replication holds the 25% data splits fixed and uses new model seeds 101–103. The separate held-out evaluation changes the splits using seeds 201–203.
- Compare the paired rows in `per_seed.csv` before reading `summary.csv`. Supplementary scripts generally use sample standard deviation. The ten-run main benchmark uses population standard deviation.

### 2. Edge scoring, refits and ablations

Run these after the reference grid and 500-edge probe. Preserve the order of the first three commands. The exploratory scorer excludes prior edge sets when present.

```bash
python "$F/run_edge_score.py"
python "$W/score.py"
python "$M/tsm.py"
python research/loss_ablation_native.py --dataset cora
python research/loss_ablation_native.py --dataset citeseer
python research/revision_channels/run_channels.py
```

The first two probes compare alternative predictors on the 15% graphs. Exploratory TSM refitting partitions 900/300/500 edges for fitting, selection and testing. Its held-out labels are separate from training labels. The native loss runner retrains a clean anchor, checks logits and varies one term at a time. The release extends the original Cora driver to CiteSeer. Channel controls compare compensation-only and purification-only runs against learned and fixed-equal fusion on clean and 25% graphs.

### 3. Sparse Pubmed and heterophily

These scripts require additional inputs. The original ZIP contains the code but omits the graph files.

```bash
python "$F/run_pubmed.py"
python "$F/run_pubmed_ablation.py"
python research/heterophily/data.py
python "$F/run_heterophily.py"
python "$W/heterophily.py"
```

- Place `pubmed.npz` and `pubmed_meta_adj_0.25.npz` in `data/`. The clean NPZ uses CSR keys prefixed by `adj_matrix.` and `attr_matrix.` plus `labels`. The perturbed graph is a SciPy sparse NPZ. The loader checks 19,717 nodes, 500 features and the edge budget. Training uses 120 epochs, seeds 201–203 and 1/2/4 propagation steps. The original ablation explicitly requires a validation winner of `soft2`. Do not edit the lock if another candidate wins.
- The [Geom-GCN loader](../research/heterophily/data.py) fetches clean files and official splits. For each of chameleon and squirrel, supply exactly one `gradient_r0.05_seed*.npz` and a matching JSON with the flip count under `research/heterophily/attacks_cache/<dataset>/split{0,1,2}/`. The held-out study cycles the archived graphs by split modulo three.
- The separate [ATGD-Het](../atgd_het/) package covers SNAP-Patents and WGTL. Inspect `python -m atgd_het.run_meta_experiment --help` and `python -m atgd_het.summarize_meta_results --help`. It expects WGTL graph, perturbation and persistence-image files. The frozen 15% manifest records historical settings and hashes. It is not an automatically loaded configuration. This extension is distinct from Table IV.

### 4. Archived benchmarks, extra baselines and stress tests

Complete the matched refinement and label-diffusion steps first. These evaluations need the original artifacts below. Run only the corresponding branch when its inputs are available.

```bash
python "$F/run_archived_benchmarks.py" prbcd
python "$F/run_archived_tdgia.py"
python "$F/run_matched_extra_baselines.py"
python "$M/stress.py"
python "$W/robust.py"
```

Use `research/runs/<dataset>/seed<seed>/` as the root for each data/seed pair.

| Branch | Required artifacts |
|---|---|
| PR-BCD | `prbcd5`, `prbcd15`, `prbcd25` with adj.npz, learned model, split, logits and GCN/Jaccard control logits. The optional `python research/run_grid.py --phase prbcd` generates 5% and 10% only. It cannot recreate the archived three-budget comparison. |
| TDGIA | `tdgia1` and `tdgia5` with adj.npz, features.npy and ATGD, GCN and Jaccard logits. Original nodes and their features must match the clean prefix. |
| Extra baselines | PR-BCD manifests and TDGIA per-seed rows, plus PyTorch Geometric for GAT and GraphSAGE. The PR-BCD generator also needs a PyG build exposing `torch_geometric.contrib.nn.PRBCDAttack`. |
| Stress | `adaptive_evasion5` and `adaptive_evasion10` with graph and logits for the original and matched-transfer inputs. Also supply `research/metaattack_attempt/<dataset>_seed<seed>_rate50_full/meta_attack_adj.npz`, the adjacent victim_retrain bundle, and `research/metaattack_baseline_compare/MetaAttack_baseline_comparison_summary.csv`. |
| Robust retest | TDGIA predictions, fixed evasion and transfer inputs, victim retraining bundles and matched STABLE protocols. |

### 5. DeepRobust interface check

In a separate Python 3.12 environment with the main requirements installed, install the optional baseline dependencies and run the synthetic check.

```bash
python -m pip install -r requirements-baselines.txt
python supplementary_experiments/baseline_checks/smoke_deeprobust.py
```

Read `local_smoke_tests.json` beside the script. GCNSVD, RGCN and ProGNN each run for two CPU epochs on a 64-node graph. Passing checks finite logits and output shape only.

## Source accounting

The [inventory](source-inventory.csv) indexes all 382 non-directory entries in the supplied ZIP by SHA-256. The original non-English notes filename has an English display label. All 25 Python files under the original supplementary directory map to 24 files here. Only the two matched STABLE drivers share a destination. Repeated filenames such as score.py and run_edge_score.py denote different methods. The inventory distinguishes historical wrappers, external checkpoints and third-party archives from executable release code. The companion private archive deduplicates the raw files by digest. Historical names appear in the inventory only for traceability. The historical output files required by some scripts were already absent from that ZIP.

Authors with the original archive can recover the 133 historical entries in a separate directory. This optional operation verifies every selected file and never imports or runs historical code.

```bash
python research/restore_legacy.py /path/to/atgd.zip --out ../atgd-history
```

In that directory, look under `ATGD-codes/ATGD-codes/ATGD_others/cora/` for the two hyperparameter scripts and component ablations, and `ATGD-codes/ATGD-codes/cora/meta/` for GAT, GraphSAGE, GIN and ChebNet variants. Older wrappers can use workstation-specific paths and fixed seeds. These files are for provenance and comparison. No historical file is needed for the public-data examples.
