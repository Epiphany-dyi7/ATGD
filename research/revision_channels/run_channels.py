"""Retrained fusion ablation on archived clean and MetaAttack benchmark graphs."""
from __future__ import annotations

import contextlib
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import runtime as rt

DATASETS = ("cora", "citeseer")
CONDITIONS = {"clean": None, "meta25": 0.25}
SEEDS = (1, 2, 3)
MODES = {"compensation": 0.0, "purification": 1.0}


class UseOneChannel(nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, statistic: torch.Tensor) -> torch.Tensor:
        return torch.full_like(statistic, self.value)


def exact_accuracy(scores, labels, indices):
    return float(100 * np.mean(scores[indices].argmax(axis=1) == labels[indices]))


def run():
    rt.enable_fast()
    rt.dump(HERE / "protocol.json", {
        "datasets": DATASETS,
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "epochs": 50,
        "modes": MODES,
        "adaptive_penalty_single_channel": 0,
        "matched_controls": {"fixed_equal": "fixed_noreg", "native_learned": "learned"},
        "selection": "same native validation selection and checkpoint behavior",
        "source_sha256": rt.sha(rt.SRC / "model.py"),
        "torch": str(torch.__version__),
    })
    records = []
    for dataset in DATASETS:
        for condition, rate in CONDITIONS.items():
            for seed in SEEDS:
                data = rt.load_data(dataset, seed)
                archive = rt.ROOT / "runs" / dataset / f"seed{seed}"
                graph_path = archive / "clean_adj.npz" if rate is None else (
                    rt.BASE / "data" / f"{dataset}_meta_adj_{rate}.npz"
                )
                graph = sp.load_npz(graph_path)
                adj, features, labels = rt.dense_data(data, graph)
                reference = {}
                for short, stored in (("fixed_equal", "fixed_noreg"), ("native_learned", "learned")):
                    folder = archive / condition / stored
                    with np.load(folder / "split.npz") as split:
                        for key, expected in (("train", data.idx_train), ("val", data.idx_val),
                                              ("test", data.idx_test), ("labels", data.labels)):
                            assert np.array_equal(split[key], expected)
                    bundle = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
                    assert np.array_equal(bundle["A"].to_dense().numpy(), graph.toarray())
                    reference[short] = exact_accuracy(np.load(folder / "logits.npy"), data.labels, data.idx_test)
                    reported = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                    assert abs(reference[short] - reported["test_acc"]) < 1e-5
                    del bundle
                for mode, weight in MODES.items():
                    rt.seed(seed)
                    args = rt.args_for(dataset, seed, 50, "fixed_noreg")
                    victim = rt.M.ATGD(None, args, rt.TORCH_DEVICE, features.shape[1])
                    victim.model.alpha_net = UseOneChannel(weight).to(rt.TORCH_DEVICE)
                    folder = HERE / dataset / condition / f"seed{seed}" / mode
                    folder.mkdir(parents=True, exist_ok=True)
                    rt.sync()
                    start = time.perf_counter()
                    with (folder / "train.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
                        victim.fit(features, adj, labels, data.idx_train, data.idx_val)
                    logits, alpha, _, _ = rt.native_predict(victim, features)
                    rt.sync()
                    values = logits.detach().cpu().numpy()
                    assert float(alpha.item()) == weight and np.isfinite(values).all()
                    acc = exact_accuracy(values, data.labels, data.idx_test)
                    np.save(folder / "logits.npy", values)
                    row = {
                        "dataset": dataset, "condition": condition, "seed": seed, "mode": mode,
                        "accuracy": acc, **reference, "fixed_equal_minus_branch_pp": reference["fixed_equal"] - acc,
                        "seconds": time.perf_counter() - start, "input_graph_sha256": rt.sha(graph_path),
                        "split_sha256": rt.sha(archive / condition / "learned" / "split.npz"),
                    }
                    rt.dump(folder / "result.json", row)
                    records.append(row)
                    print(f"{dataset} {condition} {seed} {mode}: {acc:.4f}", flush=True)
                    del victim
    summaries = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            for mode in (*MODES, "fixed_equal", "native_learned"):
                group = [r for r in records if r["dataset"] == dataset and r["condition"] == condition]
                if mode in MODES:
                    group = [r for r in group if r["mode"] == mode]
                    values = [r["accuracy"] for r in group]
                else:
                    group = [r for r in group if r["mode"] == "compensation"]
                    values = [r[mode] for r in group]
                assert len(values) == len(SEEDS)
                summaries.append(dict(dataset=dataset, condition=condition, mode=mode,
                                      n=len(values), mean=statistics.mean(values), sd=statistics.stdev(values)))
    for filename, rows in (("per_seed.csv", records), ("summary.csv", summaries)):
        with (HERE / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run()
