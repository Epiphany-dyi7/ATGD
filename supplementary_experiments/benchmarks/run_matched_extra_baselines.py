"""Compare defenses on saved graph inputs using validation-only model selection."""
from __future__ import annotations

import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

from torch_geometric.nn import GATConv, SAGEConv

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUNS = ROOT / "research" / "runs"
DEST = HERE / "matched_extra_baselines"
METHODS = ("GAT", "GraphSAGE")
EPOCHS = 200


class GAT(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.first = GATConv(width, 8, heads=8, dropout=.6)
        self.last = GATConv(64, classes, heads=1, dropout=.6)

    def forward(self, features, edges):
        hidden = self.first(F.dropout(features, p=.6, training=self.training), edges)
        return self.last(F.dropout(F.elu(hidden), p=.6, training=self.training), edges)


class GraphSAGE(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.first = SAGEConv(width, 64)
        self.last = SAGEConv(64, classes)

    def forward(self, features, edges):
        hidden = F.relu(self.first(features, edges))
        return self.last(F.dropout(hidden, p=.5, training=self.training), edges)


def edge_index(graph):
    return torch.tensor(np.asarray(graph.nonzero()), dtype=torch.long, device=DEVICE)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def train(method, graph, x, split, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    y = split["labels"]
    train_idx, val_idx = split["train"], split["val"]
    classes = int(y[train_idx].max()) + 1
    model_type = GAT if method == "GAT" else GraphSAGE
    model = model_type(x.shape[1], classes).to(DEVICE)
    features = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
    edges = edge_index(graph)
    labels = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    train_idx = torch.as_tensor(train_idx, device=DEVICE)
    val_idx = torch.as_tensor(val_idx, device=DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=.005 if method == "GAT" else .01, weight_decay=5e-4)
    best_key = (-1, -float("inf"))
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optim.zero_grad()
        loss = F.cross_entropy(model(features, edges)[train_idx], labels[train_idx])
        loss.backward()
        optim.step()
        model.eval()
        with torch.no_grad():
            logits = model(features, edges)[val_idx]
            key = (int((logits.argmax(1) == labels[val_idx]).sum()),
                   -float(F.cross_entropy(logits, labels[val_idx])))
        if key > best_key:
            best_key, best_state, best_epoch = key, deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    return model, best_epoch


@torch.no_grad()
def predict(method, model, graph, features):
    model.eval()
    scores = model(torch.as_tensor(features, dtype=torch.float32, device=DEVICE), edge_index(graph))
    if not torch.isfinite(scores).all():
        raise ValueError(f"Nonfinite scores: {method}")
    return scores.argmax(1).cpu().numpy()


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    rows = []
    for dataset in ("cora", "citeseer"):
        for seed in (1, 2, 3):
            folder = RUNS / dataset / f"seed{seed}"
            feature_path = folder / "features.npz"
            features = sp.load_npz(feature_path).toarray()
            split_path = folder / "split.npz"
            split = dict(np.load(split_path))
            for condition in ("prbcd5", "prbcd15", "prbcd25", "tdgia5"):
                poisoned = condition.startswith("prbcd")
                target = folder / condition
                graph_path = target / "adj.npz"
                graph = sp.load_npz(graph_path).tocsr()
                comparison_split = dict(np.load(
                    target / "learned" / "split.npz" if poisoned
                    else folder / "clean" / "learned" / "split.npz"
                ))
                assert all(np.array_equal(split[key], comparison_split[key]) for key in split)
                train_graph = graph if poisoned else sp.load_npz(folder / "clean_adj.npz").tocsr()
                eval_feature_path = feature_path if poisoned else target / "features.npy"
                eval_features = features if poisoned else np.load(eval_feature_path)
                assert np.array_equal(eval_features[:len(features)], features)
                if poisoned:
                    previous = HERE / "prbcd" / dataset / condition / str(seed) / "manifest.json"
                    manifest = json.loads(previous.read_text(encoding="utf-8"))
                    assert manifest["graph_hash"] == digest(graph_path)
                    assert manifest["feature_hash"] == digest(feature_path)
                    for key, lock in manifest["split_hashes"].items():
                        assert lock == hashlib.sha256(np.ascontiguousarray(split[key]).tobytes()).hexdigest()
                else:
                    manifest = next(row for row in tdgia if (
                        row["dataset"], row["condition"], int(row["seed"])
                    ) == (dataset, condition, seed))
                    assert manifest["graph_sha"] == digest(graph_path)
                    assert manifest["feature_sha"] == digest(eval_feature_path)
                    assert (graph[:len(features), :len(features)] != train_graph).nnz == 0
                test = split["test"]
                for method in METHODS:
                    model, selected_epoch = train(method, train_graph, features, split, seed)
                    pred = predict(method, model, graph, eval_features)
                    accuracy = 100 * float(np.mean(pred[test] == split["labels"][test]))
                    np.save(DEST / f"{dataset}_{condition}_{seed}_{method}.npy", pred)
                    rows.append(dict(dataset=dataset, condition=condition, seed=seed, method=method,
                                     accuracy=accuracy, selected_epoch=selected_epoch,
                                     graph_sha=digest(graph_path), features_sha=digest(eval_feature_path),
                                     split_sha=digest(split_path)))
                    print(dataset, condition, seed, method, round(accuracy, 2), flush=True)
    write_rows(DEST / "per_seed.csv", rows)
    summary = []
    for dataset, condition, method in dict.fromkeys(
        (row["dataset"], row["condition"], row["method"]) for row in rows
    ):
        values = [row["accuracy"] for row in rows if
                  (row["dataset"], row["condition"], row["method"]) == (dataset, condition, method)]
        assert len(values) == 3
        summary.append(dict(dataset=dataset, condition=condition, method=method, n=len(values),
                            accuracy=mean(values), sample_sd=stdev(values)))
    write_rows(DEST / "summary.csv", summary)


if __name__ == "__main__":
    with (HERE / "tdgia" / "per_seed.csv").open(newline="", encoding="utf-8") as stream:
        tdgia = list(csv.DictReader(stream))
    main()
