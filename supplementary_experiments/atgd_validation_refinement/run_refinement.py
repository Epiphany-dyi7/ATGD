"""Validation-selected dual-channel refinement on the archived ATGD graphs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "research" / "runs"
META = ROOT / "data"
STABLE = HERE.parent
CONDITIONS = ("clean", "meta15", "meta25")
DATASETS = ("cora", "citeseer")
SEEDS = (1, 2, 3)
# Each entry specifies feature-similarity edge reweighting, added neighbors,
# propagation steps, restart probability, and strength of a feature residual.
GRID = {
    "original_structure": (False, 0, 2, 0.20, 0.35),
    "soft_1hop": (True, 0, 1, 0.20, 0.45),
    "soft_4hop": (True, 0, 4, 0.20, 0.35),
    "recover5_1hop": (True, 5, 1, 0.20, 0.35),
    "recover5_4hop": (True, 5, 4, 0.20, 0.35),
    "recover10_6hop": (True, 10, 6, 0.15, 0.25),
    "recover15_8hop": (True, 15, 8, 0.10, 0.20),
}
EPOCHS = 180
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tensor(array, dtype=torch.float32):
    return torch.as_tensor(array, dtype=dtype, device=DEVICE)


def inputs(dataset, condition, seed):
    saved = BASE / dataset / f"seed{seed}"
    run = saved / condition / "learned"
    adj_path = saved / "clean_adj.npz" if condition == "clean" else (
        META / f"{dataset}_meta_adj_{int(condition[4:])/100}.npz"
    )
    adj = sp.load_npz(adj_path).toarray()
    features = sp.load_npz(saved / "features.npz").toarray()
    with np.load(run / "split.npz") as f, np.load(saved / "split.npz") as control_split:
        split = {key: f[key].copy() for key in ("train", "val", "test", "labels")}
        assert all(np.array_equal(split[k], control_split[k]) for k in split)
    bundle = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    assert np.array_equal(bundle["A"].to_dense().numpy(), adj)
    structure = bundle["S"].to_dense().numpy()
    assert structure.shape == adj.shape and np.isfinite(structure).all()
    assert np.array_equal(adj, adj.T) and np.min(structure) >= 0
    hashes = {key: sha(path) for key, path in (
        ("graph", adj_path), ("features", saved / "features.npz"),
        ("split", run / "split.npz"), ("original", run / "model.pt")
    )}
    return tensor(adj), tensor(structure), tensor(features), split, hashes


def row_normalize(graph):
    graph = graph.clone()
    graph.fill_diagonal_(1.0)
    return graph / graph.sum(1, keepdim=True)


@torch.no_grad()
def prepare(raw, structure, features):
    node_features = F.normalize(features, dim=1) * (features.shape[1] ** 0.5)
    torch.manual_seed(103)
    left, singular, _ = torch.svd_lowrank(F.normalize(features, dim=1), q=128, niter=4)
    # Retain some scale information while reducing the influence of leading directions.
    latent = F.normalize(left * singular.sqrt(), dim=1)
    lexical = F.normalize(features, dim=1)
    similarity = (0.30 * (lexical @ lexical.T) + 0.70 * (latent @ latent.T)).clamp_min(0)
    similarity.fill_diagonal_(0.0)
    graph = 0.5 * (structure + structure.T)
    # Keep the learned weights on observed edges. Score only graph features, without labels.
    graph = graph * raw
    weighted = graph * (0.05 + similarity).square()
    candidates = {}
    for name, (soft, count, steps, restart, _) in GRID.items():
        a = weighted if soft else graph
        if count:
            vals, neighbors = (similarity * (1 - raw)).topk(count, dim=1)
            recovered = torch.zeros_like(raw).scatter_(1, neighbors, 0.30 * vals.square())
            a = a + torch.maximum(recovered, recovered.T)
        a = row_normalize(a).to_sparse_csr()
        propagated = node_features
        for _ in range(steps):
            propagated = (1 - restart) * (a @ propagated) + restart * node_features
        candidates[name] = propagated
    compensation = (.7 * (row_normalize(raw).to_sparse_csr() @ node_features) + .3 * node_features)
    return candidates, compensation, node_features


class DualChannelHead(nn.Module):
    def __init__(self, num_inputs, num_classes, feature_residual):
        super().__init__()
        self.shared = nn.Linear(num_inputs, 64)
        self.purify = nn.Linear(64, num_classes)
        self.compensate = nn.Linear(64, num_classes)
        self.local = nn.Linear(64, num_classes)
        self.fusion = nn.Parameter(torch.tensor(1.0))
        self.feature_residual = feature_residual

    def forward(self, refined, observed, features):
        hidden = self.shared(F.dropout(
            torch.stack((refined, observed, features)), .4, self.training)).relu()
        hp, hc, hf = F.dropout(hidden, .5, self.training).unbind(0)
        alpha = self.fusion.sigmoid()
        p, c, f = self.purify(hp), self.compensate(hc), self.local(hf)
        c = (1 - self.feature_residual) * c + self.feature_residual * f
        return alpha * p + (1 - alpha) * c


def fit(refined, observed, features, splits, seed, feature_residual):
    torch.manual_seed(seed)
    train = tensor(splits["train"], torch.long)
    val = tensor(splits["val"], torch.long)
    labels = splits["labels"]
    train_y, val_y = tensor(labels[splits["train"]], torch.long), tensor(labels[splits["val"]], torch.long)
    classes = int(train_y.max().item()) + 1
    model = DualChannelHead(features.shape[1], classes, feature_residual).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.02)
    tr = tuple(x.index_select(0, train) for x in (refined, observed, features))
    va = tuple(x.index_select(0, val) for x in (refined, observed, features))
    best = (-1.0, float("-inf"))
    best_epoch = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(*tr), train_y, label_smoothing=.08)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            validated = model(*va)
            accuracy = (validated.argmax(1) == val_y).float().mean().item()
            val_loss = F.cross_entropy(validated, val_y).item()
        if (accuracy, -val_loss) > best:
            best = accuracy, -val_loss
            best_epoch = epoch
            weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(weights)
    with torch.no_grad():
        scores = model(refined, observed, features).cpu().numpy()
    assert np.isfinite(scores).all()
    check = np.mean(scores[splits["val"]].argmax(1) == labels[splits["val"]])
    assert abs(check - best[0]) < 1e-6
    return scores, check * 100, -best[1], best_epoch, {k: v.cpu() for k,v in weights.items()}


def train_all():
    validation = []
    run_lock = HERE / "selection.json"
    if run_lock.exists():
        raise SystemExit("Configuration is already locked. Use --evaluate or choose a new study folder.")
    for dataset in DATASETS:
        for condition in CONDITIONS:
            for seed in SEEDS:
                raw, structure, features, split, hashes = inputs(dataset, condition, seed)
                refinements, observed, original = prepare(raw, structure, features)
                for setting, refined in refinements.items():
                    folder = HERE / "runs" / dataset / condition / str(seed) / setting
                    folder.mkdir(exist_ok=True, parents=True)
                    scores, acc, loss, epoch, weights = fit(
                        refined, observed, original, split, seed, GRID[setting][-1])
                    np.save(folder / "predictions.npy", scores)
                    torch.save(weights, folder / "head.pt")
                    row = {"dataset":dataset, "condition":condition, "seed":seed, "setting":setting,
                           "validation_accuracy":acc, "validation_loss":loss, "epoch":epoch,
                           "input_hashes":json.dumps(hashes,sort_keys=True)}
                    validation.append(row)
                print(dataset, condition, seed, "completed", flush=True)
    write_csv(HERE / "validation.csv", validation)
    selected = {}
    for dataset in DATASETS:
        def group_score(setting):
            group = [r for r in validation if r["dataset"] == dataset and r["setting"] == setting]
            return mean(r["validation_accuracy"] for r in group), -mean(r["validation_loss"] for r in group)
        selected[dataset] = max(GRID, key=group_score)
    run_lock.write_text(json.dumps({
        "method": "frozen learned adjacency and feature-regularized, retrained dual-channel head",
        "ranking": "one setting per dataset by mean validation accuracy over every seed and budget, then lower mean validation loss",
        "settings": selected, "candidates": GRID, "epochs": EPOCHS, "grid_sha":sha(HERE / "validation.csv")
    }, indent=2), encoding="utf-8")
    print("Locked validation choices:", selected, flush=True)


def evaluate():
    lock = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))
    assert lock["grid_sha"] == sha(HERE / "validation.csv")
    validation = read_csv(HERE / "validation.csv")
    rows = []
    for dataset in DATASETS:
        setting = lock["settings"][dataset]
        stable = read_csv(STABLE / "stable_matched"/dataset / "per_seed.csv")
        for condition in CONDITIONS:
            for seed in SEEDS:
                raw, structure, features, split, hashes = inputs(dataset, condition, seed)
                archive = next(row for row in validation if (row["dataset"], row["condition"],
                               int(row["seed"]), row["setting"]) == (dataset,condition,seed,setting))
                assert json.loads(archive["input_hashes"]) == hashes
                folder = HERE / "runs" / dataset / condition / str(seed) / setting
                preds = np.load(folder / "predictions.npy")
                val, test, labels = (split[k] for k in ("val","test","labels"))
                assert abs(100 * np.mean(preds[val].argmax(1) == labels[val]) -
                           float(archive["validation_accuracy"])) < 1e-9
                ref = next(r for r in stable if (r["condition"],int(r["seed"])) == (condition,seed))
                with np.load(BASE / dataset / f"seed{seed}" / condition / "learned" / "split.npz") as saved:
                    assert np.array_equal(saved["test"], test) and np.array_equal(saved["labels"], labels)
                replay_original = np.load(BASE / dataset / f"seed{seed}" / condition / "learned" / "logits.npy")
                original = float(np.mean(replay_original[test].argmax(1) == labels[test]) * 100)
                assert abs(original - float(ref["atgd_acc"])) < 1e-5
                refined = float(np.mean(preds[test].argmax(1) == labels[test]) * 100)
                rows.append(dict(dataset=dataset,condition=condition,seed=seed,setting=setting,
                                 atgd=original,stable=float(ref["stable_acc"]),refined=refined,
                                 delta_to_atgd=refined-original,delta_to_stable=refined-float(ref["stable_acc"])))
    write_csv(HERE / "per_seed.csv", rows)
    summary = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            group = [r for r in rows if (r["dataset"],r["condition"]) == (dataset,condition)]
            rec = dict(dataset=dataset,condition=condition,n=len(group),setting=lock["settings"][dataset])
            for key in ("atgd","stable","refined","delta_to_atgd","delta_to_stable"):
                data = [r[key] for r in group]
                rec[key] = mean(data)
                rec[key+"_sd"] = stdev(data)
            summary.append(rec)
    write_csv(HERE / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.evaluate:
        evaluate()
    else:
        train_all()
