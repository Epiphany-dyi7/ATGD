from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import random
import statistics
import sys
import time
from copy import deepcopy

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE
META = ROOT / "data"
sys.path.insert(0, str(SOURCE / "upstream"))
from model import GCN
from robcon import get_contrastive_emb
from utils import adj_new_norm, get_reliable_neighbors, preprocess_adj

SEEDS = (1, 2, 3)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

def inputs(seed, condition):
    root = ATGD / f"seed{seed}"
    reference = root / condition / "learned"
    clean_path = root / "clean_adj.npz"
    graph_path = clean_path if condition == "clean" else META / f"{DATASET}_meta_adj_{CONDITIONS[condition]['budget']/100}.npz"
    feature_path = root / "features.npz"
    split_path = reference / "split.npz"
    graph = sp.load_npz(graph_path).tocsr().astype(np.float32)
    clean = sp.load_npz(clean_path).tocsr()
    features = sp.load_npz(feature_path).tocsr()
    with np.load(split_path) as split, np.load(root / "split.npz") as seed_split:
        assert all(np.array_equal(split[key], seed_split[key]) for key in split.files)
        labels, train, val, test = (split[key].astype(np.int64) for key in ("labels", "train", "val", "test"))
    assert graph.shape == (len(labels), len(labels)) and features.shape[0] == len(labels)
    assert (graph != graph.T).nnz == 0 and not graph.diagonal().any() and np.all(graph.data == 1)
    all_indices = np.concatenate((train, val, test))
    assert np.unique(all_indices).size == all_indices.size
    assert len(all_indices) == len(labels) - 1 and len(labels) == {"cora": 2485, "citeseer": 2110}[DATASET]
    bundle = torch.load(reference / "model.pt", map_location="cpu", weights_only=False)
    assert np.array_equal(bundle["A"].to_dense().numpy(), graph.toarray())
    del bundle
    ref_logits = np.load(reference / "logits.npy")
    ref_acc = float(np.mean(ref_logits[test].argmax(axis=1) == labels[test]) * 100)
    assert abs(ref_acc - json.loads((reference / "result.json").read_text())["test_acc"]) < 1e-5
    flips = sp.triu(graph != clean, k=1).nnz
    assert flips == int(clean.nnz // 2 * CONDITIONS[condition]["budget"] / 100)
    hashes = {path.name: sha(path) for path in (graph_path, feature_path, split_path, reference / "logits.npy")}
    hashes["ATGD_checkpoint"] = sha(reference / "model.pt")
    return graph, features, labels, train, val, test, ref_acc, flips, hashes

def run(seed, condition):
    config = CONDITIONS[condition]
    folder = HERE / "runs" / condition / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    graph, features, labels, train, val, test, ref_acc, flips, hashes = inputs(seed, condition)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger = logging.Logger(f"{condition}-{seed}")
    handler = logging.FileHandler(folder / "contrastive.log", mode="w")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    start = time.perf_counter()
    try:
        initial_graph = preprocess_adj(features, graph, logger, threshold=config["jt"])
        embeds, _ = get_contrastive_emb(
            logger, initial_graph, torch.from_numpy(features.toarray().astype(np.float32)).unsqueeze(0),
            adj_delete=graph-initial_graph, lr=0.001, weight_decay=0.0,
            nb_epochs=10000, beta=config["beta"],
        )
        embeds = embeds.squeeze(0)
        assert embeds.shape == (len(labels), 512) and torch.isfinite(embeds).all()
        pruned = preprocess_adj(sp.csr_matrix(embeds.cpu().numpy()), graph, logger,
                                jaccard=False, threshold=config["cos"])
    finally:
        handler.close()
    refined = torch.from_numpy(pruned.toarray().astype(np.float32)).to(DEVICE)
    get_reliable_neighbors(refined, embeds, k=config["k"], degree_threshold=1)
    norm = adj_new_norm(refined, config["alpha"])
    assert torch.isfinite(norm).all()

    labels_t = torch.as_tensor(labels, device=DEVICE)
    train_t, val_t = (torch.as_tensor(idx, device=DEVICE) for idx in (train, val))
    model = GCN(embeds.shape[1], 16, int(labels.max())+1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best_key = (-1, float("-inf"))
    history = []
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_logits = model(norm, embeds)[train_t]
        loss = F.cross_entropy(train_logits, labels_t[train_t])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(norm, embeds)[val_t]
            correct = int((val_logits.argmax(1) == labels_t[val_t]).sum())
            val_loss = F.cross_entropy(val_logits, labels_t[val_t]).item()
        assert np.isfinite(val_loss)
        history.append({"epoch": epoch, "val_correct": correct, "val_loss": val_loss})
        if (correct, -val_loss) > best_key:
            best_key = (correct, -val_loss)
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
    model.load_state_dict(best_state)
    with torch.no_grad():
        logits = model(norm, embeds).cpu().numpy()
    if DEVICE == "cuda": torch.cuda.synchronize()
    result = {
        "seed": seed, "condition": condition, "budget": config["budget"],
        "atgd_acc": ref_acc, "stable_acc": float(np.mean(logits[test].argmax(1) == labels[test]) * 100),
        "stable_val_correct": best_key[0], "stable_val_loss": -best_key[1], "stable_epoch": best_epoch,
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "edge_flips": flips, "input_edges": graph.nnz//2, "after_jaccard_edges": initial_graph.nnz//2,
        "after_cosine_edges": pruned.nnz//2, "seconds": time.perf_counter()-start, "config": config,
        "input_sha256": hashes,
    }
    with (folder / "val_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    np.save(folder / "stable_logits.npy", logits)
    torch.save({"weights": {k: v.cpu() for k, v in best_state.items()}, "embedding": embeds.cpu(),
                "normalized_graph": norm.to_sparse_coo().cpu()}, folder / "stable_checkpoint.pt")
    write_json(folder / "result.json", result)
    print(f"{condition:<7} seed={seed}  ATGD={ref_acc:.4f}  STABLE={result['stable_acc']:.4f}  "
          f"best_epoch={best_epoch}  {result['seconds']:.1f}s", flush=True)

def summarize():
    rows = []
    summaries = []
    for condition in CONDITIONS:
        group = []
        for seed in SEEDS:
            folder = HERE / "runs" / condition / f"seed{seed}"
            record = json.loads((folder / "result.json").read_text())
            _, _, labels, _, val, test, ref_acc, flips, hashes = inputs(seed, condition)
            assert record["input_sha256"] == hashes and record["edge_flips"] == flips
            assert record["atgd_acc"] == ref_acc
            replay = torch.load(folder / "stable_checkpoint.pt", map_location="cpu", weights_only=True)
            gcn = GCN(512, 16, int(labels.max())+1).to(DEVICE)
            gcn.load_state_dict(replay["weights"])
            gcn.eval()
            with torch.no_grad():
                z = gcn(replay["normalized_graph"].to(DEVICE).to_dense(), replay["embedding"].to(DEVICE)).cpu().numpy()
            stored = np.load(folder / "stable_logits.npy")
            assert np.isfinite(z).all() and np.allclose(z, stored, rtol=1e-6, atol=1e-6)
            assert np.array_equal(z.argmax(1), stored.argmax(1))
            assert np.count_nonzero(z[val].argmax(1) == labels[val]) == record["stable_val_correct"]
            assert float(np.mean(z[test].argmax(1) == labels[test]) * 100) == record["stable_acc"]
            with (folder / "val_history.csv").open(newline="", encoding="utf-8") as file:
                scores = list(csv.DictReader(file))
            chosen = max(scores, key=lambda row: (int(row["val_correct"]), -float(row["val_loss"])))
            assert len(scores) == 200 and int(chosen["epoch"]) == record["stable_epoch"]
            row = {key: record[key] for key in ("condition", "budget", "seed", "atgd_acc", "stable_acc",
                                                "stable_epoch", "stable_val_correct", "test_count", "edge_flips")}
            row["atgd_minus_stable_pp"] = row["atgd_acc"] - row["stable_acc"]
            row["stable_replay_max_logit_error"] = float(np.max(np.abs(z-stored)))
            group.append(row)
        summary = {"condition": condition, "budget": CONDITIONS[condition]["budget"], "n": len(group)}
        for key in ("atgd_acc", "stable_acc", "atgd_minus_stable_pp"):
            values = [row[key] for row in group]
            summary[f"{key}_mean"] = statistics.mean(values)
            summary[f"{key}_sample_sd"] = statistics.stdev(values)
        summary["atgd_seed_wins"] = sum(row["atgd_minus_stable_pp"] > 0 for row in group)
        rows.extend(group)
        summaries.append(summary)
    for name, records in [("per_seed.csv", rows), ("summary.csv", summaries)]:
        with (HERE / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(summaries, indent=2), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    global DATASET, CONDITIONS, HERE, ATGD
    parser.add_argument("--dataset", choices=["cora", "citeseer"], required=True)
    args = parser.parse_args()
    DATASET = args.dataset
    HERE = SOURCE / DATASET
    HERE.mkdir(exist_ok=True)
    ATGD = ROOT / "research" / "runs" / DATASET
    CONDITIONS = json.loads((SOURCE / "settings.json").read_text())[DATASET]
    torch.set_num_threads(4)
    if args.verify_only:
        summarize()
        return
    write_json(HERE / "protocol.json", {
        "upstream_commit": "b3c5a37cda042600dfe611b0f6f9c29cfec701e8",
        "upstream_sha256": {p.name: sha(p) for p in sorted((SOURCE / "upstream").glob("*")) if p.is_file()},
        "seeds": SEEDS, "conditions": CONDITIONS, "torch": str(torch.__version__),
        "device": (torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"), "downstream_epochs": 200, "dgi_max_epochs": 10000,
        "selection": "upstream label-free contrastive loss early stopping, downstream val accuracy then val loss",
    })
    for condition in CONDITIONS:
        for seed in SEEDS:
            run(seed, condition)
    summarize()

if __name__ == "__main__":
    main()
