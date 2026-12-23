"""Repeat 25% matched benchmark with new model seeds and unchanged data splits."""
from __future__ import annotations

import contextlib
from functools import partial
import json
import logging
import random
import sys

from run_refinement import (
    HERE, ROOT, DEVICE, GRID, tensor, inputs, prepare, fit, read_csv, write_csv, mean,
    stdev, np, torch, F, sp, sha
)
from run_label_diffusion import propagation_matrices, corrected_and_smoothed

sys.path.insert(0, str(ROOT / "research"))
import runtime as rt
sys.path.insert(0, str(HERE.parent / "stable_matched" / "upstream"))
from model import GCN
from robcon import get_contrastive_emb
from utils import adj_new_norm, get_reliable_neighbors, preprocess_adj

DEST = HERE / "replication"
CONDITION = "meta25"
DATASETS = ("cora", "citeseer")
SEED_PAIRS = ((1, 101), (2, 102), (3, 103))


def stable_predict(adj, features, split, seed, config, folder):
    rt.seed(seed)
    adj = sp.csr_matrix(adj.cpu().numpy())
    cpu_features = sp.csr_matrix(features.cpu().numpy())
    logger = logging.Logger(f"stable-{folder.name}")
    handler = logging.FileHandler(folder / "stable_contrastive.log", mode="w")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        initial = preprocess_adj(cpu_features, adj, logger, threshold=config["jt"])
        embeddings, _ = get_contrastive_emb(
            logger, initial, features.cpu().unsqueeze(0), adj_delete=adj-initial, lr=.001,
            weight_decay=0, nb_epochs=10000, beta=config["beta"],
        )
        embeddings = embeddings.squeeze(0)
        weighted = preprocess_adj(sp.csr_matrix(embeddings.cpu().numpy()), adj, logger,
                                  jaccard=False, threshold=config["cos"])
    finally:
        handler.close()
    graph = tensor(weighted.toarray())
    get_reliable_neighbors(graph, embeddings, k=config["k"], degree_threshold=1)
    graph = adj_new_norm(graph, config["alpha"])
    train, val, y_train, y_val = (tensor(x, torch.long) for x in (
        split["train"], split["val"], split["labels"][split["train"]], split["labels"][split["val"]]))
    model = GCN(512, 16, int(y_train.max())+1).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=5e-4)
    best = (-1, float("-inf"))
    for epoch in range(1,201):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(graph, embeddings)[train], y_train)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            scores = model(graph, embeddings)[val]
            key = (int((scores.argmax(1) == y_val).sum()), -float(F.cross_entropy(scores,y_val)))
        if key > best:
            best = key
            best_epoch = epoch
            weights = {key: param.detach().clone() for key,param in model.state_dict().items()}
    model.load_state_dict(weights)
    with torch.no_grad():
        logits = model(graph, embeddings)
    assert int((logits[val].argmax(1) == y_val).sum()) == best[0]
    return logits.argmax(1).cpu().numpy(), best_epoch


def native_predict(adj, features, split, dataset, seed, folder):
    rt.seed(seed)
    args = rt.args_for(dataset, seed, 50, "learned")
    victim = rt.M.ATGD(None, args, DEVICE, features.shape[1])
    masked = np.zeros_like(split["labels"])
    for key in ("train","val"):
        idx = split[key]
        masked[idx] = split["labels"][idx]
    y = tensor(masked, torch.long)
    train, val = (tensor(split[key],torch.long) for key in ("train","val"))
    with (folder / "native_train.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        victim.fit(features, adj, y, train, val)
    logits, _, _, _ = rt.native_predict(victim, features)
    return logits.argmax(1).cpu().numpy(), victim.estimator.estimated_adj.detach().clone()


def refined_predict(adj, features, learned, split, seed, head, correction):
    refinements, observed, original = prepare(adj, learned, features)
    scores, _, _, epoch, _ = fit(refinements[head], observed, original, split, seed, GRID[head][-1])
    if correction == "head-0-0":
        return scores.argmax(1), epoch
    method, c, s = correction.split("-")
    torch.manual_seed(103)
    graph = propagation_matrices(adj, learned, features)[method]
    labels = F.one_hot(tensor(split["labels"][split["train"]], torch.long), scores.shape[1]).float()
    probs = torch.softmax(tensor(scores),dim=1)
    corrected = corrected_and_smoothed(probs, graph, tensor(split["train"], torch.long), labels,
                                       float(c), float(s))
    return corrected.argmax(1).cpu().numpy(), epoch


def train():
    rt.enable_fast()
    DEST.mkdir(exist_ok=True)
    head_lock = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))["settings"]
    diffusion_lock = json.loads((HERE / "label_diffusion" / "selection.json").read_text(encoding="utf-8"))["settings"]
    proto = dict(condition=CONDITION, seeds=SEED_PAIRS, same_archived_splits=True,
                 head=head_lock, diffusion=diffusion_lock,
                 stable_configs={d:json.loads((HERE.parent/"stable_matched"/d/"protocol.json").read_text())["conditions"][CONDITION] for d in DATASETS})
    rt.dump(DEST / "protocol.json", proto)
    for dataset in DATASETS:
        for split_seed, model_seed in SEED_PAIRS:
            adj, _, features, split, hashes = inputs(dataset, CONDITION, split_seed)
            folder=DEST / dataset / str(model_seed)
            folder.mkdir(parents=True,exist_ok=True)
            if (folder / "train_manifest.json").exists():
                report = json.loads((folder / "train_manifest.json").read_text(encoding="utf-8"))
                assert report["input_hashes"] == hashes
                continue
            native, structure = native_predict(adj, features, split, dataset, model_seed, folder)
            candidate, candidate_epoch = refined_predict(adj, features, structure, split, model_seed,
                                                          head_lock[dataset], diffusion_lock[dataset])
            stable, stable_epoch = stable_predict(adj, features, split, model_seed, proto["stable_configs"][dataset], folder)
            np.savez(folder/"labels_predicted.npz",native=native,stable=stable,refined=candidate)
            rt.dump(folder/"train_manifest.json",dict(split_seed=split_seed, model_seed=model_seed,
                    input_hashes=hashes, prediction_sha256=sha(folder/"labels_predicted.npz"),
                    candidate_epoch=candidate_epoch, stable_epoch=stable_epoch))
            print(dataset, "fit complete", model_seed, flush=True)


def evaluate():
    rows = []
    for dataset in DATASETS:
        for split_seed, model_seed in SEED_PAIRS:
            folder = DEST / dataset / str(model_seed)
            _, _, _, split, hashes = inputs(dataset, CONDITION, split_seed)
            document = json.loads((folder/"train_manifest.json").read_text(encoding="utf-8"))
            assert hashes == document["input_hashes"] and sha(folder/"labels_predicted.npz") == document["prediction_sha256"]
            test = split["test"]
            row = dict(dataset=dataset, split_seed=split_seed, model_seed=model_seed)
            with np.load(folder/"labels_predicted.npz") as predictions:
                for method in ("native","stable","refined"):
                    row[method] = 100 * float(np.mean(predictions[method][test] == split["labels"][test]))
            row["delta_stable"] = row["refined"]-row["stable"]
            row["delta_native"] = row["refined"]-row["native"]
            rows.append(row)
    write_csv(DEST/"per_seed.csv",rows)
    summary=[]
    for dataset in DATASETS:
        group=[r for r in rows if r["dataset"]==dataset]
        record=dict(dataset=dataset,n=len(group))
        for key in ("native","stable","refined","delta_stable","delta_native"):
            data=[r[key] for r in group]
            record[key],record[key+"_sd"]=mean(data),stdev(data)
        summary.append(record)
    write_csv(DEST/"summary.csv",summary)


if __name__=="__main__":
    torch.set_num_threads(4)
    if "--evaluate" in sys.argv:
        evaluate()
    else:
        train()
