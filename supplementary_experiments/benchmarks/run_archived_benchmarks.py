"""Retest locked ATGD refinement on held-out splits and archived PR-BCD inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "atgd_validation_refinement"))
from run_replication import native_predict, refined_predict, rt, stable_predict
from run_refinement import BASE, DATASETS, inputs, read_csv, sha, tensor, write_csv
from statistics import mean, stdev

PREVIOUS = HERE.parent / "atgd_validation_refinement"
ORIGINAL_SEEDS = (1, 2, 3)
HELDOUT_SEEDS = (201, 202, 203)
PRBCD = ("prbcd5", "prbcd15", "prbcd25")


def locked_settings():
    heads = json.loads((PREVIOUS / "selection.json").read_text(encoding="utf-8"))["settings"]
    correction = json.loads((PREVIOUS / "label_diffusion" / "selection.json").read_text(encoding="utf-8"))["settings"]
    return heads, correction


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def benchmark_splits(dataset, seed):
    folders = [BASE / dataset / f"seed{s}" / "meta25" / "learned" for s in ORIGINAL_SEEDS]
    archived = []
    for folder in folders:
        with np.load(folder / "split.npz") as f:
            archive = {key: f[key].copy() for key in f.files}
        archived.append(archive)
    y = archived[0]["labels"].astype("int64")
    assert all(np.array_equal(row["labels"], y) for row in archived)
    common = set(archived[0]["test"])
    for row in archived[1:]:
        common.intersection_update(row["test"])
    test = np.array(sorted(common), dtype="int64")
    pool = np.setdiff1d(np.arange(len(y)), test)
    train_val, _ = train_test_split(pool, train_size=len(archived[0]["train"]) + len(archived[0]["val"]),
                                    random_state=seed, stratify=y[pool])
    train, val = train_test_split(train_val, train_size=len(archived[0]["train"]),
                                  random_state=seed, stratify=y[train_val])
    for row in archived:
        assert not np.intersect1d(test, np.concatenate((row["train"], row["val"]))).size
        assert not np.array_equal(np.sort(train), np.sort(row["train"]))
    assert len(np.unique(np.concatenate((train, val, test)))) == len(train) + len(val) + len(test)
    return {"labels": y, "train": train, "val": val, "test": test}


def heldout_train(destination):
    heads, correction = locked_settings()
    rt.enable_fast()
    for dataset in DATASETS:
        raw, _, features, _, old_hashes = inputs(dataset, "meta25", 1)
        config = json.loads((HERE.parent / "stable_matched"/dataset / "protocol.json").read_text(
            encoding="utf-8"))["conditions"]["meta25"]
        for seed in HELDOUT_SEEDS:
            folder = destination / dataset / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            split = benchmark_splits(dataset, seed)
            locks = {key: array_sha(split[key]) for key in split}
            existing = folder / "manifest.json"
            if existing.exists():
                assert json.loads(existing.read_text(encoding="utf-8"))["split_hashes"] == locks
                continue
            native, structure = native_predict(raw, features, split, dataset, seed, folder)
            refined, selected_epoch = refined_predict(raw, features, structure, split, seed, heads[dataset], correction[dataset])
            stable, stable_epoch = stable_predict(raw, features, split, seed, config, folder)
            np.savez_compressed(folder / "split.npz", **split)
            np.savez_compressed(folder / "predictions.npz", native=native, stable=stable, refined=refined)
            rt.dump(existing, {"seed":seed, "selected_epoch":selected_epoch, "stable_epoch":stable_epoch,
                    "split_hashes":locks, "graph_hash":old_hashes["graph"], "feature_hash":old_hashes["features"],
                    "prediction_sha":sha(folder/"predictions.npz")})
            print(dataset, seed, len(split["test"]), "fit complete", flush=True)


def prbcd_train(destination):
    heads, correction = locked_settings()
    for dataset in DATASETS:
        for condition in PRBCD:
            for seed in ORIGINAL_SEEDS:
                archive = BASE / dataset / f"seed{seed}"
                run = archive / condition / "learned"
                graph = sp.load_npz(archive / condition / "adj.npz").toarray()
                features = sp.load_npz(archive / "features.npz").toarray()
                with np.load(run / "split.npz") as f:
                    split = {key: f[key].copy() for key in f.files}
                bundle = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
                assert np.array_equal(graph, bundle["A"].to_dense().numpy())
                structure = bundle["S"].to_dense().numpy()
                folder = destination / dataset / condition / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                existing = folder / "manifest.json"
                if existing.exists():
                    assert json.loads(existing.read_text(encoding="utf-8"))["graph_hash"] == sha(archive / condition / "adj.npz")
                    continue
                refined, epoch = refined_predict(tensor(graph), tensor(features), tensor(structure),
                                                 split, seed, heads[dataset], correction[dataset])
                predictions = {"refined": refined}
                for method, filename in (("native","logits.npy"),("gcn","GCN_logits.npy"),("jaccard","Jaccard_logits.npy")):
                    path = run / filename
                    if not path.is_file():
                        path = archive / condition / "controls" / filename
                    predictions[method] = np.load(path).argmax(1)
                np.savez_compressed(folder / "split.npz", **split)
                np.savez_compressed(folder / "predictions.npz", **predictions)
                rt.dump(existing, {"seed":seed, "epoch":epoch, "graph_hash":sha(archive/condition/"adj.npz"),
                                   "feature_hash":sha(archive/"features.npz"),
                                   "split_hashes":{key: array_sha(split[key]) for key in split},
                                   "prediction_sha":sha(folder/"predictions.npz")})
                print(dataset, condition, seed, "fit complete", flush=True)


def assess(destination, mode):
    rows = []
    for dataset in DATASETS:
        conditions = ("meta25",) if mode == "heldout" else PRBCD
        for condition in conditions:
            seeds = HELDOUT_SEEDS if mode == "heldout" else ORIGINAL_SEEDS
            for seed in seeds:
                folder = (destination/dataset/str(seed) if mode == "heldout"
                          else destination/dataset/condition/str(seed))
                locks = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
                assert sha(folder/"predictions.npz") == locks["prediction_sha"]
                with np.load(folder / "split.npz") as f:
                    split = {key: f[key].copy() for key in f.files}
                assert {key: array_sha(split[key]) for key in split} == locks["split_hashes"]
                test = split["test"]
                row = dict(dataset=dataset, condition=condition, seed=seed, test_nodes=len(test))
                with np.load(folder / "predictions.npz") as f:
                    for method in f.files:
                        row[method] = 100 * float(np.mean(f[method][test] == split["labels"][test]))
                row["gain_native"] = row["refined"] - row["native"]
                baseline = "stable" if mode == "heldout" else "jaccard"
                row["gain_baseline"] = row["refined"] - row[baseline]
                rows.append(row)
    write_csv(destination/"per_seed.csv",rows)
    summary=[]
    for dataset in DATASETS:
        for condition in dict.fromkeys(row["condition"] for row in rows):
            group = [row for row in rows if (row["dataset"], row["condition"]) == (dataset, condition)]
            rec = dict(dataset=dataset, condition=condition, n=len(group), test_nodes=group[0]["test_nodes"])
            for key in group[0]:
                if key not in ("dataset","condition","seed","test_nodes"):
                    numbers = [row[key] for row in group]
                    rec[key], rec[key+"_sd"] = mean(numbers), stdev(numbers)
            summary.append(rec)
    write_csv(destination/"summary.csv",summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("heldout","prbcd"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    destination = HERE / args.mode
    destination.mkdir(exist_ok=True)
    head, correction = locked_settings()
    rt.dump(destination/"protocol.json", {"mode":args.mode, "refinement":head, "correction":correction,
             "configuration_hashes":[sha(PREVIOUS/"selection.json"),sha(PREVIOUS/"label_diffusion"/"selection.json")],
             "conditions":["meta25"] if args.mode=="heldout" else PRBCD,
             "seeds":HELDOUT_SEEDS if args.mode=="heldout" else ORIGINAL_SEEDS})
    if args.mode=="heldout":
        heldout_train(destination)
    else:
        prbcd_train(destination)
    assess(destination,args.mode)
