"""Evaluate Correct-and-Smooth style postprocessing of the locked ATGD refinement."""
from itertools import product
import json

from run_refinement import (
    HERE, BASE, ROOT, DATASETS, CONDITIONS, SEEDS, DEVICE, tensor, inputs, torch, F, np,
    read_csv, write_csv, sha, mean, stdev,
)

# Compare the locked head alone with correction and smoothing candidates.
SETTINGS = [("head", 0.0, 0.0)]
SETTINGS += list(product(("learned", "cosine", "recovery"), (0.0, 0.55), (0.45, 0.80)))
STEPS = 12


@torch.no_grad()
def propagation_matrices(observed, learned, features):
    embedding, values, _ = torch.svd_lowrank(F.normalize(features, dim=1), q=128, niter=4)
    latent = F.normalize(embedding * values.sqrt(), dim=1)
    cosine = (latent @ latent.T).clamp_min(0)
    cosine.fill_diagonal_(0.0)
    structure = observed * (learned + learned.T) / 2
    weighted = structure * (0.10 + cosine).square()
    affinities, indices = (cosine * (1.0 - observed)).topk(8, dim=1)
    added = torch.zeros_like(observed).scatter_(1, indices, .18 * affinities.square())
    graphs = {"learned": structure, "cosine": weighted,
              "recovery": weighted + torch.maximum(added, added.T)}
    for key, graph in graphs.items():
        graph.fill_diagonal_(0.0)
        degree = graph.sum(1, keepdim=True)
        graphs[key] = (graph / degree.clamp_min(1e-8)).to_sparse_csr()
    return graphs


def corrected_and_smoothed(probabilities, graph, train, labels, correction, blend):
    if graph is None:
        return probabilities
    residual = torch.zeros_like(probabilities)
    residual[train] = labels - probabilities[train]
    if correction:
        propagated = residual
        for _ in range(STEPS):
            propagated = correction * (graph @ propagated)
            propagated[train] = residual[train]
        probabilities = probabilities + propagated
        probabilities = probabilities.clamp_min(1e-8)
        probabilities = probabilities / probabilities.sum(1, keepdim=True)
    clamped = probabilities.clone()
    clamped[train] = labels
    propagated = clamped
    for _ in range(STEPS):
        propagated = (1 - blend) * probabilities + blend * (graph @ propagated)
        propagated[train] = labels
    return propagated


@torch.no_grad()
def run():
    refinement_lock = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))
    root = HERE / "label_diffusion"
    root.mkdir(exist_ok=True)
    lockfile = root / "selection.json"
    if lockfile.exists():
        raise SystemExit("Label diffusion has already been evaluated")
    validation_rows = []
    predictions = {}
    for dataset in DATASETS:
        for condition in CONDITIONS:
            for seed in SEEDS:
                torch.manual_seed(103)
                raw, learned, features, split, hashes = inputs(dataset, condition, seed)
                setting = refinement_lock["settings"][dataset]
                original_score_path = HERE / "runs" / dataset / condition / str(seed) / setting / "predictions.npy"
                scores = tensor(np.load(original_score_path))
                probabilities = torch.softmax(scores, dim=1)
                train_idx = tensor(split["train"], torch.long)
                y_train = F.one_hot(tensor(split["labels"][split["train"]], torch.long), scores.shape[1]).float()
                val_indices = split["val"]
                y_val = split["labels"][val_indices]
                matrices = propagation_matrices(raw, learned, features)
                for graph, correction, smoothing in SETTINGS:
                    key = f"{graph}-{correction:g}-{smoothing:g}"
                    output = corrected_and_smoothed(
                        probabilities, matrices.get(graph), train_idx, y_train, correction, smoothing)
                    assert torch.isfinite(output).all()
                    estimate = output.argmax(1).cpu().numpy()
                    val_accuracy = float(100 * np.mean(estimate[val_indices] == y_val))
                    validation_rows.append(dict(dataset=dataset, condition=condition, seed=seed,
                                                setting=key, validation_accuracy=val_accuracy,
                                                input_hashes=json.dumps(hashes, sort_keys=True),
                                                base_predictions_sha256=sha(original_score_path)))
                    predictions[dataset,condition,seed,key] = estimate
                print(dataset, condition, seed, "validation scored", flush=True)
    write_csv(root / "validation.csv", validation_rows)
    selected = {}
    for dataset in DATASETS:
        keys = list(dict.fromkeys(row["setting"] for row in validation_rows if row["dataset"] == dataset))
        selected[dataset] = max(keys, key=lambda key:
            mean(r["validation_accuracy"] for r in validation_rows if r["dataset"] == dataset and r["setting"] == key))
    lock = dict(settings=selected, ranking="dataset-wide mean validation accuracy, ties favor earlier settings",
                base_selection_sha256=sha(HERE/"selection.json"), validation_sha256=sha(root/"validation.csv"))
    lockfile.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print("Locked label diffusion choices", selected, flush=True)

    base_results = read_csv(HERE / "per_seed.csv")
    rows = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            for seed in SEEDS:
                split_path = BASE/dataset/f"seed{seed}"/condition/"learned"/"split.npz"
                chosen = selected[dataset]
                output = predictions[dataset,condition,seed,chosen]
                np.save(root / f"{dataset}-{condition}-{seed}.npy",output)
                with np.load(split_path) as data:
                    test = data["test"]
                    y = data["labels"][test]
                ref = next(r for r in base_results if (r["dataset"],r["condition"],int(r["seed"])) == (dataset,condition,seed))
                acc = float(100*np.mean(output[test] == y))
                rows.append(dict(dataset=dataset,condition=condition,seed=seed,setting=chosen,
                                 baseline=float(ref["stable"]), native=float(ref["atgd"]),
                                 refined_head=float(ref["refined"]), label_diffusion=acc,
                                 delta_to_stable=acc-float(ref["stable"]),
                                 delta_to_native=acc-float(ref["atgd"])))
    write_csv(root / "per_seed.csv", rows)
    summary = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            group = [r for r in rows if (r["dataset"],r["condition"]) == (dataset,condition)]
            rec = dict(dataset=dataset,condition=condition,n=len(group),setting=selected[dataset])
            for key in ("native","baseline","refined_head","label_diffusion","delta_to_stable","delta_to_native"):
                values = [r[key] for r in group]
                rec[key] = mean(values)
                rec[key+"_sd"] = stdev(values)
            summary.append(rec)
    write_csv(root / "summary.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
