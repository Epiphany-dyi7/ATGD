"""Retrain the native ATGD architecture with synchronized validation checkpoints."""
import contextlib
import json
import sys

from run_refinement import (
    BASE, ROOT, HERE, DATASETS, CONDITIONS, SEEDS, DEVICE, tensor, inputs, torch, F, np,
    read_csv, write_csv, mean, stdev,
)

sys.path.insert(0, str(ROOT / "research"))
import runtime as rt

OUTPUT = HERE / "synchronized"
MAX_EPOCHS = 100


class SynchronizedATGD(rt.M.ATGD):
    def __init__(self, args, features, validation):
        super().__init__(None, args, DEVICE, features.shape[1])
        self.identity = torch.eye(len(features), device=DEVICE)
        self.best_checkpoint = None
        self.selection_key = (-1, float("-inf"))
        self.validation = validation

    def train_gcn(self, epoch, features, adj_estimated, adj_original, labels, idx_train, idx_val):
        super().train_gcn(epoch, features, adj_estimated, adj_original, labels, idx_train, idx_val)
        self.consider(epoch, features, adj_original, labels)

    @torch.no_grad()
    def consider(self, epoch, features, adj_original, labels):
        self.model.eval()
        self.tsm.eval()
        normalized, score = self.estimator.get_purified_adj(features)
        observed = self.estimator.normalize(adj_original)
        z, _ = self.model(features, normalized, observed, score)
        val = self.validation
        key = int((z[val].argmax(1) == labels[val]).sum()), -float(F.nll_loss(z[val], labels[val]))
        if key > self.selection_key:
            state = lambda module: {k: v.detach().clone() for k, v in module.state_dict().items()}
            self.selection_key = key
            self.best_checkpoint = dict(epoch=epoch+1, model=state(self.model), estimator=state(self.estimator),
                                        validation=z[val].clone(), normalized=normalized.clone(), score=score.clone())

    @torch.no_grad()
    def restore(self, features, adj):
        saved = self.best_checkpoint
        self.model.load_state_dict(saved["model"])
        self.estimator.load_state_dict(saved["estimator"])
        self.model.eval()
        self.tsm.eval()
        normalized, score = self.estimator.get_purified_adj(features)
        assert torch.equal(normalized, saved["normalized"]) and torch.equal(score, saved["score"])
        prediction, _ = self.model(features, normalized, self.estimator.normalize(adj), score)
        assert torch.equal(prediction[self.validation], saved["validation"])
        return prediction.cpu().numpy()


def train_all():
    rt.enable_fast()
    OUTPUT.mkdir(exist_ok=True)
    validation = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            for seed in SEEDS:
                adj, _, features, split, hashes = inputs(dataset, condition, seed)
                out = OUTPUT / dataset / condition / str(seed)
                out.mkdir(parents=True, exist_ok=True)
                row_path = out / "validation.json"
                if row_path.exists():
                    row = json.loads(row_path.read_text(encoding="utf-8"))
                    assert row["input_hashes"] == hashes
                    validation.append(row)
                    continue
                train, val = (tensor(split[key], torch.long) for key in ("train", "val"))
                visible_labels = np.zeros_like(split["labels"])
                visible_labels[split["train"]] = split["labels"][split["train"]]
                visible_labels[split["val"]] = split["labels"][split["val"]]
                labels = tensor(visible_labels, torch.long)
                rt.seed(seed)
                args = rt.args_for(dataset, seed, MAX_EPOCHS, "learned")
                victim = SynchronizedATGD(args, features, val)
                with (out / "train.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
                    victim.fit(features, adj, labels, train, val)
                z = victim.restore(features, adj)
                np.save(out / "predictions.npy", z)
                torch.save({key: victim.best_checkpoint[key] for key in
                            ("model", "estimator", "epoch", "score")}, out / "checkpoint.pt")
                row = {"dataset": dataset, "condition": condition, "seed": seed,
                       "epoch": victim.best_checkpoint["epoch"],
                       "validation_accuracy": victim.selection_key[0] / len(val) * 100,
                       "validation_loss": -victim.selection_key[1],
                       "input_hashes": hashes}
                rt.dump(row_path, row)
                validation.append(row)
                print(dataset, condition, seed, "synchronized checkpoint", row["epoch"], flush=True)
    write_csv(OUTPUT / "validation.csv", validation)


def evaluate():
    validation = read_csv(OUTPUT / "validation.csv")
    assert len(validation) == len(DATASETS) * len(CONDITIONS) * len(SEEDS)
    rows = []
    for dataset in DATASETS:
        stable = read_csv(HERE.parent / "stable_matched"/dataset / "per_seed.csv")
        for condition in CONDITIONS:
            for seed in SEEDS:
                out = OUTPUT / dataset / condition / str(seed)
                report = json.loads((out / "validation.json").read_text(encoding="utf-8"))
                split_path = BASE / dataset / f"seed{seed}" / condition / "learned" / "split.npz"
                z = np.load(out / "predictions.npy")
                with np.load(split_path) as saved:
                    y, val, test = (saved[k] for k in ("labels", "val", "test"))
                    val_accuracy = 100 * float(np.mean(z[val].argmax(1) == y[val]))
                    test_accuracy = 100 * float(np.mean(z[test].argmax(1) == y[test]))
                assert abs(report["validation_accuracy"] - val_accuracy) < 1e-9
                ref = next(row for row in stable if row["condition"] == condition and int(row["seed"]) == seed)
                rows.append(dict(dataset=dataset, condition=condition, seed=seed, epoch=report["epoch"],
                                 native=float(ref["atgd_acc"]), stable=float(ref["stable_acc"]),
                                 synchronized=test_accuracy))
    write_csv(OUTPUT / "per_seed.csv", rows)
    summary = []
    for dataset in DATASETS:
        for condition in CONDITIONS:
            group = [row for row in rows if (row["dataset"], row["condition"]) == (dataset, condition)]
            record = dict(dataset=dataset, condition=condition, n=len(group))
            for key in ("native", "stable", "synchronized"):
                values = [row[key] for row in group]
                record[key] = mean(values)
                record[key+"_sd"] = stdev(values)
            summary.append(record)
    write_csv(OUTPUT / "summary.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if "--evaluate" in sys.argv:
        evaluate()
    else:
        train_all()
