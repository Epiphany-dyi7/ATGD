"""Re-evaluate the previously locked purification/compensation defense on fixed graphs."""
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "benchmarks"), str(HERE.parent / "atgd_validation_refinement")]
import run_archived_benchmarks as bench
import run_archived_tdgia as td
import run_replication as ref
import numpy as np
import scipy.sparse as sp
import torch

OUT = HERE / "stress"
SEEDS = (1, 2, 3)
DATASETS = ("cora", "citeseer")

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def load_a(path):
    return td.tensor(sp.load_npz(path).toarray())

def classify(logits_path):
    return np.load(logits_path).argmax(1)

def acc(p, split):
    t = split["test"]
    return 100 * float(np.mean(p[t] == split["labels"][t]))

def main():
    torch.set_num_threads(3)
    ref.rt.enable_fast()
    OUT.mkdir(exist_ok=False)
    head, corr = bench.locked_settings()
    c = HERE.parent / "atgd_validation_refinement"
    ref.rt.dump(OUT / "plan.json", dict(
        seeds=SEEDS, head=head, correction=corr,
        method="Previously locked two-stage ATGD refinement; no new configuration selection",
        head_lock=ref.sha(c / "selection.json"), correction_lock=ref.sha(c / "label_diffusion" / "selection.json"),
        training="Re-train the locked head on the archived one-step poisoned input using its saved estimator structure",
        inference="Use one cached clean head and estimator on both fixed stress and matched transfer inputs",
        scope="Fixed graph re-evaluation; the perturbed inputs were constructed for the original defense only",
        script_sha=ref.sha(Path(__file__))))
    rows = []
    attack_baselines = read_csv(ROOT / "research" / "metaattack_baseline_compare" / "MetaAttack_baseline_comparison_summary.csv")
    for d in DATASETS:
        for s in SEEDS:
            clean, S, x, split, _ = td.inputs(d, "clean", s)
            source = td.BASE / d / f"seed{s}"
            checkpoint = c / "runs" / d / "clean" / str(s) / head[d] / "head.pt"
            m = td.DualChannelHead(x.shape[1], int(split["labels"][split["train"]].max())+1, td.GRID[head[d]][-1]).to(td.DEVICE)
            m.load_state_dict(torch.load(checkpoint, map_location=td.DEVICE, weights_only=True))
            m.eval()
            basis = td.training_basis(x)
            def predict_eval(graph):
                return td.infer(graph, S, x, basis, m, split, head[d], corr[d])
            with torch.no_grad():
                restore = predict_eval(clean)
                historical = read_csv(c / "label_diffusion" / "per_seed.csv")
                h = next(float(r["label_diffusion"]) for r in historical if (r["dataset"], r["condition"], int(r["seed"])) == (d, "clean", s))
                assert abs(acc(restore, split) - h) < 1e-9
                for budget in (5, 10):
                    p = source / f"adaptive_evasion{budget}"
                    attack, transfer = p / "adj.npz", p / "matched_transfer_adj.npz"
                    old_p, old_t = classify(p / "logits.npy"), classify(p / "matched_transfer_logits.npy")
                    new_p, new_t = predict_eval(load_a(attack)), predict_eval(load_a(transfer))
                    np.savez_compressed(OUT/f"{d}-{s}-fixed{budget}.npz", **split, original=old_p, original_transfer=old_t,
                                         locked=new_p, locked_transfer=new_t)
                    rows.append(dict(dataset=d, seed=s, condition=f"inference{budget}", original=acc(old_p,split),
                                     locked_ATGD=acc(new_p,split), original_transfer=acc(old_t,split),
                                     locked_transfer=acc(new_t,split), graph_sha=ref.sha(attack), transfer_sha=ref.sha(transfer)))
            p = ROOT / "research" / "metaattack_attempt" / f"{d}_seed{s}_rate50_full"
            poison = p / "meta_attack_adj.npz"
            a = load_a(poison)
            victim = p / "victim_retrain"
            bundle = torch.load(victim / "model.pt", map_location="cpu", weights_only=False)
            assert torch.equal(td.tensor(bundle["A"].to_dense()), a)
            with np.load(victim / "split.npz") as file:
                assert all(np.array_equal(split[k],file[k]) for k in split)
            cand, epoch = ref.refined_predict(a, x, td.tensor(bundle["S"].to_dense()), split, s, head[d], corr[d])
            base = classify(victim / "logits.npy")
            np.savez_compressed(OUT/f"{d}-{s}-poison5.npz", **split, original=base, locked=cand)
            rows.append(dict(dataset=d, seed=s, condition="training5", original=acc(base,split), locked_ATGD=acc(cand,split),
                             original_transfer="", locked_transfer="", graph_sha=ref.sha(poison), transfer_sha=""))
            td.write_csv(OUT / "per_seed.csv", rows)
            print("STRESS", d, s, "training validation-selected epoch", epoch, flush=True)
    summary = []
    for d, g in dict.fromkeys((r["dataset"], r["condition"]) for r in rows):
        group = [r for r in rows if (r["dataset"], r["condition"]) == (d,g)]
        for key in ("original","locked_ATGD","original_transfer","locked_transfer"):
            if group[0][key]=="":
                continue
            vals = [r[key] for r in group]
            summary.append(dict(dataset=d, condition=g, comparison=key, n=len(vals), accuracy=mean(vals), sample_sd=stdev(vals),
                delta_original="", wins_over_original=""))
        gain=[r["locked_ATGD"]-r["original"] for r in group]
        summary[-(2 if g=="training5" else 4)+1].update(delta_original=mean(gain), wins_over_original=sum(v>0 for v in gain))
    td.write_csv(OUT/"summary.csv",summary)
    if len(attack_baselines) != 10:
        raise ValueError("Unexpected archived baseline table length")
    print("STRESS complete",len(rows),flush=True)

if __name__ == "__main__":
    main()
