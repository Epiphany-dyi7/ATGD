"""Validation-only native ATGD loss/fusion refits, on archived fixed graphs."""
import csv
import contextlib
import gc
import inspect
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research"))
import runtime as rt
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from sklearn.model_selection import train_test_split

OUT = HERE / "native"
DATA = ("cora", "citeseer")
GRAPHS = ("meta5", "meta15", "meta25")
DEV = (1, 2)
EVAL = (431, 432, 433)
CANDIDATES = ((1., .01), (.25, .01), (.5, .03), (.1, .003), (1., .03), (.5, .003))
NATIVE = (1., .01)
EPOCHS = 50


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def install_loss():
    method = textwrap.dedent(inspect.getsource(rt.M.ATGD.train_adj))
    term = "loss_differential = loss_fro + loss_gcn"
    assert method.count(term) == 1
    namespace = {}
    exec(compile(method.replace(term, "loss_differential = self.args.recon_scale * loss_fro + loss_gcn")
                         .replace("(2 - edge_weights)", "((1 - edge_weights) if self.args.mapping == 'linear1' else torch.exp(-edge_weights) if self.args.mapping == 'exp' else (2 - edge_weights))"),
                 "<native-objectives>", "exec"), rt.M.__dict__, namespace)
    rt.M.ATGD.train_adj = namespace["train_adj"]


def data_parts(name, graph):
    d = rt.load_data(name, 1)
    archive = rt.BASE / "data"
    path = archive / f"{name}_meta_adj_{int(graph[4:])/100}.npz"
    return d, rt.dense_data(d, sp.load_npz(path)), rt.sha(path)


def indices(dataset, d, seed):
    if seed in DEV:
        ds = rt.load_data(dataset, seed)
        assert np.array_equal(d.labels, ds.labels)
        return {k: getattr(ds, "idx_" + k) for k in ("train", "val", "test")}
    # Fresh splits, with a common test pool disjoint from ALL three original train/val cohorts.
    old = [rt.load_data(dataset, v) for v in (1, 2, 3)]
    assert all(np.array_equal(d.labels, o.labels) for o in old)
    test = np.array(sorted(set.intersection(*(set(o.idx_test) for o in old))))
    pool = np.setdiff1d(np.arange(len(d.labels)), test)
    selected, _ = train_test_split(pool, train_size=len(d.idx_train)+len(d.idx_val),
                                   random_state=seed, stratify=d.labels[pool])
    train, val = train_test_split(selected, train_size=len(d.idx_train),
                                  random_state=seed, stratify=d.labels[selected])
    assert len(np.unique(np.r_[train, val, test])) == len(train) + len(val) + len(test)
    return dict(train=train, val=val, test=test)


def fit(dataset, arrays, split, seed, pair, role):
    A, x, y = arrays
    recon, regular = pair
    rt.seed(seed)
    ar = rt.args_for(dataset, seed, EPOCHS, "learned")
    ar.recon_scale = 0. if role == "no_recon" else recon
    ar.lambda_alpha = 0. if role == "no_adapt" else regular
    ar.mapping = role if role in ("linear1", "exp") else "linear2"
    model = rt.M.ATGD(None, ar, rt.TORCH_DEVICE, x.shape[1])
    if role.startswith("fixed") or role == "direct":
        model.model.alpha_net = rt.AlphaOverride("fixed_keepreg" if role.startswith("fixed") else "direct").to(rt.TORCH_DEVICE)
    if role == "fixed_no_adapt":
        ar.lambda_alpha = 0.
    # Train and validate with labels unavailable for every other node.
    visible = torch.zeros_like(y)
    for k in ("train", "val"):
        visible[split[k]] = y[split[k]]
    with (OUT/"fit.log").open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        model.fit(x, A, visible, split["train"], split["val"])
    z, alpha, W, ac = rt.native_predict(model, x)
    out = z.detach().cpu().numpy()
    assert np.isfinite(out).all()
    val = split["val"]
    val_accuracy = np.mean(out[val].argmax(1) == y[val].cpu().numpy())*100
    val_loss = float(F.nll_loss(z[val], y[val]))
    support = A != 0
    meta = dict(alpha=float(alpha), mean_w_input=float(W[support].mean()), mean_w_dense=float(W.mean()),
                pruned_saved=float((ac[support] <= 0).float().mean())*100,
                pruned_gate=float((W[support] <= .5 + .3*W.mean()).float().mean())*100)
    del z, W, ac, model
    gc.collect()
    return out, float(val_accuracy), val_loss, meta


def main():
    OUT.mkdir(exist_ok=False)
    rt.enable_fast()
    install_loss()
    datasets = {d:{g:data_parts(d,g) for g in GRAPHS} for d in DATA}
    rt.dump(OUT/"plan.json", dict(datasets=DATA, graphs=GRAPHS, dev_seeds=DEV, evaluation_seeds=EVAL,
        epochs=EPOCHS, candidates=CANDIDATES, standard=NATIVE,
        criterion="mean validation accuracy then validation loss across both datasets and all three budgets; one pair for all",
        eval_roles=["native","tuned","no_recon","no_adapt","linear1","exp","fixed","direct"],
        graphs_sha={d:{g:datasets[d][g][2] for g in GRAPHS} for d in DATA},
        runtime_sha=rt.sha(rt.ROOT/"runtime.py"), script_sha=rt.sha(__file__)))
    records = []
    for d in DATA:
        for g in GRAPHS:
            dataset, arrays, _ = datasets[d][g]
            for s in DEV:
                split = indices(d,dataset,s)
                for pair in CANDIDATES:
                    _, a, l, _ = fit(d,arrays,split,s,pair,"tuned")
                    records.append(dict(dataset=d,condition=g,seed=s,recon=pair[0],regular=pair[1],validation=a,val_loss=l))
                print("NATIVE development", d,g,s,flush=True)
    table(OUT/"validation.csv", records)
    def rank(pair):
        rs = [r for r in records if (r["recon"],r["regular"])==pair]
        return mean(r["validation"] for r in rs), -mean(r["val_loss"] for r in rs)
    chosen = max(CANDIDATES,key=rank)
    rt.dump(OUT/"locked.json",dict(pair=chosen,validation=rank(chosen),native=rank(NATIVE),
                                 validation_sha=rt.sha(OUT/"validation.csv")))
    print("NATIVE locked",chosen,flush=True)
    results = []
    for d in DATA:
        for g in GRAPHS:
            dataset, arrays, _ = datasets[d][g]
            for s in EVAL:
                split = indices(d,dataset,s)
                preds = {}
                for role in ("native","tuned","no_recon","no_adapt","linear1","exp","fixed","direct"):
                    pair = NATIVE if role=="native" else chosen
                    if role=="tuned" and pair==NATIVE:
                        logits,va,loss,meta=native
                    else:
                        logits,va,loss,meta=fit(d,arrays,split,s,pair,role)
                    if role=="native":
                        native=logits,va,loss,meta
                    preds[role]=logits.argmax(1)
                    i=split["test"]
                    results.append(dict(dataset=d,condition=g,seed=s,method=role,validation=va,val_loss=loss,
                                        accuracy=100*float(np.mean(preds[role][i]==dataset.labels[i])),**meta))
                np.savez_compressed(OUT/f"{d}-{g}-{s}.npz",**preds,**split,labels=dataset.labels)
                table(OUT/"per_seed.csv",results)
                print("NATIVE evaluated",d,g,s,flush=True)
    summary=[]
    for d,g,method in dict.fromkeys((r["dataset"],r["condition"],r["method"]) for r in results):
        rows=[r for r in results if (r["dataset"],r["condition"],r["method"])==(d,g,method)]
        values=[r["accuracy"] for r in rows]
        summary.append(dict(dataset=d,condition=g,method=method,n=len(rows),accuracy=mean(values),sd=stdev(values),
                            alpha=mean(r["alpha"] for r in rows),pruned_saved=mean(r["pruned_saved"] for r in rows)))
    table(OUT/"summary.csv",summary)
    print("NATIVE complete",flush=True)

if __name__=="__main__":
    main()
