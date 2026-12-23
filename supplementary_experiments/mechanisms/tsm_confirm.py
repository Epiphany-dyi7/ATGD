"""Confirm the exploratory hybrid TSM recipe on separate budgets and freshly trained predictors."""
import contextlib
from pathlib import Path
from statistics import mean, stdev
import sys

HERE=Path(__file__).resolve().parent
from tsm import score_inputs, fit_scores, tensors, interventions, signed_r
from tsm import rt, torch, np, rankdata, measure, write_rows, FrozenNative
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

OUT=HERE/"tsm_confirm"
DATA=("cora","citeseer")
RATES=(10,20)
SEEDS=(591,592,593)
TRAIN_EDGES=900
TEST_EDGES=500


def fresh_split(dataset, seed, old):
    d0=old[0]
    test=np.array(sorted(set.intersection(*(set(d.idx_test) for d in old))))
    pool=np.setdiff1d(np.arange(len(d0.labels)),test)
    trv,_=train_test_split(pool,train_size=len(d0.idx_train)+len(d0.idx_val),
                            random_state=seed,stratify=d0.labels[pool])
    train,val=train_test_split(trv,train_size=len(d0.idx_train),random_state=seed,stratify=d0.labels[trv])
    assert len(np.unique(np.r_[train,val,test])) == len(train)+len(val)+len(test)
    return train,val,test


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    rt.enable_fast()
    paths={(d,r):rt.BASE/"data"/f"{d}_meta_adj_{r/100}.npz" for d in DATA for r in RATES}
    rt.dump(OUT/"locked.json",dict(hypothesis="Hybrid ranking refit of TSM edge scorer, selected for confirmation after exploratory results",
        treatment="equal rank mixture of absolute training NLL change and label-free probability displacement",
        inputs="unchanged native TSM feature inputs and frozen node transform",
        outcomes="Spearman and top-10% overlap on 500 disjoint edges; change in mean NLL on held-out test nodes",
        untouched="10% and 20% archives not used in the exploratory probe; fresh train and validation splits",
        seeds=SEEDS,rates=RATES,fit_edges=TRAIN_EDGES,test_edges=TEST_EDGES,
        baselines=["original TSM","negative log minimum degree"],fixed_mlp_epochs=160,
        graph_hashes={f"{d}-{r}":rt.sha(p) for (d,r),p in paths.items()},script_sha=rt.sha(__file__)))
    rows=[]
    for d in DATA:
        old=[rt.load_data(d,s) for s in (1,2,3)]
        for rate in RATES:
            A,x,y=rt.dense_data(old[0],sp.load_npz(paths[d,rate]))
            edges=torch.triu(A!=0,diagonal=1).nonzero().cpu().numpy()
            for s in SEEDS:
                fit,val,test=fresh_split(d,s,old)
                rt.seed(s)
                masked=torch.zeros_like(y)
                for idx in (fit,val):masked[idx]=y[idx]
                args=rt.args_for(d,s,50,"learned")
                victim=rt.M.ATGD(None,args,rt.TORCH_DEVICE,x.shape[1])
                with (OUT/f"{d}-{rate}-{s}.log").open("w",encoding="utf-8") as log,contextlib.redirect_stdout(log):
                    victim.fit(x,A,masked,fit,val)
                z,alpha,W,B=rt.native_predict(victim,x)
                frozen=FrozenNative(victim,alpha,B).eval()
                items=tensors(frozen,x,B,A)
                assert float((items[4]-z).abs().max()) < 2e-5
                pick=np.random.default_rng(51100+s+100*rate).choice(len(edges),TRAIN_EDGES+TEST_EDGES,replace=False)
                pairs=edges[pick]
                assert len({tuple(a) for a in pairs})==len(pairs)
                start,end=pairs[:TRAIN_EDGES],pairs[TRAIN_EDGES:]
                features=score_inputs(victim,x,pairs)
                truth1,shift=interventions(frozen,x,y,fit,start,items,True)
                fit_target=(rankdata(np.abs(truth1))+rankdata(shift))/(2*TRAIN_EDGES)
                # This model sees only training deletion labels, never validation or test deletion labels.
                hybrid=fit_scores(victim.tsm.edge_scorer,features,fit_target,6630+s)[-TEST_EDGES:]
                u,v=end.T
                degree=A.sum(1).cpu().numpy()
                comp={
                    "native":(.5*(W[u,v]+W[v,u])).detach().cpu().numpy(),
                    "degree":-np.log1p(np.minimum(degree[u],degree[v])),
                    "hybrid_refit":hybrid}
                # Save locked predictions and training IDs before computing held-out labels.
                np.savez_compressed(OUT/f"{d}-{rate}-{s}-prediction.npz",training_pairs=start,evaluation_pairs=end,
                                    train=fit,val=val,test=test,**comp)
                delta,_=interventions(frozen,x,y,test,end,items)
                np.save(OUT/f"{d}-{rate}-{s}-signed_delta.npy",delta)
                for name,scores in comp.items():
                    rho,top=measure(scores,np.abs(delta))
                    rows.append(dict(dataset=d,budget=rate,seed=s,scorer=name,rho=rho,top10=top,signed_rho=signed_r(scores,delta)))
                write_rows(OUT/"per_seed.csv",rows)
                print("CONFIRM",d,rate,s,flush=True)
    summary=[]
    for key in dict.fromkeys((r["dataset"],r["budget"],r["scorer"]) for r in rows):
        group=[r for r in rows if (r["dataset"],r["budget"],r["scorer"])==key]
        summary.append(dict(dataset=key[0],budget=key[1],scorer=key[2],n=len(group),rho=mean(q["rho"] for q in group),
                            rho_sd=stdev(q["rho"] for q in group),top10=mean(q["top10"] for q in group),
                            signed_rho=mean(q["signed_rho"] for q in group)))
    write_rows(OUT/"summary.csv",summary)
    print("CONFIRM complete",flush=True)

if __name__=="__main__":main()
