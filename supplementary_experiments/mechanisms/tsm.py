"""Direct supervision of the native TSM score; exact deletion with disjoint edges and label sets."""
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/"robustness_checks"),str(HERE.parent/"benchmarks")]
from score import edge_map
from run_edge_score import rt, FrozenNative, sparse_parts, normalized_sparse, measure, write_rows
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import rankdata, spearmanr

OUT=HERE/"tsm"
DATA=("cora","citeseer")
SEEDS=(1,2,3)
BUDGETS=("meta15","meta25")
SIZES=(900,300,500)
CANDIDATES=("refit_loss","refit_hybrid","degree_skip_75","degree_skip_50")
STEPS=160


def tensors(model,x,clean,A):
    e,w=sparse_parts(A)
    inv=clean.diag().rsqrt()
    raw=(inv[:,None]*clean*inv[None,:]).detach()
    raw.fill_diagonal_(0)
    p,v=sparse_parts(raw)
    with torch.no_grad():
        z=model(x,e,w,normalized_sparse(p,v,len(x)))
    return e,w,p,v,z,(edge_map(e,len(x)),edge_map(p,len(x)))


@torch.no_grad()
def interventions(model,x,y,nodes,pairs,items,want_shift=False):
    il,iv,pl,pv,z,maps=items
    ix=torch.as_tensor(nodes,device=x.device)
    baseline=-z[ix,y[ix]].double().mean()
    probs=z.exp() if want_shift else None
    results=[]
    shifts=[]
    for u,v in pairs:
        key=int(u)*len(x)+int(v)
        vv=iv.clone()
        pp=pv.clone()
        vv[maps[0].get(key,[])]=0
        pp[maps[1].get(key,[])]=0
        counter=model(x,il,vv,normalized_sparse(pl,pp,len(x)))
        results.append(-counter[ix,y[ix]].double().mean()-baseline)
        if want_shift:
            shifts.append((counter.exp()-probs).abs().sum(1).mean()*.5)
    loss=torch.stack(results).cpu().numpy()
    shift=torch.stack(shifts).cpu().numpy() if want_shift else None
    return loss,shift


def choose_pairs(A, old, d, s, budget):
    sel=torch.triu(A!=0,diagonal=1).nonzero().cpu().numpy()
    blocked=set()
    if budget=="meta15":
        old_csv=old/"score_validation"/"per_edge.csv"
        rows=np.genfromtxt(old_csv,delimiter=",",names=True,encoding="utf-8-sig")
        blocked |= set(zip(rows["i"].astype(int),rows["j"].astype(int)))
        prior=[HERE.parent/"benchmarks"/"edge_score"/f"{d}-{s}.npz",
               HERE.parent/"robustness_checks"/"score"/f"{d}-{s}.npz"]
        for path in prior:
            if not path.exists():continue
            with np.load(path) as f:
                for key in ("pairs","calibration_pairs","evaluation_pairs"):
                    if key in f:
                        blocked |= set(map(tuple,f[key]))
    subset=np.array([p for p in sel if tuple(p) not in blocked],dtype=int)
    assert len(subset)>=sum(SIZES),(d,s,budget,len(subset))
    choice=np.random.default_rng(43800+s+100*int(budget[4:])).choice(len(subset),sum(SIZES),replace=False)
    return subset[choice]


@torch.no_grad()
def score_inputs(victim,x,pairs):
    module=victim.tsm.eval()
    S=victim.estimator.estimated_adj
    topo,(i,j)=module.compute_topological_features(x,S)
    topo=((topo-topo.mean(0))/(topo.std(0)+1e-8)).to(x.device)
    lookup={(a,b):k for k,(a,b) in enumerate(zip(i,j))}
    keys=[(a,b) for a,b in pairs]
    ix=[lookup.get(key,-1) for key in keys]
    jx=[lookup.get((b,a),-1) for a,b in keys]
    valid=np.array(ix)>=0
    valid_rev=np.array(jx)>=0
    assert np.logical_and(valid,valid_rev).all(), "Probe needs both directed scores on each observed edge"
    l,r=torch.as_tensor(pairs.T,device=x.device)
    H=module.node_transform(x)
    # Same feature inputs as the deployed TSM and same direction symmetrization.
    return torch.stack([torch.cat([H[l],H[r],topo[ix]],dim=1),
                        torch.cat([H[r],H[l],topo[jx]],dim=1)],dim=1).detach().reshape(len(pairs)*2,-1)


def fit_scores(module, features, target, seed):
    torch.manual_seed(seed)
    m=deepcopy(module).to(features.device)
    # Freeze preprocessing and the node transform; refit the TSM edge MLP itself.
    optim=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.02)
    y=torch.as_tensor(target,dtype=features.dtype,device=features.device)
    m.train()
    for _ in range(STEPS):
        optim.zero_grad()
        score=m(features[:len(y)*2]).reshape(-1,2).sigmoid().mean(dim=1)
        loss=F.smooth_l1_loss(score,y,beta=.24)
        loss.backward()
        optim.step()
    m.eval()
    with torch.no_grad():
        return m(features).reshape(-1,2).sigmoid().mean(dim=1).cpu().numpy()


def signed_r(pred,target):
    rho=spearmanr(pred,target).statistic
    return float(rho) if np.isfinite(rho) else 0.


def main():
    OUT.mkdir(exist_ok=False)
    rt.enable_fast()
    torch.set_num_threads(3)
    rt.dump(OUT/"plan.json",dict(datasets=DATA,budgets=BUDGETS,seeds=SEEDS,partition=SIZES,epochs=STEPS,
       target="absolute change in mean NLL after deleting both directions from both channels, frozen native predictor",
       reference="Train edges and train labels only for fitting the edge MLP; label-free predictive shifts may supply auxiliary targets",
       selection="One setting by mean validation Spearman across both datasets and both budgets; selected and sealed before test measurement",
       tests="New edges disjoint from previous meta15 probes, and test rather than training/validation node labels",
       variants=list(CANDIDATES),script_sha=rt.sha(__file__)))
    groups=[(d,b,s) for d in DATA for b in BUDGETS for s in SEEDS]
    val_rows=[]
    n,m,l=SIZES
    for d,b,s in groups:
        ds=rt.load_data(d,s)
        path=rt.ROOT/"runs"/d/f"seed{s}"/b/"learned"
        victim,_=rt.load_bundle(path/"model.pt",ds)
        _,x,y=rt.dense_data(ds)
        z,alpha,w,B=rt.native_predict(victim,x)
        model=FrozenNative(victim,alpha,B).eval()
        A=victim.estimator.adj_original
        items=tensors(model,x,B,A)
        assert float((items[4]-z).abs().max())<2e-5
        pairs=choose_pairs(A,path,d,s,b)
        f=score_inputs(victim,x,pairs)
        fit_labels,shift=interventions(model,x,y,ds.idx_train,pairs[:n],items,True)
        valid,_=interventions(model,x,y,ds.idx_val,pairs[n:n+m],items)
        r=rankdata(np.abs(fit_labels))/n
        h=.50*r+.50*rankdata(shift)/n
        original=.5*(w[pairs[:,0],pairs[:,1]]+w[pairs[:,1],pairs[:,0]])
        deg=A.sum(1).cpu().numpy()
        degree=-np.log1p(np.minimum(deg[pairs[:,0]],deg[pairs[:,1]]))
        degree_norm=rankdata(degree)/len(degree)
        results=dict(native=original.detach().cpu().numpy(),degree=degree,
            refit_loss=fit_scores(victim.tsm.edge_scorer, f, r, 6630+s),
            refit_hybrid=fit_scores(victim.tsm.edge_scorer, f, h, 6630+s))
        results["degree_skip_75"]=.75*degree_norm+.25*results["refit_hybrid"]
        results["degree_skip_50"]=.50*degree_norm+.50*results["refit_hybrid"]
        for name,value in results.items():
            rho,top=measure(value[n:n+m],np.abs(valid))
            val_rows.append(dict(dataset=d,condition=b,seed=s,scorer=name,rho=rho,top10=top))
        np.savez_compressed(OUT/f"{d}-{b}-{s}-development.npz",pairs=pairs,training_delta=fit_labels,validation_delta=valid,**results)
        print("TSM validation",d,b,s,flush=True)
    write_rows(OUT/"validation.csv",val_rows)
    rank={k:(mean(r["rho"] for r in val_rows if r["scorer"]==k),mean(r["top10"] for r in val_rows if r["scorer"]==k)) for k in CANDIDATES}
    selected=max(CANDIDATES,key=rank.get)
    rt.dump(OUT/"locked.json",dict(selected=selected,validation=rank,val_sha=rt.sha(OUT/"validation.csv")))
    rows=[]
    for d,b,s in groups:
        ds=rt.load_data(d,s)
        path=rt.ROOT/"runs"/d/f"seed{s}"/b/"learned"
        victim,_=rt.load_bundle(path/"model.pt",ds)
        _,x,y=rt.dense_data(ds)
        _,alpha,_,B=rt.native_predict(victim,x)
        model=FrozenNative(victim,alpha,B).eval()
        with np.load(OUT/f"{d}-{b}-{s}-development.npz") as f:
            pairs=f["pairs"][-l:]
            items=tensors(model,x,B,victim.estimator.adj_original)
            delta,_=interventions(model,x,y,ds.idx_test,pairs,items)
            names=["native","degree","refit_loss","refit_hybrid",selected]
            predictions={k:f[k][-l:] for k in dict.fromkeys(names)}
        np.savez_compressed(OUT/f"{d}-{b}-{s}-test.npz",pairs=pairs,signed_delta=delta,**predictions)
        for k,v in predictions.items():
            rho,top=measure(v,np.abs(delta))
            rows.append(dict(dataset=d,condition=b,seed=s,scorer=k,rho=rho,top10=top,signed=signed_r(v,delta)))
        write_rows(OUT/"per_seed.csv",rows)
        print("TSM evaluated",d,b,s,flush=True)
    summary=[]
    for d,b,k in dict.fromkeys((r["dataset"],r["condition"],r["scorer"]) for r in rows):
        group=[r for r in rows if (r["dataset"],r["condition"],r["scorer"])==(d,b,k)]
        summary.append(dict(dataset=d,condition=b,scorer=k,n=len(group),rho=mean(r["rho"] for r in group),
                            rho_sd=stdev(r["rho"] for r in group),top10=mean(r["top10"] for r in group),
                            signed_rho=mean(r["signed"] for r in group)))
    write_rows(OUT/"summary.csv",summary)
    print("TSM complete",selected,flush=True)

if __name__=="__main__":main()
