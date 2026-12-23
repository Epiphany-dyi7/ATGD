"""Revalidate the edge scorer against fresh disjoint intervention edges."""
import json
from pathlib import Path
from statistics import mean, stdev
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"benchmarks"))
from run_edge_score import (rt, FrozenNative, normalized_sparse, sparse_parts, predictors, measure, write_rows)
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor

DEST=HERE/"score"
SIZES=(560,240,450)
CANDIDATES=("ridge_log","mlp_log","extra_trees","first_order","blend")
SEEDS=(1,2,3)


@torch.no_grad()
def target(model,x,y,nodes,pairs,lookup,il,iv,pl,pv):
    idx=torch.as_tensor(nodes,device=x.device)
    ref=model(x,il,iv,normalized_sparse(pl,pv,len(x)))
    loss=lambda p: (-p[idx,y[idx]]).double().mean()
    base=loss(ref)
    outputs=[]
    for u,v in pairs:
        iv2=iv.clone()
        pv2=pv.clone()
        key=int(u)*len(x)+int(v)
        for k in lookup[0].get(key,()):iv2[k]=0
        for k in lookup[1].get(key,()):pv2[k]=0
        p=model(x,il,iv2,normalized_sparse(pl,pv2,len(x)))
        outputs.append(loss(p)-base)
    return torch.stack(outputs).abs().cpu().numpy()


def edge_map(e,n):
    answer={}
    for k,(u,v) in enumerate(e.T.cpu().numpy()):
        if u!=v:
            answer.setdefault(min(int(u),int(v))*n+max(int(u),int(v)),[]).append(k)
    return answer


def first_order(model,x,y,tr,il,iv,pl,pv,maps,pairs):
    a=iv.detach().clone().requires_grad_(True)
    b=pv.detach().clone().requires_grad_(True)
    z=model(x,il,a,normalized_sparse(pl,b,len(x)))
    g=torch.autograd.grad(F.nll_loss(z[tr],y[tr]),(a,b))
    v=[(w*h).detach().cpu().numpy() for w,h in zip((a,b),g)]
    return np.array([abs(sum(v[j][maps[j].get(int(s)*len(x)+int(t),[])].sum() for j in range(2))) for s,t in pairs])


def models(features,target,all_features,seed):
    standard=StandardScaler().fit(features)
    x=standard.transform(features)
    xall=standard.transform(all_features)
    y=np.log1p(target/(max(np.median(target),1e-8)))
    ans={}
    ans["ridge_log"]=Ridge(alpha=10).fit(x,y).predict(xall)
    ans["extra_trees"]=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=16,
                     max_features=.8,n_jobs=2,random_state=seed).fit(x,y).predict(xall)
    torch.manual_seed(seed+610)
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],48),torch.nn.LayerNorm(48),
                              torch.nn.GELU(),torch.nn.Dropout(.15),torch.nn.Linear(48,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.03)
    t=torch.tensor(x,dtype=torch.float32)
    yp=torch.tensor(y,dtype=torch.float32)
    for _ in range(100):
        opt.zero_grad()
        loss=F.smooth_l1_loss(model(t).squeeze(1),yp,beta=.5)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        ans["mlp_log"]=model(torch.tensor(xall,dtype=torch.float32)).squeeze(1).numpy()
    return ans


def main():
    DEST.mkdir(exist_ok=False)
    rt.enable_fast()
    torch.set_num_threads(3)
    rt.dump(DEST/"plan.json",dict(seeds=SEEDS,sizes=SIZES,candidates=CANDIDATES,
                                  partition=["training label loss","validation label loss","test label loss"],
                                  condition="archived fixed meta15",
                                  criterion="mean development rank correlation then top-decile overlap; one candidate across both datasets",
                                  original_500_edges_excluded=True, script_sha=rt.sha(__file__)))
    for d in ("cora","citeseer"):
        for s in SEEDS:
            data=rt.load_data(d,s)
            archive=rt.ROOT/"runs"/d/f"seed{s}"/"meta15"/"learned"
            orig,_=rt.load_bundle(archive/"model.pt",data)
            _,x,y=rt.dense_data(data)
            z,alpha,w,B=rt.native_predict(orig,x)
            model=FrozenNative(orig,alpha,B).eval()
            for p in model.parameters():p.requires_grad_(False)
            A=orig.estimator.adj_original
            il,iv=sparse_parts(A)
            diagonal=B.diag().rsqrt()
            raw=(diagonal[:,None]*B*diagonal[None,:]).detach()
            raw.fill_diagonal_(0)
            pl,pv=sparse_parts(raw)
            maps=edge_map(il,len(x)),edge_map(pl,len(x))
            apo=normalized_sparse(il,iv,len(x))
            with torch.no_grad():
                z0=model(x,il,iv,normalized_sparse(pl,pv,len(x)))
                replay=float((z-z0).abs().max())
                assert replay < 2e-5
                h=F.relu(apo@(x@model.net.gc1_shared.weight)+model.net.gc1_shared.bias)
            p=z0.exp().cpu().numpy()
            a=sp.csr_matrix(A.cpu().numpy())
            previous=np.genfromtxt(archive/"score_validation"/"per_edge.csv",delimiter=",",names=True,encoding="utf-8-sig")
            banned=set(zip(previous["i"].astype(int), previous["j"].astype(int)))
            upper=sp.triu(a,k=1,format="coo")
            pool=np.array([(i,j) for i,j in zip(upper.row,upper.col) if (i,j) not in banned])
            ix=np.random.default_rng(7700+s).permutation(len(pool))[:sum(SIZES)]
            assert len(ix)==sum(SIZES)
            pairs=pool[ix]
            n,m,t=SIZES
            xfeatures=predictors(pairs,a,apo,x,h,p,raw,w)
            grad=first_order(model,x,y,data.idx_train,il,iv,pl,pv,maps,pairs)
            feature=np.c_[xfeatures,np.log1p(grad/max(np.median(grad[:n]),1e-8))]
            fit=target(model,x,y,data.idx_train,pairs[:n],maps,il,iv,pl,pv)
            val=target(model,x,y,data.idx_val,pairs[n:n+m],maps,il,iv,pl,pv)
            scores=models(feature[:n],fit,feature[n:],s)
            scores["first_order"]=grad[n:]
            from scipy.stats import rankdata
            scores["blend"]=(rankdata(scores["ridge_log"])+rankdata(scores["mlp_log"])+rankdata(grad[n:]))/3
            scores["native"]=xfeatures[n:,8].astype(float)
            scores["degree"]=-xfeatures[n:,0]
            np.savez_compressed(DEST/f"{d}-{s}.npz",pairs=pairs,validation_target=val,**scores)
            print("SCORE development",d,s,flush=True)
    val_rows=[]
    groups=[(d,s) for d in ("cora","citeseer") for s in SEEDS]
    for d,s in groups:
        f=np.load(DEST/f"{d}-{s}.npz")
        for k in ("native","degree",*CANDIDATES):
            r,o=measure(f[k][:SIZES[1]],f["validation_target"])
            val_rows.append(dict(dataset=d,seed=s,scorer=k,spearman=r,top10=o))
    write_rows(DEST/"validation.csv",val_rows)
    summaries={k: (mean(q["spearman"] for q in val_rows if q["scorer"]==k),
                  mean(q["top10"] for q in val_rows if q["scorer"]==k)) for k in CANDIDATES}
    selected=max(CANDIDATES,key=summaries.get)
    rt.dump(DEST/"locked.json",dict(selected=selected,validation=summaries,validation_sha=rt.sha(DEST/"validation.csv")))
    table=[]
    for d,s in groups:
        data=rt.load_data(d,s)
        archive=rt.ROOT/"runs"/d/f"seed{s}"/"meta15"/"learned"
        orig,_=rt.load_bundle(archive/"model.pt",data)
        _,x,y=rt.dense_data(data)
        _,alpha,_,B=rt.native_predict(orig,x)
        model=FrozenNative(orig,alpha,B).eval()
        A=orig.estimator.adj_original
        il,iv=sparse_parts(A)
        diagonal=B.diag().rsqrt()
        raw=(diagonal[:,None]*B*diagonal[None,:]).detach()
        raw.fill_diagonal_(0)
        pl,pv=sparse_parts(raw)
        f=np.load(DEST/f"{d}-{s}.npz")
        unseen=f["pairs"][-SIZES[2]:]
        labels=target(model,x,y,data.idx_test,unseen,(edge_map(il,len(x)),edge_map(pl,len(x))),il,iv,pl,pv)
        names=("native","degree",selected)
        np.savez_compressed(DEST/f"evaluated-{d}-{s}.npz",pairs=unseen,target=labels,
                            **{k:f[k][-SIZES[2]:] for k in names})
        for k in names:
            r,o=measure(f[k][-SIZES[2]:],labels)
            table.append(dict(dataset=d,seed=s,scorer=k,spearman=r,top10=o))
        print("SCORE evaluated",d,s,flush=True)
    write_rows(DEST/"per_seed.csv",table)
    write_rows(DEST/"summary.csv",[
        dict(dataset=d,scorer=k,n=len(g),spearman=mean(r["spearman"] for r in g),
             spearman_sd=stdev(r["spearman"] for r in g),top10=mean(r["top10"] for r in g))
        for d in ("cora","citeseer") for k in ("native","degree",selected)
        if (g:=[r for r in table if (r["dataset"],r["scorer"])==(d,k)])])
    print("SCORE complete",selected,flush=True)

if __name__=="__main__":main()
