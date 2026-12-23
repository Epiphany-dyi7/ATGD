"""Calibrate a fast edge-deletion risk proxy using only training-node labels."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from statistics import mean, stdev

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"research"))
import runtime as rt
from probe_scores import FrozenNative, normalized_sparse, sparse_parts
from run_pubmed import write_rows

DEST=HERE/"edge_score"
DATASETS=("cora","citeseer")
SEEDS=(1,2,3)
FIT_EDGES=400


def normalize_edges(edge_list,n):
    rows=edge_list[:,0]
    cols=edge_list[:,1]
    return np.asarray(rows*n+cols,dtype="int64")


def select_edges(graph,old_eval,seed):
    n=graph.shape[0]
    top=sp.triu(graph,k=1,format="coo")
    pairs=np.column_stack((top.row,top.col))
    keys=normalize_edges(pairs,n)
    pool=pairs[~np.isin(keys,normalize_edges(old_eval,n))]
    ids=np.random.default_rng(18000+seed).choice(len(pool),FIT_EDGES,replace=False)
    selected=pool[ids]
    assert not np.intersect1d(normalize_edges(selected,n),normalize_edges(old_eval,n)).size
    return selected


@torch.no_grad()
def calibrate_metrics(model,x,z,y,train,pairs,input_indices,input_weights,clean_indices,clean_weights):
    baseline=float((-z[train,y[train]]).double().mean())
    signals=[]
    for left,right in pairs:
        input_keep=input_weights.clone()
        input_keep[((input_indices[0]==left)&(input_indices[1]==right)) |
                   ((input_indices[0]==right)&(input_indices[1]==left))]=0
        clean_keep=clean_weights.clone()
        clean_keep[((clean_indices[0]==left)&(clean_indices[1]==right)) |
                   ((clean_indices[0]==right)&(clean_indices[1]==left))]=0
        changed=model(x,input_indices,input_keep,normalized_sparse(clean_indices,clean_keep,len(x)))
        signals.append(float((-changed[train,y[train]]).double().mean())-baseline)
    return np.asarray(signals)


@torch.no_grad()
def predictors(pairs,graph,normalized,initial,hidden,probabilities,clean,score):
    l,r=pairs.T
    n=len(initial)
    d=graph.sum(1).A1
    ordered=np.stack((np.minimum(d[l],d[r]),np.maximum(d[l],d[r])),axis=1)
    feature_similarity=F.cosine_similarity(initial[l],initial[r]).cpu().numpy()
    hidden_distance=(hidden[l]-hidden[r]).abs().mean(dim=1).cpu().numpy()
    predicted_disagreement=np.abs(probabilities[l]-probabilities[r]).sum(1)
    certainty=np.minimum(probabilities[l].max(1),probabilities[r].max(1))
    common=np.asarray((graph@graph)[l,r]).ravel()
    clean_weight=(.5*(clean[l,r]+clean[r,l])).cpu().numpy()
    score_value=(.5*(score[l,r]+score[r,l])).cpu().numpy()
    return np.column_stack((
        np.log1p(ordered[:,0]),np.log1p(ordered[:,1]), np.log1p(common),feature_similarity,
        predicted_disagreement,certainty,hidden_distance,clean_weight,score_value,
        hidden_distance/(ordered[:,0]+1),predicted_disagreement/(ordered[:,0]+1)
    ))


def measure(pred,y):
    if np.ptp(pred)==0:
        rho=0.0
    else:
        rho=float(spearmanr(pred,y).statistic)
    k=max(1,len(y)//10)
    first=np.argsort(pred,kind="stable")[-k:]
    target=np.argsort(y,kind="stable")[-k:]
    return rho,len(np.intersect1d(first,target))/k


def main():
    rt.enable_fast()
    DEST.mkdir(exist_ok=True)
    rows=[]
    for dataset in DATASETS:
        for seed in SEEDS:
            data=rt.load_data(dataset,seed)
            archive=rt.ROOT/"runs"/dataset/f"seed{seed}"/"meta15"/"learned"
            model,_=rt.load_bundle(archive/"model.pt",data)
            _,x,y=rt.dense_data(data)
            z,alpha,score,clean=rt.native_predict(model,x)
            input_matrix=model.estimator.adj_original
            predictor=FrozenNative(model,alpha,clean).eval()
            edge_pairs,edge_weights=sparse_parts(input_matrix)
            z0=predictor(x,edge_pairs,edge_weights)
            assert float((z0-z).abs().max().detach()) < 2e-5
            diagonal=clean.diagonal().rsqrt()
            raw_clean=(diagonal[:,None]*clean*diagonal[None,:]).detach()
            raw_clean.fill_diagonal_(0)
            clean_pairs,clean_values=sparse_parts(raw_clean)
            normalized=normalized_sparse(edge_pairs,edge_weights,len(x))
            with torch.no_grad():
                hidden=F.relu(torch.sparse.mm(normalized,x@predictor.net.gc1_shared.weight)
                              +predictor.net.gc1_shared.bias)
            prob=z0.detach().exp().cpu().numpy()
            evaluated=np.genfromtxt(archive/"score_validation"/"per_edge.csv",delimiter=",",
                                   names=True,dtype=None,encoding="utf-8-sig")
            eval_pairs=np.column_stack((evaluated["i"],evaluated["j"]))
            truth=evaluated["joint_paths_delta_loss"].astype(float)
            csr=sp.csr_matrix(input_matrix.detach().cpu().numpy())
            fit_pairs=select_edges(csr,eval_pairs,seed)
            features=lambda selected: predictors(selected,csr,normalized,x,hidden,prob,raw_clean,score)
            train= torch.as_tensor(data.idx_train,device=x.device)
            fit_target=calibrate_metrics(predictor,x,z0,y,train,fit_pairs,edge_pairs,edge_weights,clean_pairs,clean_values)
            scaler=StandardScaler()
            fit_features=scaler.fit_transform(features(fit_pairs))
            predicted_features=scaler.transform(features(eval_pairs))
            prediction=Ridge(alpha=10.0).fit(fit_features,np.abs(fit_target)).predict(predicted_features)
            comparisons={
                "native":evaluated["W_pair"].astype(float),
                "degree":-np.log1p(np.minimum(csr.sum(1).A1[eval_pairs[:,0]],csr.sum(1).A1[eval_pairs[:,1]])),
                "learned":prediction,
            }
            for method,quantity in comparisons.items():
                rho,top=measure(quantity,np.abs(truth))
                rows.append(dict(dataset=dataset,seed=seed,method=method,
                                 spearman=rho,top_decile_overlap=top,calibration_edges=len(fit_pairs),evaluation_edges=len(eval_pairs)))
            np.savez_compressed(DEST/f"{dataset}-{seed}.npz",calibration_pairs=fit_pairs,calibration_delta=fit_target,
                                evaluation_pairs=eval_pairs,evaluation_delta=truth,**comparisons)
            print(dataset,seed,rows[-3:],flush=True)
    summary=[]
    for dataset in DATASETS:
        for method in ("native","degree","learned"):
            part=[row for row in rows if row["dataset"]==dataset and row["method"]==method]
            item=dict(dataset=dataset,method=method,n=len(part))
            for key in ("spearman","top_decile_overlap"):
                values=[p[key] for p in part]
                item[key],item[key+"_sd"]=mean(values),stdev(values)
            summary.append(item)
    write_rows(DEST/"per_seed.csv",rows)
    write_rows(DEST/"summary.csv",summary)
    (DEST/"protocol.json").write_text(json.dumps({
        "condition":"meta15","fitting":"400 disjoint sampled edges using training labels, standardized ridge (alpha 10)",
        "assessment":"500 archived joint-path interventions and validation-node labels",
        "seeds":SEEDS
    },indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
