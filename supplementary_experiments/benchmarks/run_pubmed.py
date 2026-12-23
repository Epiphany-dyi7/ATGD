"""Measure a sparse, fixed-support ATGD variant on archived Pubmed inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from statistics import mean, stdev

import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RESULTS=HERE/"pubmed"
DATA=ROOT/"data"/"pubmed.npz"
TRIALS=("clean","meta25")
SEEDS=(201,202,203)
CANDIDATES={"soft1":(1,.25), "soft2":(2,.25), "soft4":(4,.25)}
METHODS=("gcn","jaccard",*CANDIDATES)
EPOCHS=120
DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def csr_archive(archive,prefix):
    return sp.csr_matrix((archive[prefix+".data"],archive[prefix+".indices"],
                          archive[prefix+".indptr"]),shape=tuple(archive[prefix+".shape"]))


def load_inputs():
    with np.load(DATA,allow_pickle=False) as z:
        a=csr_archive(z,"adj_matrix")
        x=csr_archive(z,"attr_matrix")
        y=z["labels"].copy()
    modified_file=ROOT/"data"/"pubmed_meta_adj_0.25.npz"
    changed=sp.load_npz(modified_file).tocsr()
    for adj in (a,changed):
        assert adj.shape==(len(y),len(y)) and (adj!=adj.T).nnz==0
        assert not adj.diagonal().any() and (adj.data==1).all()
    assert len(y)==19717 and x.shape==(19717,500)
    flips=sp.triu(changed!=a,k=1).nnz
    assert flips==int(.25*a.nnz/2)
    return {"clean":a,"meta25":changed},x,y,flips,{ "dataset":sha(DATA), "meta25":sha(modified_file) }


def sync():
    if DEVICE=="cuda":
        torch.cuda.synchronize()


def as_tensor(a,dtype=torch.float32):
    return torch.as_tensor(a,dtype=dtype,device=DEVICE)


class SparseGraph:
    def __init__(self,a,x):
        n=a.shape[0]
        nodes=sp.triu(a,k=1,format="coo")
        lhs,rhs=nodes.row,nodes.col
        assert len(lhs)*2==a.nnz
        feature_nonzero=x.astype(bool).astype(np.float32)
        feature_common=np.asarray(feature_nonzero[lhs].multiply(feature_nonzero[rhs]).sum(1)).ravel()
        feature_count=np.asarray(feature_nonzero.sum(1)).ravel()
        jac=feature_common / (feature_count[lhs]+feature_count[rhs]-feature_common).clip(1)
        cos_numer=np.asarray(x[lhs].multiply(x[rhs]).sum(1)).ravel()
        norm=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())
        cosine=cos_numer/(norm[lhs]*norm[rhs]).clip(1e-10)
        t=time.perf_counter()
        degree=np.asarray(a.sum(1)).ravel()
        common=np.asarray((a@a)[lhs,rhs]).ravel()
        topology_jaccard=common/(degree[lhs]+degree[rhs]-common).clip(1)
        inverse_log=1/np.log(np.maximum(degree,2))
        aa=np.asarray(((a@sp.diags(inverse_log))@a)[lhs,rhs]).ravel()
        features=np.column_stack((jac,cosine, topology_jaccard, np.log1p(aa),
                                  np.log1p(degree[lhs]+degree[rhs]), abs(np.log1p(degree[lhs])-np.log1p(degree[rhs]))))
        features=(features-features.mean(0))/features.std(0).clip(1e-6)
        self.n=n
        self.lhs,self.rhs=as_tensor(lhs,torch.long),as_tensor(rhs,torch.long)
        self.features=as_tensor(features)
        diagonal=torch.arange(n,device=DEVICE)
        self.indices=torch.stack([torch.cat([self.lhs,self.rhs,diagonal]),
                                  torch.cat([self.rhs,self.lhs,diagonal])])
        self.jaccard=as_tensor(jac>=.01)
        self.ones=torch.ones(len(lhs),device=DEVICE)
        self.prior=as_tensor((.25+1.75*jac+.30*topology_jaccard).clip(.15,1.25))
        self.observed=self.matrix(self.ones).to_sparse_csr()
        self.pruned=self.matrix(self.jaccard).to_sparse_csr()
        sync()
        self.topology_seconds=time.perf_counter()-t

    def matrix(self, weights):
        # Symmetric edge parameters. Add self-loops and normalize by degree.
        v=torch.cat((weights,weights,torch.ones(self.n,device=DEVICE)))
        u,w=self.indices
        d=torch.zeros(self.n,device=DEVICE).index_add(0,u,v).rsqrt()
        return torch.sparse_coo_tensor(self.indices,v*d[u]*d[w], (self.n,self.n)).coalesce()


class SparseGCN(nn.Module):
    def __init__(self,width,num_classes):
        super().__init__()
        self.first=nn.Linear(width,32)
        self.second=nn.Linear(32,num_classes)

    def forward(self,x,graph):
        h=self.first(F.dropout(x,.5,self.training))
        h=F.relu(graph@h)
        return graph@self.second(F.dropout(h,.5,self.training)),None,None


class SparseATGD(nn.Module):
    def __init__(self,width,num_classes,depth,restart,edges):
        super().__init__()
        self.first=nn.Linear(width,32)
        self.clean=nn.Linear(32,num_classes)
        self.comp=nn.Linear(32,num_classes)
        self.feature_branch=nn.Linear(32,num_classes)
        self.tsm=nn.Sequential(nn.Linear(6,16),nn.ReLU(),nn.Linear(16,1))
        self.alpha=nn.Sequential(nn.Linear(2,8),nn.ReLU(),nn.Linear(8,1))
        self.structure=nn.Parameter(torch.full((edges,),2.0))
        self.depth=depth
        self.restart=restart

    def forward(self,x,g):
        score=self.tsm(g.features).squeeze(-1).sigmoid()
        structure=self.structure.sigmoid()
        purified=g.matrix(.05+.95*structure*score*g.prior)
        z=self.first(F.dropout(x,.5,self.training))
        h=F.relu(.65*(g.observed@z)+.35*z)
        h=F.dropout(h,.5,self.training)
        purified_logits=self.clean(h)
        v=purified_logits
        for _ in range(self.depth):
            v=(1-self.restart)*(purified@v)+self.restart*purified_logits
        comp=.7*(g.observed@self.comp(h))+.3*self.feature_branch(h)
        alpha=self.alpha(torch.stack([score.mean(),score.std(unbiased=False)])).sigmoid().squeeze()
        penalty=.02*((structure-1).abs()*(2-score)).mean()+.001*(alpha-score.mean()).square()
        return alpha*v+(1-alpha)*comp,penalty,alpha


def split_indices(y,seed):
    uid=np.arange(len(y))
    train_val,test=train_test_split(uid,test_size=.8,stratify=y,random_state=seed)
    train,val=train_test_split(train_val,test_size=.5,stratify=y[train_val],random_state=seed)
    assert len(np.unique(np.concatenate([train,val,test])))==len(uid)
    return {"train":train,"val":val,"test":test}


def fit(graph,x,y,split,seed,method):
    torch.manual_seed(seed)
    labels={k:as_tensor(y[split[k]],torch.long) for k in ("train","val")}
    split_gpu={k:as_tensor(split[k],torch.long) for k in ("train","val")}
    num_classes=int(labels["train"].max().item())+1
    if method in ("gcn","jaccard"):
        model=SparseGCN(x.shape[1],num_classes)
        adj=graph.observed if method=="gcn" else graph.pruned
    else:
        model=SparseATGD(x.shape[1],num_classes,*CANDIDATES[method],len(graph.lhs))
        adj=graph
    sync()
    if DEVICE=="cuda":
        baseline=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=model.to(DEVICE)
    opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4)
    best=(-1,float("-inf"))
    for epoch in range(1,EPOCHS+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        scores,penalty,_=model(x,adj)
        loss=F.cross_entropy(scores[split_gpu["train"]],labels["train"])
        if penalty is not None:
            loss=loss+penalty
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            scores,_,_=model(x,adj)
            z=scores[split_gpu["val"]]
            key=(int((z.argmax(1)==labels["val"]).sum()),-float(F.cross_entropy(z,labels["val"])))
        if key>best:
            best=key
            best_epoch=epoch
            weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    sync()
    seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20 if DEVICE=="cuda" else None
    incremental=peak-baseline/2**20 if DEVICE=="cuda" else None
    model.load_state_dict(weights)
    with torch.no_grad():
        logits,_,alpha=model(x,adj)
        estimate=logits.argmax(1).cpu().numpy()
    val_accuracy=float(100*(estimate[split["val"]]==y[split["val"]]).mean())
    assert np.isclose(val_accuracy,best[0]/len(split["val"])*100)
    return estimate, dict(val_accuracy=val_accuracy,val_loss=-best[1],epoch=best_epoch,seconds=seconds,
                          peak_cuda_mib=peak, incremental_cuda_mib=incremental,
                          alpha=float(alpha) if alpha is not None else None)


def dump(p,x):
    p.write_text(json.dumps(x,indent=2),encoding="utf-8")


def write_rows(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    graphs,features,labels,flips,hashes=load_inputs()
    RESULTS.mkdir(exist_ok=True)
    x=as_tensor(features.toarray())
    x=F.normalize(x,dim=1)*features.shape[1]**.5
    validation=[]
    dump(RESULTS/"protocol.json",dict(dataset="Pubmed",n=len(labels),test_fraction=.8,graphs=TRIALS,
         flips=flips,seed=SEEDS,epochs=EPOCHS,gpu=torch.cuda.get_device_name() if DEVICE=="cuda" else None,
         candidates=CANDIDATES,baseline_jaccard_threshold=.01,input_sha256=hashes))
    for condition in TRIALS:
        started=time.perf_counter()
        graph=SparseGraph(graphs[condition],features)
        prep_seconds=time.perf_counter()-started
        for seed in SEEDS:
            folder=RESULTS/condition/str(seed)
            folder.mkdir(exist_ok=True,parents=True)
            split=split_indices(labels,seed)
            predictions={}
            for method in METHODS:
                prediction,result=fit(graph,x,labels,split,seed,method)
                predictions[method]=prediction
                validation.append(dict(condition=condition,seed=seed,method=method,
                        graph_setup_s=prep_seconds,sparse_topology_s=graph.topology_seconds,**result))
                print(condition,seed,method,"val",result["val_accuracy"],"seconds",round(result["seconds"],2),flush=True)
            np.savez_compressed(folder/"predictions.npz",**predictions)
            np.savez_compressed(folder/"split.npz",**split)
        del graph
    write_rows(RESULTS/"validation.csv",validation)
    def rank(method):
        values=[r for r in validation if r["method"]==method]
        return mean(r["val_accuracy"] for r in values),-mean(r["val_loss"] for r in values)
    selected=max(CANDIDATES,key=rank)
    dump(RESULTS/"selection.json",dict(method=selected,validation_hash=sha(RESULTS/"validation.csv"),
         selection="mean validation accuracy over both conditions and three seeds, then smaller validation loss"))
    assess(labels,validation,selected)


def assess(labels,validation,selected):
    rows=[]
    chosen=("gcn","jaccard",selected)
    for record in validation:
        condition,seed,method=(record[k] for k in ("condition","seed","method"))
        if method not in chosen:
            continue
        folder=RESULTS/condition/str(seed)
        with np.load(folder/"split.npz") as s, np.load(folder/"predictions.npz") as p:
            assert np.isclose(record["val_accuracy"],100*(p[method][s["val"]]==labels[s["val"]]).mean())
            acc=float(100*(p[method][s["test"]]==labels[s["test"]]).mean())
        rows.append(dict(**record,test_accuracy=acc))
    write_rows(RESULTS/"per_seed.csv",rows)
    summary=[]
    for condition in TRIALS:
        for method in chosen:
            group=[row for row in rows if row["condition"]==condition and row["method"]==method]
            rec=dict(condition=condition,method=method,n=len(group))
            for key in ("test_accuracy","seconds","peak_cuda_mib","incremental_cuda_mib","graph_setup_s","sparse_topology_s"):
                values=[row[key] for row in group if row[key] is not None]
                rec[key],rec[key+"_sd"]=(mean(values),stdev(values)) if values else (None,None)
            summary.append(rec)
    write_rows(RESULTS/"summary.csv",summary)


if __name__=="__main__":
    torch.set_num_threads(4)
    run()
