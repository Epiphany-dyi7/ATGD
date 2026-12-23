"""Matched heterophily controls on existing Geom-GCN graphs and splits."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F

import run_pubmed as core

BASE=core.ROOT/"research"/"heterophily"
sys.path.insert(0,str(BASE))
from data import load

DEST=core.HERE/"heterophily"
DATASETS=("chameleon","squirrel")
SPLITS=(0,1,2)
CONDITIONS=("clean","archived_gradient5")
METHODS=("gcn","hop_bank","topology_25","topology_50","topology_75")
CANDIDATES=METHODS[2:]
EPOCHS=150


class HopBank(nn.Module):
    def __init__(self, width, nclass, depth):
        super().__init__()
        self.project=nn.ModuleList(nn.Linear(width,32) for _ in range(depth))
        self.output=nn.Linear(depth*32,nclass)

    def forward(self,features,idx):
        h=[linear(F.dropout(part[idx],.45,self.training)).relu() for linear,part in zip(self.project,features)]
        return self.output(F.dropout(torch.cat(h,dim=1),.50,self.training))


def audited_inputs(dataset,split_idx):
    x,y,a,train,val,test,_=load(dataset,BASE/"data",split_idx)
    folder=BASE/"attacks_cache"/dataset/f"split{split_idx}"
    [cache]=folder.glob("gradient_r0.05_seed*.npz")
    archive=json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
    assert int(archive["flips"])==int(a.nnz/2*.05)
    changed=sp.load_npz(cache).tocsr()
    assert changed.shape==a.shape and (changed!=changed.T).nnz==0 and not changed.diagonal().any()
    assert sp.triu(a!=changed,k=1).nnz==archive["flips"]
    return sp.csr_matrix(x),y,{"clean":a,"archived_gradient5":changed}, \
           {n:np.flatnonzero(v) for n,v in (("train",train),("val",val),("test",test))},core.sha(cache)


def fit(features,graph,split,labels,seed,method):
    width=features[0].shape[1]
    torch.manual_seed(seed)
    indices={key:core.as_tensor(value,torch.long) for key,value in split.items() if key!="test"}
    ys={key:core.as_tensor(labels[split[key]],torch.long) for key in indices}
    classes=int(ys["train"].max())+1
    if method=="gcn":
        model=core.SparseGCN(width,classes).to(core.DEVICE)
        def scores(idx):
            return model(features[0],graph)[0][idx]
    else:
        model=HopBank(width,classes,len(features)).to(core.DEVICE)
        def scores(idx):
            return model(features,idx)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.002)
    best=(-1,float("-inf"))
    for epoch in range(1,EPOCHS+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(scores(indices["train"]),ys["train"])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits=scores(indices["val"])
            val_acc=float((logits.argmax(1)==ys["val"]).float().mean())
            val_loss=float(F.cross_entropy(logits,ys["val"]))
        if (val_acc,-val_loss)>best:
            best=val_acc,-val_loss
            best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
            selected_epoch=epoch
    model.load_state_dict(best_weights)
    with torch.no_grad():
        output=scores(torch.arange(len(labels),device=core.DEVICE)).argmax(1).cpu().numpy()
    assert abs(np.mean(output[split["val"]]==labels[split["val"]])-best[0])<1e-6
    return output, best[0]*100, -best[1], selected_epoch


def main():
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    rows=[]
    for dataset in DATASETS:
        for k in SPLITS:
            feat,y,graphs,split,archived_hash=audited_inputs(dataset,k)
            x=F.normalize(core.as_tensor(feat.toarray()),dim=1)*feat.shape[1]**.5
            for condition in CONDITIONS:
                graph=core.SparseGraph(graphs[condition],feat)
                hints=graph.features[:,2].sigmoid()
                raw=[x,graph.observed@x,graph.observed@(graph.observed@x)]
                predictions={}
                for method in METHODS:
                    select=raw[:1] if method=="gcn" else raw
                    if method in CANDIDATES:
                        scale=int(method[-2:])/100
                        matrix=graph.matrix(1-scale+scale*hints).to_sparse_csr()
                        one=matrix@x
                        two=matrix@one
                        # Keep neighbor information in both bands rather than filtering by feature homophily.
                        select=[x,one,two]
                        del matrix
                    result,acc,loss,epoch=fit(select,graph.observed,split,y,301+k,method)
                    predictions[method]=result
                    rows.append(dict(dataset=dataset,condition=condition,split=k,method=method,
                                     validation_accuracy=acc,validation_loss=loss,epoch=epoch,
                                     test_nodes=len(split["test"]),input_cache_sha=archived_hash if condition!="clean" else "clean"))
                np.savez_compressed(DEST/f"{dataset}-{condition}-{k}.npz",**predictions,**split,labels=y)
                print(dataset,condition,k,"complete",flush=True)
                del graph
    core.write_rows(DEST/"validation.csv",rows)
    def rank(dataset,method):
        selected=[r for r in rows if r["dataset"]==dataset and r["method"]==method]
        return mean(r["validation_accuracy"] for r in selected),-mean(r["validation_loss"] for r in selected)
    chosen={d:max(CANDIDATES,key=lambda m:rank(d,m)) for d in DATASETS}
    core.dump(DEST/"protocol.json",dict(methods=METHODS,splits=SPLITS,choice_validation=chosen,
              conditions=CONDITIONS,epochs=EPOCHS,validation_sha=core.sha(DEST/"validation.csv")))
    tested=[]
    for row in rows:
        dataset,condition,k,method=(row[name] for name in ("dataset","condition","split","method"))
        if method not in ("gcn","hop_bank",chosen[dataset]):
            continue
        with np.load(DEST/f"{dataset}-{condition}-{k}.npz") as arc:
            selected=arc["test"]
            test_accuracy=float(100*np.mean(arc[method][selected]==arc["labels"][selected]))
        tested.append(dict(**row,test_accuracy=test_accuracy))
    core.write_rows(DEST/"per_seed.csv",tested)
    summary=[]
    for d in DATASETS:
        for condition in CONDITIONS:
            for method in ("gcn","hop_bank",chosen[d]):
                scores=[r["test_accuracy"] for r in tested if (r["dataset"],r["condition"],r["method"])==(d,condition,method)]
                summary.append(dict(dataset=d,condition=condition,method=method,n=len(scores),
                                    accuracy=mean(scores),accuracy_sd=stdev(scores)))
    core.write_rows(DEST/"summary.csv",summary)


if __name__=="__main__":
    main()
