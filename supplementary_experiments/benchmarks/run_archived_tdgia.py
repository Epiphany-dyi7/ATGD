"""Evaluate the locked refinement on archived TDGIA graphs with frozen weights."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"atgd_validation_refinement"))
from run_refinement import BASE,DATASETS,DEVICE,DualChannelHead,GRID,inputs,row_normalize,sha,tensor,write_csv
from run_label_diffusion import corrected_and_smoothed

CHECK=HERE.parent/"atgd_validation_refinement"
DEST=HERE/"tdgia"
CONDITIONS=("tdgia1","tdgia5")


def training_basis(features):
    features=F.normalize(features,dim=1)
    torch.manual_seed(103)
    u,s,v=torch.svd_lowrank(features,q=128,niter=4)
    return s,v,F.normalize(u*s.sqrt(),dim=1)


def propagate(raw,structure,features,latent,setting):
    soft,k,steps,restart,_=GRID[setting]
    lexical=F.normalize(features,dim=1)
    x=lexical*features.shape[1]**.5
    latent_similarity=(latent@latent.T).clamp_min(0)
    similarities=(.30*(lexical@lexical.T)+.70*(latent@latent.T)).clamp_min(0)
    latent_similarity.fill_diagonal_(0)
    similarities.fill_diagonal_(0)
    learned=.5*(structure+structure.T)*raw
    adj=learned*(.05+similarities).square() if soft else learned
    if k:
        values,ids=(similarities*(1-raw)).topk(k,dim=1)
        added=torch.zeros_like(raw).scatter_(1,ids,.30*values.square())
        adj=adj+torch.maximum(added,added.T)
    refined=x
    p=row_normalize(adj).to_sparse_csr()
    for _ in range(steps):
        refined=(1-restart)*(p@refined)+restart*x
    comp=.7*(row_normalize(raw).to_sparse_csr()@x)+.3*x
    return refined,comp,x,learned,latent_similarity


@torch.no_grad()
def infer(raw,structure,features,basis,model,split,head,correction):
    singular,right,latent_old=basis
    n=len(latent_old)
    extra=F.normalize(features[n:],dim=1)@right/singular.clamp_min(1e-6).sqrt()
    latent=torch.cat((latent_old,F.normalize(extra,dim=1)))
    r,c,x,learned,similarity=propagate(raw,structure,features,latent,head)
    logits=model(r,c,x)
    if correction=="head-0-0":
        return logits.argmax(1).cpu().numpy()
    graph,cor,smo=correction.split("-")
    assert graph=="recovery"
    weighted=learned*(.10+similarity).square()
    vals,indices=(similarity*(1.0-raw)).topk(8,dim=1)
    rec=torch.zeros_like(raw).scatter_(1,indices,.18*vals.square())
    graph=weighted+torch.maximum(rec,rec.T)
    graph.fill_diagonal_(0)
    graph=(graph/graph.sum(1,keepdim=True).clamp_min(1e-8)).to_sparse_csr()
    train=tensor(split["train"],torch.long)
    labels=F.one_hot(tensor(split["labels"][split["train"]],torch.long),logits.shape[1]).float()
    p=corrected_and_smoothed(logits.softmax(dim=1),graph,train,labels,float(cor),float(smo))
    return p.argmax(1).cpu().numpy()


def run():
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    head=json.loads((CHECK/"selection.json").read_text(encoding="utf-8"))["settings"]
    correction=json.loads((CHECK/"label_diffusion"/"selection.json").read_text(encoding="utf-8"))["settings"]
    previous={(row["dataset"],row["condition"],int(row["seed"])):float(row["label_diffusion"])
              for row in __import__("run_refinement").read_csv(CHECK/"label_diffusion"/"per_seed.csv")}
    rows=[]
    for dataset in DATASETS:
        for seed in (1,2,3):
            raw,structure,features,split,hashes=inputs(dataset,"clean",seed)
            n=len(features)
            basis=training_basis(features)
            setting=head[dataset]
            checkpoint=CHECK/"runs"/dataset/"clean"/str(seed)/setting/"head.pt"
            mdl=DualChannelHead(features.shape[1],max(split["labels"][split["train"]])+1,GRID[setting][-1]).to(DEVICE)
            mdl.load_state_dict(torch.load(checkpoint,map_location=DEVICE,weights_only=True))
            mdl.eval()
            clean=infer(raw,structure,features,basis,mdl,split,setting,correction[dataset])
            test=split["test"]
            labels=split["labels"][test]
            clean_acc=float(100*(clean[test]==labels).mean())
            assert abs(clean_acc-previous[dataset,"clean",seed])<1e-9
            for condition in CONDITIONS:
                arc=BASE/dataset/f"seed{seed}"/condition
                observed=tensor(sp.load_npz(arc/"adj.npz").toarray())
                observed_features=tensor(np.load(arc/"features.npy"))
                assert torch.equal(observed[:n,:n],raw) and torch.equal(observed_features[:n],features)
                added=int(condition[5:])/100
                assert observed.shape[0]-n==int(n*added)
                new_structure=observed.clone()
                new_structure[:n,:n]=structure
                predicted=infer(observed,new_structure,observed_features,basis,mdl,split,setting,correction[dataset])
                np.save(DEST/f"{dataset}-{condition}-{seed}.npy",predicted)
                comparisons={"refined":predicted}
                for method,key in (("native","ATGD"),("gcn","GCN"),("jaccard","Jaccard")):
                    comparisons[method]=np.load(arc/f"{key}_logits.npy").argmax(1)
                row={"dataset":dataset,"condition":condition,"seed":seed,"clean_refined":clean_acc}
                for method,p in comparisons.items():
                    row[method]=float(100*(p[test]==labels).mean())
                row["gain_native"]=row["refined"]-row["native"]
                row["gain_jaccard"]=row["refined"]-row["jaccard"]
                row["graph_sha"]=sha(arc/"adj.npz")
                row["feature_sha"]=sha(arc/"features.npy")
                row["checkpoint_sha"]=sha(checkpoint)
                rows.append(row)
                print(dataset,condition,seed,row["refined"],flush=True)
    write_csv(DEST/"per_seed.csv",rows)
    summary=[]
    for dataset in DATASETS:
        for condition in CONDITIONS:
            group=[row for row in rows if (row["dataset"],row["condition"])==(dataset,condition)]
            row=dict(dataset=dataset,condition=condition,n=len(group))
            for key in ("clean_refined","refined","native","gcn","jaccard","gain_native","gain_jaccard"):
                data=[r[key] for r in group]
                row[key],row[key+"_sd"]=mean(data),stdev(data)
            summary.append(row)
    write_csv(DEST/"summary.csv",summary)


if __name__=="__main__":
    run()
