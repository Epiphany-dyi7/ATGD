"""Validation-locked heterophily rerun with equal-capacity propagation controls."""
from pathlib import Path
import sys
from statistics import mean, stdev

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"benchmarks"))
import run_heterophily as old
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

core=old.core
OUT=HERE/"heterophily"
DEV=(0,1,2)
TEST=(3,4,5,6,7,8,9)
STYLES=("unweighted","jaccard","compatibility","mixed")
EPOCHS=110

class Bank(nn.Module):
    def __init__(self,f,c,bands):
        super().__init__()
        self.encoder=nn.ModuleList(nn.Sequential(nn.Linear(f,48),nn.LayerNorm(48),nn.GELU()) for _ in range(bands))
        self.classifier=nn.Sequential(nn.Linear(bands*48,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.5),nn.Linear(96,c))
    def forward(self,features,idx):
        return self.classifier(torch.cat([m(F.dropout(x[idx],p=.42,training=self.training)) for m,x in zip(self.encoder,features)],dim=1))

def load(ds,s):
    x,y,g,tr,va,te,_=old.load(ds,old.BASE/"data",s)
    [archive]= (old.BASE/"attacks_cache"/ds/f"split{s%3}").glob("gradient_r0.05_seed*.npz")
    changed=sp.load_npz(archive).tocsr()
    assert changed.shape==g.shape and (changed!=changed.T).nnz==0
    assert sp.triu(g!=changed,k=1).nnz==int(g.nnz/2*.05)
    return sp.csr_matrix(x),y,dict(clean=g,archived5=changed),dict(train=np.flatnonzero(tr),val=np.flatnonzero(va),test=np.flatnonzero(te)),core.sha(archive)

@torch.no_grad()
def bank(graph,x,style):
    raw=graph.observed
    if style=="unweighted":
        adjusted=raw
    else:
        hints=graph.features
        topo=hints[:,2].sigmoid()
        sim=hints[:,1].sigmoid()
        # Two-hop neighborhood overlap for structural compatibility; no labels.
        weight={"jaccard":.2+.8*topo,
                "compatibility":.2+.8*(2*topo-sim).sigmoid(),
                "mixed":.35+.65*(topo+sim-.9).sigmoid()}[style]
        adjusted=graph.matrix(weight).to_sparse_csr()
    s1=raw@x
    p1=adjusted@x
    p2=adjusted@p1
    p3=adjusted@p2
    # Separate immediate neighbors from higher-order signals.
    return [F.normalize(v,dim=1) for v in (x,p1,p2,p3,x-p1,p2-p1,p1-s1 if style!="unweighted" else p3-p2)]

def fit(bands,y,split,s):
    torch.manual_seed(1800+s)
    device=bands[0].device
    train,val,labels=(torch.as_tensor(v,device=device) for v in (split["train"],split["val"],y))
    net=Bank(bands[0].shape[1],int(labels[train].max())+1,len(bands)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.015)
    best=(-1.,-float("inf"))
    for k in range(1,EPOCHS+1):
        net.train()
        opt.zero_grad()
        loss=F.cross_entropy(net(bands,train),labels[train])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            logits=net(bands,val)
            key=(float((logits.argmax(1)==labels[val]).float().mean()),-float(F.cross_entropy(logits,labels[val])))
        if key>best:
            best=key
            epoch=k
            state={j:v.detach().clone() for j,v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return net(bands,torch.arange(len(y),device=device)).argmax(1).cpu().numpy(),best[0]*100,-best[1],epoch

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    core.dump(OUT/"plan.json",dict(development=DEV,heldout=TEST,styles=STYLES,epochs=EPOCHS,
        selection="one common weighting by validation accuracy/loss across datasets and settings; old graph archives assigned cyclically",
        interpretation="held-out public masks on existing perturbations, surrogate transfer for masks 3-9",
        comparisons=["old GCN","old HopBank","old topology25","matched new unweighted","locked topology weighting"],script_sha=core.sha(HERE / "heterophily.py")))
    dev=[]
    for ds in old.DATASETS:
        for s in DEV:
            feat,y,gs,split,h=load(ds,s)
            x=core.as_tensor(feat.toarray())
            for cond,g in gs.items():
                graph=core.SparseGraph(g,feat)
                for method in STYLES:
                    _,a,l,e=fit(bank(graph,x,method),y,split,s)
                    dev.append(dict(dataset=ds,split=s,condition=cond,method=method,validation=a,loss=l))
            print("HET development",ds,s,flush=True)
    core.write_rows(OUT/"validation.csv",dev)
    def rank(method):
        rec=[r for r in dev if r["method"]==method]
        return mean(r["validation"] for r in rec),-mean(r["loss"] for r in rec)
    choice=max(STYLES[1:],key=rank)
    core.dump(OUT/"locked.json",dict(method=choice,validation={s:rank(s) for s in STYLES},
                                     validation_sha=core.sha(OUT/"validation.csv")))
    results=[]
    for ds in old.DATASETS:
        for s in (*TEST,*DEV):
            feat,y,gs,split,h=load(ds,s)
            x=core.as_tensor(feat.toarray())
            oldx=F.normalize(x,dim=1)*x.shape[1]**.5
            for cond,adj in gs.items():
                graph=core.SparseGraph(adj,feat)
                p=graph.observed@oldx
                curr=dict()
                for method,parts in (("gcn",[oldx]),("old_hop_bank",[oldx,p,graph.observed@p])):
                    curr[method]=old.fit(parts,graph.observed,split,y,301+s,"gcn" if method=="gcn" else "hop_bank")[0]
                matrix=graph.matrix(.75+.25*graph.features[:,2].sigmoid()).to_sparse_csr()
                a1=matrix@oldx
                curr["old_topology25"]=old.fit([oldx,a1,matrix@a1],graph.observed,split,y,301+s,"topology_25")[0]
                for m in ("unweighted",choice):
                    curr[m]=fit(bank(graph,x,m),y,split,s)[0]
                for m,values in curr.items():
                    idx=split["test"]
                    results.append(dict(dataset=ds,condition=cond,split=s,cohort="heldout" if s in TEST else "original",
                           method=m,accuracy=100*float(np.mean(values[idx]==y[idx])),
                           archive=h if cond!="clean" else None))
                np.savez_compressed(OUT/f"{ds}-{cond}-{s}.npz",**split,labels=y,**curr)
            core.write_rows(OUT/"per_seed.csv",results)
            print("HET evaluated",ds,s,flush=True)
    out=[]
    for d,g,c,m in dict.fromkeys((r["dataset"],r["condition"],r["cohort"],r["method"]) for r in results):
        vals=[r["accuracy"] for r in results if (r["dataset"],r["condition"],r["cohort"],r["method"])==(d,g,c,m)]
        out.append(dict(dataset=d,condition=g,cohort=c,method=m,n=len(vals),accuracy=mean(vals),sd=stdev(vals)))
    core.write_rows(OUT/"summary.csv",out)
    print("HET complete",choice,flush=True)

if __name__=="__main__":main()
