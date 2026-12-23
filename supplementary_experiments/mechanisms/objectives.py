"""Matched loss and fusion ablations for a soft, fixed-support ATGD configuration."""
from dataclasses import dataclass, asdict
from pathlib import Path
import sys
from statistics import mean, stdev

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"research"),str(HERE.parent/"benchmarks")]
import runtime as rt
from run_pubmed import write_rows
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split

OUT=HERE/"objectives"
DATA=("cora","citeseer")
BUDGETS=("clean","meta5","meta15","meta25")
DEV=(1,2)
EVAL=(541,542,543)
EPOCHS=90
DEVICE=rt.TORCH_DEVICE
ROLES=("full","no_reconstruction","no_adaptive","linear1","exponential","fixed","scalar","affine","direct")

@dataclass(frozen=True)
class Config:
    edge_recon: float
    adaptive: float
    temperature: float
    feature_skip: float

GRID=(Config(.18,.06,.20,.30),Config(.06,.06,.20,.30),Config(.18,.20,.20,.30),
      Config(.06,.20,.12,.50),Config(.38,.14,.12,.50),Config(.18,.06,.12,.50))


def vec(x,dtype=torch.float32):
    return torch.as_tensor(x,dtype=dtype,device=DEVICE)


class Graph:
    def __init__(self,a,x):
        self.n=a.shape[0]
        edges=sp.triu(a,k=1,format="coo")
        i,j=edges.row,edges.col
        assert len(i)*2==a.nnz
        self.u,self.v=vec(i,torch.long),vec(j,torch.long)
        self.src=torch.cat((self.u,self.v))
        self.dst=torch.cat((self.v,self.u))
        xi=x[i]
        xj=x[j]
        dot=np.asarray(xi.multiply(xj).sum(1)).ravel()
        norm=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())
        cos=dot/np.maximum(norm[i]*norm[j],1e-8)
        deg=np.asarray(a.sum(1)).ravel()
        shared=np.asarray((a@a)[i,j]).ravel()
        jac=shared/np.maximum(deg[i]+deg[j]-shared,1)
        deg_w=1/np.log(np.maximum(deg,2))
        aa=np.asarray((a@sp.diags(deg_w)@a)[i,j]).ravel()
        feats=np.column_stack([cos,jac,np.log1p(deg[i]+deg[j]),np.log1p(np.abs(deg[i]-deg[j])),
                              np.log1p(aa),np.log1p(shared),np.log1p(np.minimum(deg[i],deg[j]))])
        feats=(feats-feats.mean(0))/np.maximum(feats.std(0),1e-8)
        self.stats=vec(feats)
        self.base_logit=(1.8*self.stats[:,0]+.35*self.stats[:,1]).clamp(-3,3)
        self.x=F.normalize(vec(x.toarray()),dim=1)*x.shape[1]**.5
        self.unity=torch.ones(len(i),device=DEVICE)
        self.raw,self.raw_loop=self.normalized(self.unity)

    def normalized(self,edges):
        val=torch.cat((edges,edges))
        inv=torch.ones(self.n,device=DEVICE).index_add(0,self.src,val).rsqrt()
        return val*inv[self.src]*inv[self.dst],inv.square()

    def propagate(self,value,norm,loop):
        return (value*loop[:,None]).index_add(0,self.src,norm[:,None]*value[self.dst])


class Model(nn.Module):
    def __init__(self,g,classes):
        super().__init__()
        self.shared=nn.Linear(g.x.shape[1],48)
        self.pure=nn.Linear(48,classes)
        self.comp=nn.Linear(48,classes)
        self.local=nn.Linear(48,classes)
        self.tsm=nn.Sequential(nn.Linear(7+32,32),nn.GELU(),nn.Linear(32,1))
        self.struct=nn.Parameter(torch.zeros_like(g.unity))
        self.alpha=nn.Sequential(nn.Linear(1,12),nn.Tanh(),nn.Linear(12,1))
        self.affine=nn.Linear(1,1)
        self.scalar=nn.Parameter(torch.zeros(()))
        for m in (self.alpha[-1],self.affine,self.tsm[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self,g,cfg,role):
        raw=self.shared(F.dropout(g.x,p=.45,training=self.training))
        # Smooth spatial weights provide a gradient from the purification path.
        endpoint=torch.tanh(raw[:,:16])
        u,v=endpoint[g.u],endpoint[g.v]
        edge_inputs=torch.cat((g.stats,u+v,(u-v).abs()),1)
        w=(g.base_logit+self.tsm(edge_inputs).squeeze(1)).sigmoid()
        s=(.6+g.base_logit*.5+self.struct).sigmoid()
        temp=cfg.temperature
        gate=.15+.85*((w-.50)/temp).sigmoid()
        pv,ps=g.normalized(s*gate)
        h=F.dropout(F.elu((1-cfg.feature_skip)*g.propagate(raw,g.raw,g.raw_loop)+cfg.feature_skip*raw),
                    p=.50,training=self.training)
        xp=g.propagate(h,pv,ps)
        yp=self.pure(.65*xp+.25*g.propagate(xp,pv,ps)+.10*h)
        yc=.7*self.comp(g.propagate(h,g.raw,g.raw_loop))+.30*self.local(h)
        mu=w.mean()
        # Mean restricted to the scored edge support; rescaled input shared by the MLP and affine controls.
        z=(4*(mu-.5)).view(1,1)
        if role=="fixed":
            alpha=torch.full_like(mu,.5)
        elif role=="scalar":
            alpha=self.scalar.sigmoid()
        elif role=="affine":
            alpha=self.affine(z).sigmoid().squeeze()
        elif role=="direct":
            alpha=mu
        else:
            alpha=self.alpha(z).sigmoid().squeeze()
        mapping={"linear1":lambda x:1-x,"exponential":lambda x:torch.exp(-x)}
        weighted=(1-s)*mapping.get(role,lambda x:2-x)(w)
        loss_recon=torch.sqrt((weighted.square()).mean()+1e-8)
        loss_adapt=(alpha-mu).square()
        reg=(0 if role=="no_reconstruction" else cfg.edge_recon)*loss_recon + (0 if role=="no_adaptive" else cfg.adaptive)*loss_adapt
        return alpha*yp+(1-alpha)*yc,reg,alpha


def get_split(d, old, s):
    first=old[d][0]
    if s in DEV:
        src=old[d][s-1]
        return dict(train=src.idx_train,val=src.idx_val,test=src.idx_test,labels=src.labels)
    labels=first.labels
    test=np.array(sorted(set.intersection(*(set(v.idx_test) for v in old[d]))))
    pool=np.setdiff1d(np.arange(len(labels)),test)
    tl,_=train_test_split(pool,train_size=len(first.idx_train)+len(first.idx_val),random_state=s,stratify=labels[pool])
    tr,va=train_test_split(tl,train_size=len(first.idx_train),random_state=s,stratify=labels[tl])
    assert len(np.unique(np.r_[tr,va,test]))==len(tr)+len(va)+len(test)
    return dict(train=tr,val=va,test=test,labels=labels)


def fit(g,cfg,split,seed,role):
    torch.manual_seed(seed)
    tr,va=vec(split["train"],torch.long),vec(split["val"],torch.long)
    ytr,yva=vec(split["labels"][split["train"]],torch.long),vec(split["labels"][split["val"]],torch.long)
    model=Model(g,int(ytr.max())+1).to(DEVICE)
    other=[p for name,p in model.named_parameters() if name!="struct"]
    opt=torch.optim.AdamW([dict(params=other),dict(params=[model.struct],lr=.035)],lr=.009,weight_decay=.007)
    key=(-1.,-1e10)
    for epoch in range(1,EPOCHS+1):
        model.train()
        opt.zero_grad()
        logits,reg,_=model(g,cfg,role)
        loss=F.cross_entropy(logits[tr],ytr,label_smoothing=.04)+reg
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits,_,a=model(g,cfg,role)
            yy=logits[va]
            rank=(float((yy.argmax(1)==yva).float().mean())*100,-float(F.cross_entropy(yy,yva)))
            if rank>key:
                key=rank
                best_epoch=epoch
                best_alpha=float(a)
                best=logits.argmax(1).cpu().numpy()
    return best,key,best_epoch,best_alpha


def score_prediction(pred, split):
    test=split["test"]
    return 100*float(np.mean(pred[test]==split["labels"][test]))


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    rt.dump(OUT/"plan.json",dict(variant="Soft fixed-support edge weighting, shared and separate paths, support-mean fusion input",
         data=DATA,budgets=BUDGETS,development=DEV,assessment_seeds=EVAL,epochs=EPOCHS,
         candidate_grid=[asdict(x) for x in GRID],roles=ROLES,
         selection="choose one full-model configuration by mean validation accuracy then NLL; baseline receives same architecture and training",
         assessment="new train/val splits, common held-out pool excluded from the first three archival train/val splits",
         script_sha=rt.sha(__file__)))
    old={d:[rt.load_data(d,s) for s in (1,2,3)] for d in DATA}
    graphs={}
    identities={}
    for d in DATA:
        for c in BUDGETS:
            src=old[d][0]
            if c=="clean":
                a=src.adj
                identities[d,c]="clean data"
            else:
                path=rt.BASE/"data"/f"{d}_meta_adj_{int(c[4:])/100}.npz"
                a=sp.load_npz(path)
                identities[d,c]=rt.sha(path)
            graphs[d,c]=Graph(a,src.features)
    validation=[]
    for d,c in graphs:
        for s in DEV:
            split=get_split(d,old,s)
            for i,cfg in enumerate(GRID):
                _,key,epoch,a=fit(graphs[d,c],cfg,split,s,"full")
                validation.append(dict(dataset=d,condition=c,seed=s,candidate=i,val_accuracy=key[0],val_nll=-key[1],epoch=epoch))
        write_rows(OUT/"validation.csv",validation)
        print("OBJECTIVES development",d,c,flush=True)
    def rank(i):
        q=[r for r in validation if r["candidate"]==i]
        return mean(r["val_accuracy"] for r in q),-mean(r["val_nll"] for r in q)
    i=max(range(len(GRID)),key=rank)
    cfg=GRID[i]
    rt.dump(OUT/"locked.json",dict(choice=i,config=asdict(cfg),validation={j:rank(j) for j in range(len(GRID))},
                                  hash=rt.sha(OUT/"validation.csv")))
    print("OBJECTIVES locked",i,flush=True)
    results=[]
    for d,c in graphs:
        for s in EVAL:
            split=get_split(d,old,s)
            predictions={}
            for role in ROLES:
                p,k,e,a=fit(graphs[d,c],cfg,split,s,role)
                predictions[role]=p
                results.append(dict(dataset=d,condition=c,seed=s,role=role,accuracy=score_prediction(p,split),
                                    val_accuracy=k[0],val_loss=-k[1],epoch=e,alpha=a,graph=identities[d,c]))
            np.savez_compressed(OUT/f"{d}-{c}-{s}.npz",**split,**predictions)
            write_rows(OUT/"per_seed.csv",results)
            print("OBJECTIVES evaluated",d,c,s,flush=True)
    summary=[]
    for d,c in graphs:
        ref=[r["accuracy"] for r in results if (r["dataset"],r["condition"],r["role"])==(d,c,"full")]
        for role in ROLES:
            vals=[r["accuracy"] for r in results if (r["dataset"],r["condition"],r["role"])==(d,c,role)]
            gains=[a-b for a,b in zip(ref,vals)]
            summary.append(dict(dataset=d,condition=c,role=role,n=len(vals),accuracy=mean(vals),sd=stdev(vals),
                full_minus_role=mean(gains),full_wins=sum(a>0 for a in gains),full_ties=sum(a==0 for a in gains)))
    write_rows(OUT/"summary.csv",summary)
    print("OBJECTIVES complete",flush=True)

if __name__=="__main__":
    main()
