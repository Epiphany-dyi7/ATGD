"""Check sparse aggregation memory and isolate Pubmed edge learning."""
import json
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import run_pubmed as base

DEST=base.HERE/"pubmed_ablation"
parameter_container=base.SparseATGD
SETTINGS=("edge_learning","fixed_prior","observed_only")


class IndexATGD(nn.Module):
    def __init__(self,width,classes,mode,edges):
        super().__init__()
        self.mode=mode
        self.net=parameter_container(width,classes,2,.25,edges)

    def forward(self,x,g):
        mdl=self.net
        score=mdl.tsm(g.features).squeeze(-1).sigmoid()
        structure=mdl.structure.sigmoid()
        if self.mode=="edge_learning":
            weights=.05+.95*structure*score*g.prior
            stats=torch.stack([score.mean(),score.std(unbiased=False)])
            penalty=.02*((structure-1).abs()*(2-score)).mean()
        else:
            weights=g.prior if self.mode=="fixed_prior" else g.ones
            stats=torch.tensor([.5,0.],device=x.device)
            penalty=None
        alpha=mdl.alpha(stats).sigmoid().squeeze()
        if penalty is not None:
            penalty=penalty+.001*(alpha-score.mean()).square()
        values=torch.cat((weights,weights,torch.ones(g.n,device=x.device)))
        row,col=g.indices
        norm=torch.zeros(g.n,device=x.device).index_add(0,row,values).rsqrt()
        normalized=values*norm[row]*norm[col]
        def push(activations):
            return torch.zeros_like(activations).index_add(0,row,normalized[:,None]*activations[col])
        z=mdl.first(F.dropout(x,.5,self.training))
        hidden=F.dropout(F.relu(.65*(g.observed@z)+.35*z),.5,self.training)
        initial=mdl.clean(hidden)
        purified=initial
        for _ in range(2):
            purified=.75*push(purified)+.25*initial
        comp=.7*(g.observed@mdl.comp(hidden))+.3*mdl.feature_branch(hidden)
        return alpha*purified+(1-alpha)*comp,penalty,alpha


def check_equivalence(graph, x, classes):
    torch.manual_seed(201)
    old=base.SparseATGD(x.shape[1],classes,2,.25,len(graph.lhs)).to(base.DEVICE)
    new=IndexATGD(x.shape[1],classes,"edge_learning",len(graph.lhs)).to(base.DEVICE)
    new.net.load_state_dict(old.state_dict())
    old.eval(); new.eval()
    old_result=old(x,graph)
    new_result=new(x,graph)
    error=float((old_result[0]-new_result[0]).abs().max().detach())
    old_result[0].square().mean().backward()
    new_result[0].square().mean().backward()
    gradient_error=float((old.structure.grad-new.net.structure.grad).abs().max())
    assert error<1e-5 and gradient_error<1e-6
    return error,gradient_error


def run():
    graphs,features,labels,_,hashes=base.load_inputs()
    x=F.normalize(base.as_tensor(features.toarray()),dim=1)*features.shape[1]**.5
    rows=[]
    DEST.mkdir(exist_ok=True)
    lock=json.loads((base.RESULTS/"selection.json").read_text(encoding="utf-8"))
    assert lock["method"]=="soft2"
    for condition,adj in graphs.items():
        graph=base.SparseGraph(adj,features)
        error,grad_error=check_equivalence(graph,x,int(labels.max())+1)
        for seed in base.SEEDS:
            split=base.split_indices(labels,seed)
            with np.load(base.RESULTS/condition/str(seed)/"split.npz") as reference:
                assert all(np.array_equal(split[k],reference[k]) for k in split)
            for mode in SETTINGS:
                def create(width,classes,depth,restart,edges):
                    return IndexATGD(width,classes,mode,edges)
                base.SparseATGD,original=create,base.SparseATGD
                try:
                    predictions,result=base.fit(graph,x,labels,split,seed,"soft2")
                finally:
                    base.SparseATGD=original
                test=split["test"]
                rows.append(dict(condition=condition,seed=seed,mode=mode,output_error=error,gradient_error=grad_error,
                                 test_accuracy=float(100*(predictions[test]==labels[test]).mean()),**result))
                np.save(DEST/f"{condition}-{seed}-{mode}.npy",predictions)
                print(condition,seed,mode,rows[-1]["test_accuracy"],rows[-1]["peak_cuda_mib"],flush=True)
    base.write_rows(DEST/"per_seed.csv",rows)
    summary=[]
    for condition in graphs:
        for mode in SETTINGS:
            group=[r for r in rows if r["condition"]==condition and r["mode"]==mode]
            record=dict(condition=condition,mode=mode,n=len(group))
            for key in ("test_accuracy","seconds","peak_cuda_mib"):
                values=[row[key] for row in group]
                record[key],record[key+"_sd"]=mean(values),stdev(values)
            summary.append(record)
    base.write_rows(DEST/"summary.csv",summary)
    base.dump(DEST/"protocol.json",dict(input_hashes=hashes,settings=SETTINGS,
                  equivalence_reference="same original sparse application, check logits and gradients"))
    print("Done",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    run()
