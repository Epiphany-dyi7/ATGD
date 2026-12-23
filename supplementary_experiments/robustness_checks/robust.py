"""Locked defense-only refits using unchanged archived graph stress inputs."""
from pathlib import Path
import json
from statistics import mean, stdev
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/"benchmarks"),str(HERE.parent/"atgd_validation_refinement")]
import run_archived_benchmarks as bench
import run_archived_tdgia as td
from run_refinement import (F, GRID, DEVICE, inputs, fit, tensor, torch, np, sp, sha, write_csv)
from run_replication import rt, native_predict, stable_predict, refined_predict

OUT=HERE/"robust"
DATA=("cora","citeseer")
DEV=(1,2)
ORIGINAL=(1,2,3)
FRESH=(451,452,453)
HEADS=("soft_1hop","soft_4hop","recover10_6hop","recover15_8hop")
MODES=("unprocessed","smoothed","ensemble","ensemble_smooth")
DEV_GRAPHS=("clean","meta15")


def record(path,rows):
    write_csv(path,rows)


def fit_data(raw, structure, x, split, seed):
    basis=td.training_basis(x)
    weights={}
    for key in HEADS:
        p,c,local,_,_=td.propagate(raw,structure,x,basis[2],key)
        _,a,l,epoch,state=fit(p,c,local,split,seed,GRID[key][-1])
        weights[key]=(a,l,epoch,state)
    return basis,weights


@torch.no_grad()
def render(raw, structure, x, split, bank, mode):
    b, heads=bank
    z=[]
    for key in (HEADS if mode.startswith("ensemble") else ("recover10_6hop",)):
        model=td.DualChannelHead(x.shape[1],int(split["labels"][split["train"]].max())+1,GRID[key][-1]).to(DEVICE)
        model.load_state_dict(heads[key][3])
        model.eval()
        static=b[2]
        if len(x)>len(static):
            extra=F.normalize(x[len(static):],dim=1)@b[1]/b[0].clamp_min(1e-6).sqrt()
            static=torch.cat((static,F.normalize(extra,dim=1)))
        p,c,local,learned,latent=td.propagate(raw,structure,x,static,key)
        z.append(model(p,c,local).softmax(dim=1))
    out=torch.stack(z).mean(0)
    if mode in ("smoothed","ensemble_smooth"):
        weighted=learned*(.10+latent).square()
        vals,j=(latent*(1-raw)).topk(8,dim=1)
        additions=torch.zeros_like(raw).scatter_(1,j,.18*vals.square())
        g=weighted+torch.maximum(additions,additions.T)
        g.fill_diagonal_(0)
        g=(g/g.sum(1,keepdim=True).clamp_min(1e-8)).to_sparse_csr()
        i=tensor(split["train"],torch.long)
        y=F.one_hot(tensor(split["labels"][split["train"]],torch.long),out.shape[1]).float()
        out=td.corrected_and_smoothed(out,g,i,y,.55,.55)
    assert torch.isfinite(out).all()
    return out.argmax(1).cpu().numpy()


def acc(pred,split,part):
    i=split[part]
    return 100*float(np.mean(np.asarray(pred)[i]==split["labels"][i]))


def sparse(path):
    return tensor(sp.load_npz(path).toarray())


def saved_structure(path,expected):
    info=torch.load(path,map_location="cpu",weights_only=False)
    assert np.array_equal(info["A"].to_dense().numpy(),expected.cpu().numpy())
    return tensor(info["S"].to_dense().numpy())


def main():
    OUT.mkdir(exist_ok=False)
    rt.enable_fast()
    head,sg=bench.locked_settings()
    rt.dump(OUT/"plan.json",dict(dev_graphs=DEV_GRAPHS,development=DEV,archives=ORIGINAL,new_splits=FRESH,
        heads=HEADS,modes=MODES,
        criterion="choose a single readout by mean validation accuracy on ordinary archived clean/meta15 inputs",
        threat="archived stress graphs generated for the earlier defense; do not claim adaptive optimization against the revision",
        unchanged="all attack inputs and previously used STABLE config; original frozen weights and transfer inputs kept",
        baseline_protocol="STABLE full contrastive encoder and validation downstream selection",
        script_sha=sha(HERE/"robust.py")))
    dev=[]
    for d in DATA:
        for s in DEV:
            for g in DEV_GRAPHS:
                A,S,x,split,_=inputs(d,g,s)
                bank=fit_data(A,S,x,split,s)
                for mode in MODES:
                    output=render(A,S,x,split,bank,mode)
                    dev.append(dict(dataset=d,seed=s,condition=g,mode=mode,validation=acc(output,split,"val")))
                print("ROBUST development",d,s,g,flush=True)
    record(OUT/"validation.csv",dev)
    rank={k:mean(r["validation"] for r in dev if r["mode"]==k) for k in MODES}
    choice=max(MODES,key=rank.get)
    rt.dump(OUT/"locked.json",dict(mode=choice,validation=rank,sha=sha(OUT/"validation.csv")))
    rows=[]
    def save(d,s,condition,outputs,split,g_hash):
        np.savez_compressed(OUT/f"{d}-{condition}-{s}.npz",**outputs,**split)
        for method,output in outputs.items():
            rows.append(dict(dataset=d,seed=s,condition=condition,method=method,accuracy=acc(output,split,"test"),graph_sha=g_hash))
        record(OUT/"per_seed.csv",rows)
        print("ROBUST evaluated",d,s,condition,flush=True)
    for d in DATA:
        for s in ORIGINAL:
            A,S,x,split,_=inputs(d,"clean",s)
            archive=td.BASE/d/f"seed{s}"
            bank=fit_data(A,S,x,split,s)
            for key in ("tdgia1","tdgia5","adaptive_evasion5","adaptive_evasion10"):
                folder=archive/key
                graph=sparse(folder/"adj.npz")
                new_s=S
                if key.startswith("tdgia"):
                    features=tensor(np.load(folder/"features.npy"))
                    n=len(x)
                    assert torch.equal(features[:n],x) and torch.equal(graph[:n,:n],A)
                    new_s=graph.clone()
                    new_s[:n,:n]=S
                    previous=np.load(td.DEST/f"{d}-{key}-{s}.npy")
                    outputs=dict(previous=previous,jaccard=np.load(folder/"Jaccard_logits.npy").argmax(1),
                                 gcn=np.load(folder/"GCN_logits.npy").argmax(1))
                else:
                    features=x
                    previous=np.load(folder/"logits.npy").argmax(1)
                    transfer=sparse(folder/"matched_transfer_adj.npz")
                    outputs=dict(previous=previous,
                                 previous_on_transfer=np.load(folder/"matched_transfer_logits.npy").argmax(1),
                                 candidate_on_transfer=render(transfer,S,features,split,bank,choice))
                outputs["candidate"]=render(graph,new_s,features,split,bank,choice)
                save(d,s,key,outputs,split,sha(folder/"adj.npz"))
            folder=rt.ROOT/"metaattack_attempt"/f"{d}_seed{s}_rate50_full"
            archive_a=sparse(folder/"meta_attack_adj.npz")
            stored=folder/"victim_retrain"
            structure=saved_structure(stored/"model.pt",archive_a)
            bank2=fit_data(archive_a,structure,x,split,s)
            outputs=dict(previous=np.load(stored/"logits.npy").argmax(1),
                         candidate=render(archive_a,structure,x,split,bank2,choice))
            save(d,s,"training_aware5",outputs,split,sha(folder/"meta_attack_adj.npz"))
    for d in DATA:
        A,_,x,_,hashes=inputs(d,"meta25",1)
        cfg=json.loads((HERE.parent/"stable_matched"/d/"protocol.json").read_text(encoding="utf-8"))["conditions"]["meta25"]
        for s in FRESH:
            split=bench.benchmark_splits(d,s)
            folder=OUT/f"stable-{d}-{s}"
            folder.mkdir()
            native,structure=native_predict(A,x,split,d,s,folder)
            previous,_=refined_predict(A,x,structure,split,s,head[d],sg[d])
            candidate=render(A,structure,x,split,fit_data(A,structure,x,split,s),choice)
            rather,_=stable_predict(A,x,split,s,cfg,folder)
            outputs=dict(native=native,previous=previous,candidate=candidate,stable=rather)
            save(d,s,"matched_stable25",outputs,split,hashes["graph"])
    summarize(rows)
    print("ROBUST complete",choice,flush=True)


def summarize(rows):
    summary=[]
    for d,g,m in dict.fromkeys((r["dataset"],r["condition"],r["method"]) for r in rows):
        v=[r["accuracy"] for r in rows if (r["dataset"],r["condition"],r["method"])==(d,g,m)]
        if len(v)>1:
            summary.append(dict(dataset=d,condition=g,method=m,n=len(v),accuracy=mean(v),sd=stdev(v)))
    record(OUT/"summary.csv",summary)

if __name__=="__main__":main()
