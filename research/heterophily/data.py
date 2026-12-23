"""Heterophily graph data download from the Geom-GCN dataset repository."""
import argparse, pathlib, urllib.request, numpy as np
import scipy.sparse as sp

BASE="https://raw.githubusercontent.com/bingzhewei/geom-gcn/master/"
def fetch(url, destination):
    destination=pathlib.Path(destination)
    if not destination.exists():
        print("Downloading:",url,flush=True)
        req=urllib.request.Request(url, headers={"User-Agent":"ATGD-heterophily-reproduction/1.0"})
        with urllib.request.urlopen(req,timeout=75) as response:
            data=response.read()
        destination.write_bytes(data)
    print("FILE",destination.name,destination.stat().st_size,flush=True)
    return destination

def load(name,folder,split=0):
    folder=pathlib.Path(folder)/name
    folder.mkdir(parents=True,exist_ok=True)
    prefix=BASE+"new_data/"+name+"/"
    nodes=fetch(prefix+"out1_node_feature_label.txt",folder/"out1_node_feature_label.txt")
    edges=fetch(prefix+"out1_graph_edges.txt",folder/"out1_graph_edges.txt")
    data={}
    with nodes.open("r",encoding="utf-8") as f:
        next(f)
        for line in f:
            parts=line.strip().split("\t")
            if len(parts)<3: continue
            i=int(parts[0]); feats={j:float(v) for j,v in enumerate(parts[1].split(","))}
            data[i]=(feats,int(parts[2]))
    n=max(data)+1
    d=max(k for feats,_ in data.values() for k in feats)+1
    X=np.zeros((n,d),np.float32)
    y=np.zeros(n,np.int64)
    for i,(feats,label) in data.items():
        for j,v in feats.items():X[i,j]=v
        y[i]=label
    with edges.open("r",encoding="utf-8") as f:
        next(f)
        E=np.asarray([list(map(int,line.split())) for line in f if line.strip()],dtype=np.int64)
    A=sp.coo_matrix((np.ones(len(E),dtype=np.float32),(E[:,0],E[:,1])),shape=(n,n)).tocsr()
    A.maximum(A.T); A=(A+A.T).astype(bool).astype(np.float32);A.setdiag(0);A.eliminate_zeros()
    split_path=folder/f"{name}_split_0.6_0.2_{split}.npz"
    if not 0 <= split <= 9:
        raise ValueError("Geom-GCN has split indices 0..9")
    if not split_path.exists():
        fetch(BASE+"splits/"+split_path.name, split_path)
    s=np.load(split_path)
    tr=s["train_mask"].astype(bool); va=s["val_mask"].astype(bool); te=s["test_mask"].astype(bool)
    if tr.shape!=(n,) or not np.all((tr.astype(int)+va.astype(int)+te.astype(int))==1):
        raise ValueError("Invalid official split masks")
    split_src=f"Geom-GCN official split {split}"
    print("DATASET",name,"N",n,"F",d,"classes",len(np.unique(y)),"edges",A.nnz//2,
          "splits",tr.sum(),va.sum(),te.sum(),"source",split_src,flush=True)
    return X,y,A,tr,va,te,split_src

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default=str(pathlib.Path(__file__).parent/"data"))
    args=p.parse_args()
    for name in ("chameleon","squirrel"):load(name,args.root)
