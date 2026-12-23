"""Supplementary training and checkpoint replay using the shared ATGD model."""
from pathlib import Path
import sys,types,hashlib,json,time,random,copy,contextlib,io,os
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
import networkx as nx
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
SRC=BASE/'atgd'
sys.path.insert(0,str(BASE))
import atgd.model as M
from atgd.data import load
from sklearn.model_selection import train_test_split
from types import SimpleNamespace
TORCH_DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
 q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),'utf8');q.replace(p)
def seed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def sync():
 if torch.cuda.is_available():torch.cuda.synchronize()
ORIG_TOPO=M.TopologicalSensitivityModule.compute_topological_features
ORIG_NORM=M.EnhancedEstimateAdj._normalize
STATS={}
def reset_stats():STATS.clear()
def add_stat(key,t):
 rec=STATS.setdefault(key,{'calls':0,'seconds':0.});rec['calls']+=1;rec['seconds']+=time.perf_counter()-t

def fast_topology(self,features,adj):
 t=time.perf_counter()
 arr=adj.detach().cpu().numpy() if not adj.is_sparse else adj.to_dense().detach().cpu().numpy()
 sup=np.asarray(arr!=0);key=hashlib.sha256(sup.tobytes()).digest()
 if not hasattr(self,'precomputed_global'):
  gt=time.perf_counter();G=nx.from_numpy_array(arr)
  self.precomputed_global=self._precompute_global_features(G,k=50);add_stat('global_topology',gt)
  self._local_cache={}
 if hasattr(self,'_local_cache') and key in self._local_cache:
  z,ij=self._local_cache[key];add_stat('topology_cached',t);return z,ij
 i,j=np.nonzero(sup);n=len(arr)
 if len(i)==0:return torch.empty((0,7),dtype=torch.float32),(i,j)
 # NetworkX uses an undirected graph, including the degree-two self-loop rule.
 H=sp.csr_matrix(np.logical_or(sup,sup.T).astype(np.float64));deg=np.asarray(H.sum(1)).ravel()+H.diagonal()
 common=np.asarray((H@H)[i,j]).ravel();neighbors=np.asarray(H.sum(1)).ravel()
 union=neighbors[i]+neighbors[j]-common
 jac=np.divide(common,union,out=np.zeros_like(common),where=union!=0)
 aa=np.asarray((H@sp.diags(1/np.log(np.maximum(deg,1.0001)))@H)[i,j]).ravel()
 btw=self.precomputed_global['edge_betweenness'];pr=self.precomputed_global['pagerank']
 b=np.array([btw.get((int(a),int(c)),btw.get((int(c),int(a)),0)) for a,c in zip(i,j)])
 p=np.array([pr[int(a)]*pr[int(c)] for a,c in zip(i,j)])
 z=np.stack([jac,aa,deg[i]+deg[j],b,1-np.abs(deg[i]/deg.max()-deg[j]/deg.max()),p,1/np.maximum(p,1e-8)],1)
 z=torch.from_numpy(z.astype('float32'));ij=(i,j)
 self._local_cache={key:(z,ij)};add_stat('topology_compute',t)
 return z,ij

def fast_norm(self,mx):
 t=time.perf_counter();d=mx.sum(1).pow(-.5).flatten();d=torch.where(torch.isinf(d),torch.zeros_like(d),d)
 v=d[:,None]*mx*d[None,:];add_stat('normalization',t);return v

def enable_fast():
 M.TopologicalSensitivityModule.compute_topological_features=fast_topology
 M.EnhancedEstimateAdj._normalize=fast_norm

def disable_fast():
 M.TopologicalSensitivityModule.compute_topological_features=ORIG_TOPO
 M.EnhancedEstimateAdj._normalize=ORIG_NORM

class AlphaOverride(nn.Module):
 def __init__(self,mode):super().__init__();self.mode=mode
 def forward(self,x):return torch.ones_like(x)*.5 if self.mode.startswith('fixed') else x

def args_for(dataset,seed_value,epochs=50,mode='learned'):
 return SimpleNamespace(seed=seed_value,dataset=dataset,num_class={'cora':7,'citeseer':6,'polblogs':2}[dataset],
  hidden=16,dropout=.5,epochs=epochs,lr=.01,weight_decay=5e-4,lambda_1=5e-4,
  lambda_2=1.5,lambda_alpha=0. if mode=='fixed_noreg' else .01,lr_adj=.01,
  outer_steps=1,inner_steps=2,symmetric=False,debug=False,only_gcn=False)

def load_data(dataset,s):
 # Match DeepRobust 0.2.11 rounding, including the unused node in these splits.
 a,x,y,_,_,_=load(dataset,'clean',0,BASE/'data',True)
 rng=np.random.RandomState(s)
 train_size=1-.1-.8
 pool,test=train_test_split(np.arange(len(y)),train_size=train_size+.1,test_size=.8,
                            stratify=y,random_state=rng)
 train,val=train_test_split(pool,train_size=train_size/(train_size+.1),
                            test_size=.1/(train_size+.1),stratify=y[pool],random_state=rng)
 return SimpleNamespace(adj=a,features=sp.csr_matrix(x,dtype=np.float32),labels=y,
                        idx_train=train,idx_val=val,idx_test=test)

def dense_data(d,A=None):
 a=d.adj if A is None else A
 def tensor(v):
  return torch.as_tensor(v.toarray() if sp.issparse(v) else v,dtype=torch.float32,device=TORCH_DEVICE)
 return tensor(a),tensor(d.features),torch.as_tensor(d.labels,dtype=torch.long,device=TORCH_DEVICE)

@torch.no_grad()
def native_predict(m,x):
 m.model.eval();m.tsm.eval();W,_=m.tsm(x,m.estimator.estimated_adj)
 sens=W.mean();ac=m.best_graph if m.best_graph is not None else m.estimator.get_purified_adj(x)[0]
 z,al=m.model(x,ac,m.estimator.normalize(m.estimator.adj_original),sens)
 return z,al,W,ac

def accuracy(z,y,idx):return float((z[idx].argmax(1)==y[idx]).float().mean().item()*100)

def save_bundle(path,m,x,z,d,info):
 rec={'model':m.model.state_dict(),'tsm':m.tsm.state_dict(),'S':m.estimator.estimated_adj.detach(),
  'A':m.estimator.adj_original.detach(),'best_graph':m.best_graph,'args':vars(m.args),'mode':info['alpha_mode'],
  'global_cache':m.tsm.precomputed_global,'info':info}
 torch.save(rec,path)
 np.save(path.with_name('logits.npy'),z.detach().cpu().numpy())
 np.savez_compressed(path.with_name('split.npz'),train=d.idx_train,val=d.idx_val,test=d.idx_test,labels=d.labels)

def load_bundle(path,d):
 rec=torch.load(path,map_location=TORCH_DEVICE,weights_only=False)
 m=M.ATGD(None,SimpleNamespace(**rec['args']),TORCH_DEVICE,d.features.shape[1])
 if rec['mode']!='learned':m.model.alpha_net=AlphaOverride(rec['mode']).to(TORCH_DEVICE)
 m.model.load_state_dict(rec['model']);m.tsm.load_state_dict(rec['tsm'])
 m.estimator=M.EnhancedEstimateAdj(rec['A'],m.tsm,rec['args']['symmetric'],TORCH_DEVICE).to(TORCH_DEVICE)
 m.estimator.estimated_adj.data.copy_(rec['S']);m.best_graph=rec['best_graph']
 m.tsm.precomputed_global=rec['global_cache'];m.tsm._local_cache={}
 return m,rec

def train(d,A,dataset,s,out,mode='learned',epochs=50):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 if (out/'result.json').exists():return json.loads((out/'result.json').read_text('utf8'))
 seed(s);a,x,y=dense_data(d,A);ar=args_for(dataset,s,epochs,mode)
 m=M.ATGD(None,ar,TORCH_DEVICE,x.shape[1])
 if mode!='learned':m.model.alpha_net=AlphaOverride(mode).to(TORCH_DEVICE)
 enable_fast();reset_stats();sync();t=time.perf_counter()
 if TORCH_DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
 import psutil
 process=psutil.Process();mem0=process.memory_info().rss
 with (out/'train.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
  m.fit(x,a,y,d.idx_train,d.idx_val)
 sync();elapsed=time.perf_counter()-t
 z,al,W,ac=native_predict(m,x);support=a!=0;ss=m.estimator.estimated_adj.detach()
 tau=.5+.3*W.mean();gate=W>tau
 infos={'dataset':dataset,'seed':s,'alpha_mode':mode,'epochs':epochs,
  'test_acc':accuracy(z,y,d.idx_test),'native_replay_val_acc':accuracy(z,y,d.idx_val),
  'stored_best_val_acc':float(m.best_val_acc)*100,'seconds':elapsed,
  'peak_gpu_allocated_MiB':torch.cuda.max_memory_allocated()/2**20 if TORCH_DEVICE=='cuda' else None,
  'rss_after_MiB':process.memory_info().rss/2**20,'rss_before_MiB':mem0/2**20,
  'alpha':float(al),'W_dense_mean':float(W.mean()),'W_observed_edge_mean':float(W[support].mean()),
  'W_observed_edge_std':float(W[support].std()),'W_min':float(W[support].min()),'W_max':float(W[support].max()),
  'tau':float(tau),'current_gate_retention_input':float(gate[support].float().mean()),
  'native_bestgraph_retention_input':float((ac[support]>0).float().mean()),
  'S_nonzero':int((ss!=0).sum()),'S_asym_max':float((ss-ss.T).abs().max()),
  'S_selfloops':int((ss.diag()!=0).sum()),'topology_stats':copy.deepcopy(STATS),
  'source_atgd_sha':sha(SRC/'model.py'),'source_utils_sha':sha(SRC/'utils.py'),
  'evaluation':'native_test: saved best normalized graph and model, final TSM/S sensitivity; no silent checkpoint repair'}
 save_bundle(out/'model.pt',m,x,z,d,infos);dump(out/'result.json',infos)
 m.tsm_cache.clear();del m,a,x,y,z,W,ac;import gc;gc.collect()
 if TORCH_DEVICE=='cuda':torch.cuda.empty_cache()
 return infos
