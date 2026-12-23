# -*- coding: utf-8 -*-
"""Post-hoc score validation: no per-edge retraining. Exact frozen native predictor.
Two declared interventions: input-only (cached best purified graph retained), and
joint-path (delete the edge in input and the reconstructed deployed purified graph).
TSM scores, network weights, alpha and all other edges are held fixed.
"""
from runtime import *
import csv,argparse
from scipy.stats import spearmanr,pearsonr

def sparse_parts(A):
 if isinstance(A,torch.Tensor):
  q=A.detach().to_sparse().coalesce();return q.indices(),q.values()
 a=A.tocoo();return torch.tensor(np.vstack([a.row,a.col]),device=TORCH_DEVICE),torch.tensor(a.data,dtype=torch.float32,device=TORCH_DEVICE)

def normalized_sparse(e,w,n):
 ids=torch.arange(n,device=w.device);loops=torch.stack([ids,ids]);el=torch.cat([e,loops],1);wl=torch.cat([w,torch.ones(n,device=w.device)])
 degree=torch.zeros(n,device=w.device).index_add(0,el[0],wl)
 inv=degree.pow(-.5);inv=torch.where(torch.isinf(inv),torch.zeros_like(inv),inv)
 wn=wl*inv[el[0]]*inv[el[1]]
 return torch.sparse_coo_tensor(el,wn,(n,n)).coalesce()

class FrozenNative(nn.Module):
 def __init__(self,m,alpha,B):
  super().__init__();self.net=m.model;self.alpha=alpha.detach();self.B=B.detach().to_sparse().coalesce()
 def forward(self,x,e,w=None,clean_override=None):
  if w is None:w=torch.ones(e.shape[1],device=x.device)
  ao=normalized_sparse(e,w,len(x));ac=self.B if clean_override is None else clean_override
  h=F.relu(torch.sparse.mm(ao,x@self.net.gc1_shared.weight)+self.net.gc1_shared.bias)
  hc=torch.sparse.mm(ac,h@self.net.gc2_clean.weight)+self.net.gc2_clean.bias
  ho=torch.sparse.mm(ao,h@self.net.gc2_comp.weight)+self.net.gc2_comp.bias
  return F.log_softmax(self.alpha*hc+(1-self.alpha)*ho,dim=1)

def finite(value):return float(value) if np.isfinite(value) else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['cora','citeseer']);p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3]);p.add_argument('--condition',default='meta15');p.add_argument('--edges',type=int,default=500);a=p.parse_args()
 enable_fast()
 for dataset in a.datasets:
  for s in a.seeds:
   folder=ROOT/'runs'/dataset/f'seed{s}'/a.condition/'learned';out=folder/'score_validation';out.mkdir(exist_ok=True)
   if (out/'summary.json').exists():continue
   d=load_data(dataset,s);m,rec=load_bundle(folder/'model.pt',d);_,x,y=dense_data(d);iv=torch.tensor(d.idx_val,device=TORCH_DEVICE)
   z,al,W,B=native_predict(m,x);A=m.estimator.adj_original
   surrogate=FrozenNative(m,al,B).eval()
   for par in surrogate.parameters():par.requires_grad_(False)
   ei,ew=sparse_parts(A);n=len(A)
   with torch.no_grad():z0=surrogate(x,ei,ew)
   error=float((z-z0).abs().max());assert error<2e-5,(dataset,s,error)
   # Source learned structure starts with zero diagonal and preserves it here.
   assert int((m.estimator.estimated_adj.diag()!=0).sum())==0
   inv_diag=B.diag().rsqrt();rawP=inv_diag[:,None]*B*inv_diag[None,:];rawP.fill_diagonal_(0)
   pi,pw=sparse_parts(rawP)
   with torch.no_grad():zrec=surrogate(x,ei,ew,normalized_sparse(pi,pw,n))
   assert float((z0-zrec).abs().max())<2e-5
   pairs=torch.triu(A!=0,diagonal=1).nonzero().cpu().numpy();scores=((W[pairs[:,0],pairs[:,1]]+W[pairs[:,1],pairs[:,0]])*.5).detach().cpu().numpy()
   order=np.argsort(scores,kind='stable');rng=np.random.default_rng(27000+s)
   parts=np.array_split(order,3);counts=[a.edges//3,a.edges//3,a.edges-2*(a.edges//3)]
   chosen=np.concatenate([rng.choice(part,min(cnt,len(part)),replace=False) for part,cnt in zip(parts,counts)])
   groups={int(j):k for k,part in enumerate(parts) for j in part}
   base_loss=float((-z0[iv,y[iv]]).double().mean());base_prob=z0[iv].exp()
   rows=[];start=time.perf_counter()
   with torch.no_grad():
    for q in chosen:
     i,j=map(int,pairs[q]);wnew=ew.clone();mask=((ei[0]==i)&(ei[1]==j))|((ei[0]==j)&(ei[1]==i));wnew[mask]=0
     pnew=pw.clone();pmask=((pi[0]==i)&(pi[1]==j))|((pi[0]==j)&(pi[1]==i));pnew[pmask]=0
     recrow={'i':i,'j':j,'W_pair':float(scores[q]),'W_ij':float(W[i,j]),'W_ji':float(W[j,i]),'tertile':groups[int(q)],'present_in_deployed_clean':bool(pmask.any())}
     for name,clean in [('input_only',None),('joint_paths',normalized_sparse(pi,pnew,n))]:
      za=surrogate(x,ei,wnew,clean);change=float((-za[iv,y[iv]]).double().mean())-base_loss
      recrow[name+'_delta_loss']=change;recrow[name+'_abs_delta_loss']=abs(change)
      recrow[name+'_prob_change']=float((za[iv].exp()-base_prob).abs().mean())
     rows.append(recrow)
   with (out/'per_edge.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
   ws=np.array([r['W_pair'] for r in rows]);k=max(1,int(.1*len(rows)))
   summary={'dataset':dataset,'seed':s,'condition':a.condition,'n_edges':len(rows),'sampling':'equal sample from score tertiles; unordered edges; pair score is mean of directed scores',
    'native_sparse_max_logit_error':error,'deployed_graph_recovery_max_error':float((z0-zrec).abs().max()),
    'source_test_acc':accuracy(z,y,d.idx_test),'score_std':float(ws.std()),'unique_scores':len(np.unique(ws)),
    'source_alpha':float(al),'base_val_loss':base_loss,'elapsed_s':time.perf_counter()-start,
    'random_top10_overlap_expectation':k/len(rows),'interventions':{}}
   for name in ['input_only','joint_paths']:
    delta=np.array([r[name+'_delta_loss'] for r in rows]);ab=np.abs(delta)
    topw=np.argsort(ws,kind='stable')[-k:];topd=np.argsort(ab,kind='stable')[-k:]
    corr=spearmanr(ws,ab).statistic
    summary['interventions'][name]={'spearman_abs_loss':finite(corr),'pearson_abs_loss':finite(pearsonr(ws,ab).statistic),
     'spearman_signed_loss':finite(spearmanr(ws,delta).statistic),'top10_overlap':len(set(topw)&set(topd))/k,
     'fraction_deletion_harmful':float((delta>1e-10).mean()),'mean_abs_delta_loss':float(ab.mean()),
     'tertile_mean_abs_delta':[float(ab[[r['tertile']==g for r in rows]].mean()) for g in range(3)],
     'tertile_mean_signed_delta':[float(delta[[r['tertile']==g for r in rows]].mean()) for g in range(3)]}
   dump(out/'summary.json',summary);print('SCORE_DONE',dataset,s,json.dumps(summary['interventions']),flush=True)
 print('SCORE_VALIDATION_COMPLETE',flush=True)
if __name__=='__main__':main()
