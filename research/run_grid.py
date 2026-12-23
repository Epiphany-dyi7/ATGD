# -*- coding: utf-8 -*-
from runtime import *
import argparse,traceback,gc

def main():
 p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['cora','citeseer']);p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3]);p.add_argument('--phase',choices=['mechanism','prbcd'],default='mechanism');a=p.parse_args()
 from prbcd import PRBCDGraphGenerator
 if not set(a.datasets) <= {'cora','citeseer'}: p.error('Choose cora or citeseer')
 if not set(a.seeds) <= {1,2,3}: p.error('Use seeds 1, 2, 3 for the reference grid')
 enable_fast()
 config={'model_sha':sha(SRC/'model.py'),'utils_sha':sha(SRC/'utils.py'),'runtime_sha':sha(ROOT/'runtime.py'),'epochs':50,
  'datasets':['cora','citeseer'],'seeds':[1,2,3],'data':'DeepRobust Dataset setting=nettack, per-seed split, largest connected component',
  'mechanism_conditions':['clean','meta5','meta15','meta25'],
  'alpha_modes':['learned','fixed_keepreg','fixed_noreg','direct_dense'],
  'prbcd_budgets':[.05,.10],'prbcd_source':'PRBCDGraphGenerator; frozen GCN surrogate attack then victim retraining, not bilevel meta-poisoning',
  'model':'shared ATGD classes with accelerated topology and normalization; fresh supplementary run',
  'hypotheses':'assess scores, diagnose gate and fusion; no guarantee of positive results',
  'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 cf=ROOT/'frozen_experiment_config.json'
 if not cf.exists():dump(cf,config)
 else:
  previous=json.loads(cf.read_text('utf8'))
  if any(previous[k]!=v for k,v in config.items() if k!='created_utc'):
   raise ValueError('Configuration changed. Start from a fresh working copy.')
 for dataset in a.datasets:
  for s in a.seeds:
   d=load_data(dataset,s);seedroot=ROOT/'runs'/dataset/f'seed{s}'
   seedroot.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(seedroot/'split.npz',train=d.idx_train,val=d.idx_val,test=d.idx_test,labels=d.labels)
   sp.save_npz(seedroot/'clean_adj.npz',d.adj);sp.save_npz(seedroot/'features.npz',d.features)
   if a.phase=='mechanism':
    conditions=[('clean',d.adj)]+[(f'meta{int(r*100)}',sp.load_npz(BASE/"data"/f'{dataset}_meta_adj_{r}.npz')) for r in [.05,.15,.25]]
    for cond,A in conditions:
     # Full model for both datasets; CiteSeer controls support the matched channel study and Table VII.
     modes=['learned','fixed_keepreg','fixed_noreg','direct_dense'] if dataset=='cora' or cond=='meta5' else ['learned','fixed_noreg'] if cond in ('clean','meta25') else ['learned']
     for mode in modes:
      print('START',dataset,s,cond,mode,flush=True)
      out=seedroot/cond/mode
      try:
       r=train(d,A,dataset,s,out,mode,50);r['condition']=cond;dump(out/'result.json',r)
       print('RESULT',dataset,s,cond,mode,round(r['test_acc'],4),'seconds',round(r['seconds'],2),'alpha',round(r['alpha'],6),'Wedge',round(r['W_observed_edge_mean'],6),'retained',round(r['current_gate_retention_input'],5),flush=True)
      except Exception as e:
       traceback.print_exc();dump(out/'FAILED.json',{'error':str(e)});raise
   else:
    for rate in [.05,.1]:
     cond=f'prbcd{int(rate*100)}';folder=seedroot/cond;folder.mkdir(parents=True,exist_ok=True);af=folder/'adj.npz'
     if not af.exists():
      print('ATTACK',dataset,s,rate,flush=True);seed(s)
      with (folder/'attack.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
       A=PRBCDGraphGenerator(s,TORCH_DEVICE).generate(d.adj,d.features,d.labels,d.idx_train,rate)
      assert A.shape==d.adj.shape and (A!=A.T).nnz==0
      flips=sp.triu(A!=d.adj,k=1).nnz;budget=int(d.adj.nnz//2*rate);assert 0<flips<=budget
      sp.save_npz(af,A);dump(folder/'attack.json',{'seed':s,'dataset':dataset,'rate':rate,'budget':budget,'flips':flips,'sha':sha(af),'source':'research/prbcd.py'})
     else:A=sp.load_npz(af)
     r=train(d,A,dataset,s,folder/'learned','learned',50);r['condition']=cond;dump(folder/'learned'/'result.json',r)
     print('RESULT',dataset,s,cond,round(r['test_acc'],4),flush=True)
 print('GRID_COMPLETE',a.phase,a.datasets,a.seeds,flush=True)
if __name__=='__main__':main()
