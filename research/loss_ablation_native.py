# -*- coding: utf-8 -*-
"""Controlled loss ablations on the shared release model.
Only the named scalar loss/mapping changes. No fixes to gates, SVD, optimizers,
checkpoint policy or dataset. Original source files are never overwritten.
"""
from pathlib import Path
import json,csv,gc
import numpy as np
import scipy.sparse as sp
import torch
import runtime as rt
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", choices=["cora","citeseer"], default="cora")
dataset=parser.parse_args().dataset
R=rt.ROOT; O=R/'loss_ablation_native_v1'/dataset; O.mkdir(parents=True,exist_ok=True)
SOURCE_HASH=rt.sha(rt.SRC/'model.py')
orig_args=rt.args_for
config={'datasets':[dataset],'seeds':[1,2,3],'conditions':['clean','meta5','meta15','meta25'],
 'variants':['no_recon','no_adapt','one_minus_W','exp_minus_W'],'epochs':50,
 'source_sha':SOURCE_HASH,'runtime_sha':rt.sha(R/'runtime.py'),'script_sha':rt.sha(__file__),
 'baseline':'existing runs/<dataset>/seed*/<condition>/learned; unchanged full model',
 'single_factor':'no_recon removes outer Frobenius only; no_adapt lambda_alpha=0; other variants change only mapping; L1 and nuclear source behavior retained',
 'selection':'unchanged native validation checkpoint; no test-guided configuration changes'}
cf=O/'frozen_config.json'
if cf.exists():assert json.loads(cf.read_text('utf8')) == config
else:rt.dump(cf,config)

def set_variant(variant):
    def args(dataset,seed_value,epochs=50,mode='learned'):
        a=orig_args(dataset,seed_value,epochs,mode)
        if variant=='no_adapt':a.lambda_alpha=0.0
        if variant=='no_recon':a.mapping='off'
        if variant=='one_minus_W':a.recon_k=1.
        if variant=='exp_minus_W':a.mapping='exp'
        return a
    rt.args_for=args

rt.enable_fast()
# Equality anchor: full native model retraining, same seed, same 50 epochs.
anchor=O/'full_equivalence_anchor'
d=rt.load_data(dataset,1)
q=rt.train(d,d.adj,dataset,1,anchor,'learned',50)
z=np.load(anchor/'logits.npy');old=np.load(R/'runs'/dataset/'seed1'/'clean'/'learned'/'logits.npy')
err=float(np.abs(z-old).max());same=bool(np.array_equal(z.argmax(1),old.argmax(1)))
assert same and err<2e-5,(same,err)
rt.dump(O/'equivalence.json',{'full_50epoch_logits_max_error':err,'predictions_identical':same})
print('FULL_EQUIVALENCE',err,same,flush=True)
records=[];checks=[]
try:
 for s in [1,2,3]:
  d=rt.load_data(dataset,s)
  for cond in ['clean','meta5','meta15','meta25']:
   full=json.loads((R/'runs'/dataset/f'seed{s}'/cond/'learned'/'result.json').read_text('utf8'))
   records.append({'dataset':dataset,'seed':s,'condition':cond,'variant':'full','accuracy':full['test_acc']})
   A=d.adj if cond=='clean' else sp.load_npz(rt.BASE/"data"/f'{dataset}_meta_adj_{int(cond[4:])/100}.npz')
   for variant in config['variants']:
    set_variant(variant);out=O/f'seed{s}'/cond/variant
    rec=rt.train(d,A,dataset,s,out,'learned',50)
    rec.update(condition=cond,ablation_variant=variant,loss_ablation_config_sha=rt.sha(cf));rt.dump(out/'result.json',rec)
    row={'dataset':dataset,'seed':s,'condition':cond,'variant':variant,'accuracy':rec['test_acc']};records.append(row)
    # Re-load with native prediction policy, including cached graph, final S/TSM, input A.
    m,b=rt.load_bundle(out/'model.pt',d);_,x,y=rt.dense_data(d)
    zn,_,_,_=rt.native_predict(m,x);saved=np.load(out/'logits.npy')
    error=float(np.abs(zn.detach().cpu().numpy()-saved).max());eq=bool(np.array_equal(zn.argmax(1).cpu().numpy(),saved.argmax(1)))
    assert eq and error<2e-5
    checks.append({'seed':s,'condition':cond,'variant':variant,'max_error':error,'predictions_identical':eq})
    print('ABLATION_DONE',s,cond,variant,round(rec['test_acc'],5),flush=True)
    del m,x,y,zn;gc.collect();torch.cuda.empty_cache() if torch.cuda.is_available() else None
    rt.dump(O/'per_run.json',records)
finally:
 rt.args_for=orig_args
summary=[]
for cond in config['conditions']:
 for variant in ['full']+config['variants']:
  rr=[r for r in records if r['condition']==cond and r['variant']==variant]
  assert len(rr)==3
  vals=np.array([r['accuracy'] for r in rr])
  summary.append({'condition':cond,'variant':variant,'n':len(vals),'mean_accuracy':float(vals.mean()),'sample_sd':float(vals.std(ddof=1))})
rt.dump(O/'summary.json',summary)
rt.dump(O/'verification.json',{'complete':len(checks)==48,'ablation_trainings':48,'full_equivalence_anchors':1,'replayed':len(checks),'all_predictions_identical':all(c['predictions_identical'] for c in checks),'max_error':max(c['max_error'] for c in checks),'source_unchanged':rt.sha(rt.SRC/'model.py')==SOURCE_HASH,'checks':checks})
for name,rows in [('summary',summary),('per_run',records)]:
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('LOSS_ABLATIONS_COMPLETE',len(records),json.dumps(summary),flush=True)
