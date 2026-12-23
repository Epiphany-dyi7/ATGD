# -*- coding: utf-8 -*-
"""CPU-only two-epoch synthetic smoke tests, NOT CiteSeer/PRBCD performance results."""
from pathlib import Path
import sys,json,traceback,hashlib
R=Path(__file__).resolve().parent;B=R.parent.parent

import numpy as np,scipy.sparse as sp,torch
from types import SimpleNamespace
from deeprobust.graph.defense import GCN,GCNSVD,RGCN,ProGNN
from deeprobust.graph.utils import preprocess
np.random.seed(123);torch.manual_seed(123);torch.set_num_threads(2)
n=64;d=12;c=3
A=(np.random.rand(n,n)<.07).astype('float32');A=np.maximum(A,A.T);np.fill_diagonal(A,0)
A=sp.csr_matrix(A);X=sp.csr_matrix((np.random.rand(n,d)<.3).astype('float32'));y=np.arange(n)%c
tr=np.arange(36);va=np.arange(36,50);records=[]
for name in ['GCNSVD','RGCN','ProGNN']:
 try:
  if name=='GCNSVD':
   m=GCNSVD(nfeat=d,nhid=8,nclass=c,device='cpu');m.fit(X,A,y,tr,va,k=8,train_iters=2,verbose=False);z=m.predict()
  elif name=='RGCN':
   m=RGCN(nnodes=n,nfeat=d,nhid=8,nclass=c,device='cpu');m.fit(X,A,y,tr,va,train_iters=2,verbose=False);z=m.predict()
  else:
   args=SimpleNamespace(lr=.01,weight_decay=5e-4,lr_adj=.01,alpha=5e-4,beta=1.5,gamma=1.,lambda_=0.,phi=0.,epochs=2,inner_steps=2,outer_steps=1,symmetric=True,only_gcn=False,debug=False)
   a,x,Y=preprocess(A,X,y,preprocess_adj=False,device='cpu');g=GCN(nfeat=d,nhid=8,nclass=c,device='cpu')
   m=ProGNN(g,args,'cpu');m.fit(x,a,Y,tr,va);g.eval()
   with torch.no_grad():z=g(x,m.best_graph)
  assert tuple(z.shape)==(n,c) and torch.isfinite(z).all()
  records.append(dict(method=name,status='passed',epochs=2,shape=list(z.shape),device='cpu',scope='synthetic interface/numerical smoke test only; not benchmark performance'))
 except Exception as e:records.append(dict(method=name,status='failed',error=repr(e),traceback=traceback.format_exc()))
 print('SMOKE',records[-1],flush=True)
(R/'local_smoke_tests.json').write_text(json.dumps(records,indent=2),'utf8')
print('SMOKE_TESTS_FINISHED',flush=True)

if any(r["status"] != "passed" for r in records): raise SystemExit(1)
