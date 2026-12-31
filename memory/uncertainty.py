"""Paired family bootstrap. A single support draw and initialization, no seed uncertainty."""
import numpy as np,json
from train import loadset,novel
from memory import recall
x,y=loadset(novel,'test')
net=dict(np.load('model/encoder.npz'))
acc={}
for n in [1,5,20]:
 m=dict(np.load('model/few'+str(n)+'.npz'))
 sc=recall(x,m,net)
 for method,s in sc.items():
  acc[method+str(n)]=(s.argmax(1)==y).reshape(50,90).mean(1)
rng=np.random.default_rng(828)
ids=rng.integers(0,50,(10000,50))
for a,b in [('graph20','graph1'),('graph20','vote20'),('graph5','vote5'),('graph1','vote1')]:
 d=100*(acc[a]-acc[b])
 print(a,b,'mean difference (pp)',round(d.mean(),4),'paired 95% interval',np.percentile(d[ids].mean(1),[2.5,97.5]),'families better/same/worse',sum(d>0),sum(d==0),sum(d<0))
open('results/families.json','w').write(json.dumps({label:dict(zip(novel,arr.tolist())) for label,arr in acc.items()},indent=2))
