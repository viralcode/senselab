"""Balanced rehearsal. Each established family keeps twenty examples for this separate comparison."""
from train import loadset,known,novel,features,norm
from memory import remember,keys,weights,votes,retrieve
import json,numpy as np
net=dict(np.load('model/encoder.npz'))
old=np.concatenate([features(k,'train')[:20] for k in known])
x,t=loadset(novel,'support')
allx=np.concatenate([old,x]);ally=np.repeat(np.arange(len(known+novel)),20)
q,y=loadset(known+novel,'test');kk=keys(q,net,True)[0];rows={}
for count in (0,1,5,20):
 use=(ally<len(known))|(np.arange(len(ally))%20<count)
 labels=known+novel if count else known
 bank=remember(allx[use],ally[use],labels,net)
 if count==20:np.savez('model/mixed.npz',**bank)
 def chunk(q):
  idx,sim=retrieve(q,bank['k'])
  return np.stack([votes(idx,weights(sim),bank['y'],len(labels),v).argmax(1) for v in [None,bank['value']]],1)
 p=np.concatenate([chunk(kk[i:i+512]) for i in range(0,len(q),512)])
 rows[count]={}
 for part,mask in [('known',y<len(known)),('novel',y>=len(known))]:
  rows[count][part]=dict(zip(('vote','graph'),map(int,(p[mask]==y[mask,None]).sum(0))))
 print('mixed',count,rows[count])
open('results/mixed.json','w').write(json.dumps(rows,indent=2))
