"""Bounded checks of the analytic gradient, query isolation and frozen checkpoints."""
import numpy as np
from run import root,setup
from memory import Memory
rng=np.random.default_rng(114)
with np.load(root/'cache'/'features.npz') as f:d=dict(f)
x,y,s,labels,pool=[d[k] for k in ('X','y','s','labels','pool')]
train,ids,pos=setup(y,s,labels,0,11)
m=Memory(11)
m.extend(x[train[:50]],pool[ids[:50]])
assert np.all(m.A.diagonal()==0)
m.tune(3)
loss,grads=m.loss_grad()
for param,grad in zip([m.W,m.V],grads):
    errs=[]
    for i in range(10):
        direction=rng.normal(size=param.shape)
        direction/=np.linalg.norm(direction)
        initial=param.copy()
        param[:]=initial+1.e-5*direction
        plus=m.loss_grad()[0]
        param[:]=initial-1.e-5*direction
        minus=m.loss_grad()[0]
        param[:]=initial
        errs.append(abs((plus-minus)/2.e-5-(direction*grad).sum()))
    print('max directional error',param.shape,max(errs))
    assert max(errs)<1.e-7
before=m.values().copy()
m.extend(x[train[50:51]],pool[ids[50:51]])
np.testing.assert_allclose(m.values()[:-1],before)
print('Appending a new scene preserves existing local values before retuning.')
for h in range(6):
    with np.load(root/'results'/('trace%d.npz'%h)) as f:
        assert not np.intersect1d(f['train'],f['test']).size
        assert np.all(s[f['train']]!=s[f['test']][0])
        assert np.all(labels[f['ids'][np.arange(2500),f['pos']]]==y[f['train']])
        assert len(np.unique(f['ids']))==7500
print('Verified speaker partitions, visual uniqueness and ground-truth pairing.')
with np.load(root/'cache'/'trials.npz') as f:
    assert len(np.unique(f['ids']))==9000
print('All 9,000 three-choice test image indices are distinct.')
