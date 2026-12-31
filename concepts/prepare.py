import numpy as np,json
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.metrics import adjusted_rand_score
from pathlib import Path
rng=np.random.default_rng(739)
d=np.load('data/digits.npz')
X,Y,S=[d[k] for k in ('X','y','split')]
cuts=np.arange(.10,.71,.02).round(2)
def choose(y,mask,k,rng):
    return rng.permutation(np.concatenate([rng.choice(np.flatnonzero(mask&(y==i)),k,replace=False) for i in range(5)]))
curves=[]
for i in range(10):
    sel=choose(Y,S==1,50,rng)
    z=linkage(X[sel],method='average',metric='cosine')
    curves.append([adjusted_rand_score(Y[sel],fcluster(z,1-c,criterion='distance')) for c in cuts])
cut=float(cuts[np.argmax(np.mean(curves,0))]);print('cut',cut,max(np.mean(curves,0)))
a=np.load('data/words.npz')
X,Y,S,sp=[a[k] for k in ('X','y','split','spk')]
train=np.flatnonzero(S==0)
_,ix=np.unique(X[train],axis=0,return_index=True)
keep=np.zeros(len(Y),bool);keep[train[ix]]=True
test=np.flatnonzero((S==2)&(Y<5))
assert not set(sp[train])&set(sp[test])
assert len(np.unique(X[np.r_[train[ix],test]],axis=0))==len(train[ix])+len(np.unique(X[test],axis=0))
trials=[]
for seed in range(10):
    r=np.random.default_rng(seed+501)
    ids=choose(Y,keep,50,r)
    support=np.stack([r.permutation(ids[Y[ids]==k]) for k in range(5)]).T
    trials.append(dict(unlabeled=ids.tolist(),support=support.tolist()))
test=test[np.random.default_rng(331).permutation(len(test))]
out=dict(trials=trials,test=test.tolist(),cut=cut,classes=['up','down','left','right','stop'],speakers=len(np.unique(sp[test])))
Path('trials.json').write_text(json.dumps(out))
X.astype('<f8').tofile('data/x.bin');Y.astype('u1').tofile('data/y.bin')
