"""Cache fixed audio embeddings and fixed vision scores. No model is fitted here."""
from pathlib import Path
import numpy as np
from dataio import data,root,encode
from train import predict,soft
from senses import recordings,feature,norm
from sklearn.neighbors import NearestNeighbors
def main():
    (root/'cache').mkdir(exist_ok=True)
    (root/'results').mkdir(exist_ok=True)
    wav,y,s,names=recordings()
    X=norm(np.stack([feature(w) for w in wav]))
    x,labels,testx,testy=data('mnist')
    with np.load(root/'results'/'mnist_peer11.npz') as f:
        p,keys,mu,pc=[f[k] for k in ('p','X','mean','components')]
    nn=NearestNeighbors(n_neighbors=16,algorithm='brute').fit(keys)
    ready=root/'data'/'mnist_ready.npz'
    if ready.exists():
        with np.load(ready) as f:
            assert np.allclose(f['X'],keys,atol=1e-5)
            ids=f['ids']
    else:ids=nn.kneighbors(keys,return_distance=False)
    print('Predicting candidate images',flush=True)
    pool=soft(predict(p,keys,ids)).astype('d')
    rng=np.random.default_rng(731)
    idx=np.empty(len(y),int)
    for c in range(10):
        idx[y==c]=rng.choice(np.where(testy==c)[0],(y==c).sum(),replace=False)
    assert len(set(idx))==3000 and np.all(testy[idx]==y)
    def vision(images):
        v=encode(images,mu,pc)
        return predict(p,v,nn.kneighbors(v,return_distance=False)).astype('d')
    clean=vision(testx[idx])
    masked=testx[idx].copy()
    masked[:,9:19,:]=0
    z=vision(masked)
    # Same conflicting cues as the original experiment.
    for c in range(10):rng.choice(np.where(labels==c)[0],25,replace=False)
    wrong=np.empty(len(y),int)
    for sp in np.unique(s):
        for c in range(10):
            wrong[(s==sp)&(y==c)]=rng.permutation(np.where((s==sp)&(y==(c+1)%10))[0])
    print('Vision accuracy',np.mean(clean.argmax(1)==y),np.mean(z.argmax(1)==y))
    np.savez_compressed(root/'cache'/'features.npz',X=X,y=y,s=s,labels=labels,pool=pool,idx=idx,clean=clean,masked=z,wrong=wrong)
if __name__=='__main__':main()
