from run import root,SIZES
from memory import soft,Memory
import numpy as np, pandas as pd
from dataio import data
def trials():
    # Three fresh test images per recording. One match, two distractors. No repeats.
    with np.load(root/'cache'/'features.npz') as f:
        y,s,idx=[f[k] for k in ('y','s','idx')]
    testy=data('mnist')[3]
    rng=np.random.default_rng(171)
    labels=np.zeros((len(y),3),int)
    # Sample without replacement from an available pool, forbidding duplicate labels.
    remaining=np.setdiff1d(np.arange(len(testy)),idx)
    available=[list(rng.permutation(remaining[testy[remaining]==c])) for c in range(10)]
    ids=np.empty_like(labels)
    ids[:,0]=idx
    for r in rng.permutation(len(idx)):
        candidates=[c for c in range(10) if c!=y[r]]
        lengths=np.array([len(available[c]) for c in candidates])
        for j,c in enumerate(rng.choice(candidates,2,p=lengths/lengths.sum(),replace=False)):
            ids[r,j+1]=available[c].pop()
    assert np.all(np.diff(np.sort(testy[ids],1),axis=1)>0)
    order=np.argsort(rng.random(ids.shape),axis=1)
    pos=(order==0).argmax(1)
    ids=np.take_along_axis(ids,order,axis=1)
    assert len(set(ids.ravel()))==9000
    assert np.all(testy[ids[np.arange(len(y)),pos]]==y)
    z=soft(np.load(root/'results'/'mnist_peer11.npy')[ids].reshape(-1,10)).reshape(len(y),3,10)
    np.savez_compressed(root/'cache'/'trials.npz',ids=ids,pos=pos,z=z)
def analyze():
    with np.load(root/'cache'/'features.npz') as f:d=dict(f)
    with np.load(root/'cache'/'trials.npz') as f:ids,pos,z=f['ids'],f['pos'],f['z']
    frames=[]
    for seed in [11,22,33]:
        df=pd.read_csv(root/'results'/('folds%d.csv'%seed))
        with np.load(root/'results'/('scores%d.npz'%seed)) as o:
            for n in SIZES:
                for method in ['learned','pointed','uniform','shuffled','vote']:
                    val=o[method+str(n)]
                    choices=np.einsum('nkc,nc->nk',z,val).argmax(1)
                    for sp in np.unique(d['s']):
                        test=d['s']==sp
                        mask=(df.shots==n)&(df.speaker==sp)
                        df.loc[mask,'match_'+method]=np.mean(choices[test]==pos[test])
                        assert abs(df.loc[mask,method].iloc[0]-np.mean(val[test].argmax(1)==d['y'][test]))<1e-8
        frames.append(df)
    allrows=pd.concat(frames)
    allrows.to_csv(root/'results'/'metrics.csv',index=False)
    m=allrows.groupby('shots').mean(numeric_only=True).drop(columns='seed')
    m.to_csv(root/'results'/'summary.csv')
    print(m.round(4).T.to_string())
    print(allrows[allrows.shots==250].groupby('speaker').mean(numeric_only=True)[['learned','pointed','match_learned','match_vote']])
    with np.load(root/'results'/'scores11.npz') as scores:
        for h in range(6):
            learner=Memory.load(root/'results'/('fold%d.npz'%h))
            idx=np.where(d['s']==np.unique(d['s'])[h])[0]
            assert np.allclose(scores['learned250'][idx],learner.predict(d['X'][idx]))
    tr=pd.read_csv(root/'results'/'trust.csv')
    ok=tr[['vision','sound','fixed','confidence','gate']].eq(tr.truth,axis=0)
    print(ok.groupby(tr['case']).mean())
    print('Weighted for 80% correct audio, half masked',np.average(ok,axis=0,weights=tr.weight))
if __name__=='__main__':
    if not (root/'cache'/'trials.npz').exists():trials()
    analyze()
