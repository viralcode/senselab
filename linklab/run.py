"""Build weakly labelled scenes, then compare equal-support controls."""
from pathlib import Path
import numpy as np, pandas as pd
from memory import Memory,neighbors,soft
root=Path(__file__).resolve().parent
SIZES=(1,5,25,100,250)
def setup(y,s,labels,held,seed):
    # Ground truth is used here by the simulator, never as a learner argument.
    rng=np.random.default_rng(100*seed+held)
    speakers=np.delete(np.unique(s),held)
    support=np.empty((250,10),int)
    for c in range(10):
        parts=[rng.permutation(np.where((s==sp)&(y==c))[0]) for sp in speakers]
        support[:,c]=np.stack(parts,axis=1)[:,rng.permutation(5)].ravel()
    support=np.stack([rng.permutation(row) for row in support]).ravel()
    candidates=np.array([rng.permutation([c,*rng.choice(np.delete(np.arange(10),c),2,replace=False)]) for c in y[support]])
    target=np.argmax(candidates==y[support,None],axis=1)
    ids=np.zeros_like(candidates)
    for c in range(10):
        ids[candidates==c]=rng.choice(np.where(labels==c)[0],(candidates==c).sum(),replace=False)
    assert len(set(support))==2500 and len(set(ids.ravel()))==7500
    return support,ids,target
def fold(data,held,seed):
    X,y,s,labels,pool=[data[k] for k in ['X','y','s','labels','pool']]
    test=np.flatnonzero(s==np.unique(s)[held])
    train,ids,pos=setup(y,s,labels,held,seed)
    assert not np.intersect1d(test,train).size
    learner=Memory(seed=seed+held*1000)
    null=Memory(seed=seed+held*1000)
    rng=np.random.default_rng(5000+100*seed+held)
    rows=[]
    snapshots=[]
    for n in SIZES:
        stop=n*10
        new=train[learner.n:stop]
        bags=pool[ids[learner.n:stop]]
        learner.extend(X[new],bags)
        null.extend(X[new],bags[rng.permutation(len(new))])
        A=neighbors(X[test],learner.x)
        old=learner.weights()[0].copy()
        learner.tune()
        null.tune()
        w=learner.weights()[0]
        uniform=learner.q.mean(1)
        # A simple non-neural reference. Score each candidate by nearby votes.
        scores=(learner.q*(learner.A@uniform)[:,None,:]).sum(2)
        top=np.argmax(scores,axis=1)
        ix=np.arange(stop)
        variants=dict(uniform=uniform,vote=learner.q[ix,top],
           learned=learner.values(),shuffled=null.values(),pointed=learner.q[ix,pos[:stop]])
        result={name:A@v for name,v in variants.items()}
        def acc(z):return (z.argmax(1)==y[test]).mean()
        rows.append(dict(seed=seed,speaker=s[test[0]],shots=n,
            **{name:acc(z) for name,z in result.items()},
            link=(w.argmax(1)==pos[:stop]).mean(),vote_link=(top==pos[:stop]).mean(),
            correct_mass=w[ix,pos[:stop]].mean(),before_mass=old[ix,pos[:stop]].mean(),
            old_link=(w[:stop-10*max(n-1,0)].argmax(1)==pos[:10]).mean(),
            masked=(data['masked'][test].argmax(1)==y[test]).mean(),
            combined=((data['masked'][test]+np.log(result['learned']+1e-6)).argmax(1)==y[test]).mean()))
        if seed==11:
            snapshots.append(w.copy())
            if n==250:
                learner.save(root/'results'/('fold'+str(held)+'.npz'))
                np.savez_compressed(root/'results'/('trace'+str(held)+'.npz'),train=train,ids=ids,pos=pos,
                    test=test,**{'w'+str(k):v for k,v in zip(SIZES,snapshots)})
        yield rows[-1],test,result
def run(seed):
    with np.load(root/'cache'/'features.npz') as f:data=dict(f)
    out={n:{} for n in SIZES}
    rows=[]
    for h in range(6):
        for rec,test,pred in fold(data,h,seed):
            rows.append(rec)
            for name,z in pred.items():
                out[rec['shots']].setdefault(name,np.zeros((3000,10)))[test]=z
    for n,d in out.items():
        assert all(np.allclose(a.sum(axis=1),1,atol=1e-5) for a in d.values())
    np.savez_compressed(root/'results'/('scores'+str(seed)+'.npz'),**{k+str(n):v for n,a in out.items() for k,v in a.items()})
    df=pd.DataFrame(rows)
    df.to_csv(root/'results'/('folds'+str(seed)+'.csv'),index=False)
    print(df.groupby('shots').mean(numeric_only=True).round(4).to_string(),flush=True)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]))
