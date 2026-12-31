"""Separate supervised cue-selection experiment. No calibration label trains a link."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from memory import Memory,soft
from run import setup,root
def evidence(z):
    p=soft(z)
    top=np.sort(p)[:,-2:]
    return np.column_stack([top[:,-1],top[:,1]-top[:,0],-(p*np.log(p+1e-10)).sum(1)])
def features(a,v):
    z=np.log(a+1e-6)
    return np.column_stack([evidence(z),evidence(v),np.sum(a*soft(v),axis=1)])
def cases(a,clean,masked,y,rng):
    # For each image use one clean and one masked view, and correct and wrong recordings.
    wrong=np.array([rng.choice(np.flatnonzero(y!=k)) for k in y])
    aa=np.concatenate([a,a[wrong],a,a[wrong]])
    vv=np.concatenate([clean,clean,masked,masked])
    truth=np.tile(y,4)
    ap=aa.argmax(1)
    vp=vv.argmax(1)
    return dict(feat=features(aa,vv),vision=vp,sound=ap,truth=truth,
        fixed=(vv+np.log(aa+1e-6)).argmax(1),
        confidence=np.where(aa.max(1)>soft(vv).max(1),ap,vp),
        sample_weight=np.repeat([.8,.2,.8,.2],len(y)))
def run(data,h,seed):
    y,X,s,labels,pool=[data[k] for k in ['y','X','s','labels','pool']]
    speakers=np.unique(s)
    test=np.flatnonzero(s==speakers[h])
    val=np.flatnonzero(s==speakers[(h+1)%6])
    ids,images,pos=setup(y,s,labels,h,seed)
    keep=~np.isin(ids,val)
    ids,images=ids[keep],images[keep]
    assert len(ids)==2000 and not np.intersect1d(ids,np.r_[test,val]).size
    learner=Memory(seed=seed+1000*h)
    for n in [10,50,250,1000,2000]:
        sel=slice(learner.n,n)
        learner.extend(X[ids[sel]],pool[images[sel]])
        learner.tune()
    def block(idx,rng):return cases(learner.predict(X[idx]),data['clean'][idx],data['masked'][idx],y[idx],rng)
    ref=block(val,np.random.default_rng(1921+h))
    # The calibration speaker provides outcome feedback when only one cue is right.
    aok=ref['sound']==ref['truth']
    vok=ref['vision']==ref['truth']
    use=aok^vok
    model=LogisticRegression(C=1.,max_iter=1000)
    model.fit(ref['feat'][use],aok[use],sample_weight=ref['sample_weight'][use])
    q=block(test,np.random.default_rng(31415+h))
    choice=model.predict(q['feat'])
    q['gate']=np.where(choice,q['sound'],q['vision'])
    df=pd.DataFrame({k:q[k] for k in ['truth','vision','sound','fixed','confidence','gate']})
    df['weight']=q['sample_weight']
    df['speaker']=speakers[h]
    df['calibration']=speakers[(h+1)%6]
    df['seed']=seed
    df['recording']=np.tile(test,4)
    df['chose_audio']=choice
    df['case']=np.repeat(['clear','clear_conflict','masked','masked_conflict'],len(test))
    return df
if __name__=='__main__':
    with np.load(root/'cache'/'features.npz') as f:d=dict(f)
    parts=[run(d,h,seed) for seed in (11,22,33) for h in range(6)]
    df=pd.concat(parts,ignore_index=True)
    df.to_csv(root/'results'/'trust.csv',index=False)
    ok=df[['vision','sound','fixed','confidence','gate']].eq(df.truth,axis=0)
    print(ok.groupby(df['case']).mean())
    print('80/20 weighted mixture',np.average(ok,axis=0,weights=df.weight))
    print('Audio choice',df.groupby('case').chose_audio.mean())
