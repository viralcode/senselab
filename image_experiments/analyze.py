"""Held-out tests. Fit nothing to test labels."""
from train import *
import pandas as pd
out=root/'results'
def adapt(task):
    with np.load(root/'data'/(task+'_ready.npz')) as d:
        T,u,test=d['T'],d['u'],d['test']
    with np.load(out/(task+'_peer11.npz')) as f:p=f['p']
    Z,A=[],[]
    for j in range(0,len(T),256):
        z,a,_=forward(p,T[j:j+256],test[j:j+256],4)
        Z.append(z)
        A.append((a*a).sum(2))
    raw=np.vstack(Z).astype(float)
    energy=np.vstack(A).astype(float)[:,:,None]
    start=raw.mean(1)
    assert np.allclose(start,np.load(out/(task+'_peer11.npy')),atol=2e-6)
    rows=[]
    for lam in (0,.001,.01,.03,.1,.3,1):
        z=raw.copy()
        # Exact per-query head updates, using h^T h as a scalar multiplier.
        for _ in range(12):
            z-=.14*(lam*energy*(z-z.mean(1,keepdims=True))+.05*(z-raw))
        final=z.mean(1)
        correct=final.argmax(1)==u
        old=start.argmax(1)==u
        rows.append(dict(task=task,weight=lam,accuracy=correct.mean(),
            ce=-np.log(soft(final)[np.arange(len(T)),u]).mean(),
            change=(final.argmax(1)!=start.argmax(1)).sum(),
            harm=(old&~correct).sum(),fix=(correct&~old).sum(),
            drift=np.linalg.norm(final-start,axis=1).mean(),
            spread=np.linalg.norm(z-final[:,None,:],axis=2).mean()))
    # Compare against explicit parameter descent for 32 inputs.
    h,p0=forward(p,T[:32],test[:32],4)[1:]
    v=p0.astype(float)
    h=h.astype(float)
    for _ in range(12):
        z1=np.einsum('bkh,bkho->bko',h,v)
        v-=.14*(h[:,:,:,None]*(z1-z1.mean(1,keepdims=True))[:,:,None,:]+.05*(v-p0))
    assert np.max(abs(np.einsum('bkh,bkho->bko',h,v)-z[:32]))<1e-5
    return pd.DataFrame(rows)
def summary(task):
    with np.load(root/'data'/(task+'_ready.npz')) as d:u=d['u']
    a=pd.read_csv(out/(task+'_baselines.csv'))
    b=pd.concat([pd.read_csv(f) for f in sorted(out.glob(task+'_*.csv')) if 'baselines' not in f.name and ('peer' in f.name or 'own' in f.name)])
    print(b.groupby(['mode','epoch']).accuracy.agg(['mean','min','max']))
    print(a.groupby('mode').accuracy.mean())
    def predictions(name):
        return np.stack([np.load(out/(task+'_'+name+str(s)+'.npy')).argmax(1)==u for s in [11,22,33]])
    peer=predictions('peer')
    for name in ['own','shared','knn16','knn3','knn5']:
        other=(np.load(out/(task+'_'+name+'.npy')).argmax(1)==u)[None,:] if name.startswith('knn') else predictions(name)
        delta=peer.mean(0)-other.mean(0)
        rng=np.random.default_rng(812)
        boot=np.concatenate([rng.choice(delta,(100,len(u))).mean(1) for _ in range(50)])
        print('peer minus',name,100*delta.mean(),100*np.percentile(boot,[2.5,97.5]))
    return pd.concat([a,b[b.epoch==36][a.columns]])
if __name__=='__main__':
    tasks=['mnist','fashion']
    df=pd.concat([adapt(t) for t in tasks])
    print(df.to_string(index=False))
    df.to_csv(out/'adapt.csv',index=False)
    if '--adapt' not in sys.argv:
        pd.concat([summary(t) for t in tasks]).to_csv(out/'summary.csv',index=False)
