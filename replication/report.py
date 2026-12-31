from math import comb
from pathlib import Path
import numpy as np, pandas as pd, sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def ci(values):
    v=np.asarray(values)
    assert len(v)==50
    return np.round([v.mean(),*np.percentile(np.random.default_rng(1234).choice(v,(5000,len(v))).mean(axis=1),[2.5,97.5])],6)
def scores(tab):
    values=tab.groupby(['seed','code']).error.mean().unstack()
    stats={}
    for bit in [1,2,4,8]:
        stats[bit]=sum((values[s+bit]-values[s])/(4*comb(3,s.bit_count())) for s in range(16) if not s&bit)
    assert np.allclose(sum(stats.values()),values[15]-values[0])
    return values,stats
def report():
    for task in ['rot','twist']:
        if not (root/(task+'.csv')).exists():continue
        tab=pd.read_csv(root/(task+'.csv'))
        print(task,tab.shape)
        print(tab.groupby('code')[['mid','spread','error','memory']].mean().round(6))
        values,stats=scores(tab)
        print('full-replay',ci(values[15]-values[0]))
        for bit,phi in stats.items():
            print('Path','ABHS'[bit.bit_length()-1], 'Shapley',ci(phi),'drop',ci(values[15]-values[15-bit]),'solo',ci(values[bit]-values[0]))
        print('sum solo',(sum(values[b]-values[0] for b in stats)).mean())
        print('S-free',[(b,ci(sum((values[s+b]-values[s])/(3*comb(2,s.bit_count())) for s in range(8) if not s&b))) for b in [1,2,4]])
        print('max err diff protected',np.max(np.abs(tab[tab.code==0].error.to_numpy()-tab[tab.code==16].error.to_numpy())))
    if (root/'freeze.csv').exists():
        f=pd.read_csv(root/'freeze.csv')
        print(f.groupby(['name','weight'])[['error','spread']].mean())
        w=f.groupby(['seed','name','weight']).error.mean().unstack([1,2])
        for a in ['none','A','B','H']:print(a,ci(w[a,1]-w[a,0]))
    if (root/'capacity.csv').exists():
        cap=pd.read_csv(root/'capacity.csv')
        for _,v in cap.groupby(cap.seed>=150):
            a=v.pivot(index='seed',columns='method',values='rmse')
            print(a.describe())
            for k in ['wide','scaled']:print('pool minus',k,ci(a.pool-a[k]),(a.pool<a[k]).sum())
if __name__=='__main__':report()

def validation():
    d=pd.read_csv(root/'holdout.csv')
    print(d.describe().T.to_string())
    w=d.groupby('seed').mean()
    for k in ('c7','c8','c15','ordinary_error'):print(k,'vs replay',ci(w[k]-w.c0))
    print('full minus detached',ci(w.c15-w.c7))
    print('spread ratio >=1',sum(d.normalized_ratio>=1))
if __name__=='__main__' and (root/'holdout.csv').exists():validation()
if __name__=='__main__' and (root/'ambiguity.csv').exists():
    d=pd.read_csv(root/'ambiguity.csv')
    print('Final-stage squared errors',d.groupby('code')[['member','diversity','mse']].mean())
    t=d.merge(pd.read_csv(root/'rot.csv'),on=['seed','query','pair','code'],validate='one_to_one')
    assert len(t)==2400 and np.max(abs(t.mse-t.error**2))<1e-12
if __name__=='__main__' and (root/'linear.csv').exists():
    print('Linear reference',pd.read_csv(root/'linear.csv').test_rmse.mean())
