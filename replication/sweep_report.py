from report import *
d=pd.read_csv(root/'strength.csv')
assert len(d)==12600
for task,table in d.groupby(d.seed>=150):
    print('twists' if task else 'rotations')
    for beta,v in table.groupby('beta'):
        print('beta',beta)
        w=v.groupby(['seed','weight']).error.mean().unstack()
        for k in w.columns:
            print(k,round(w[k].mean(),6),ci(w[k]-w[0]),'member',round(v[v.weight==k].member.mean(),6))
        if beta==0:
            raw=pd.read_csv(root/('twist.csv' if task else 'rot.csv'))
            for code in (0,15):
                p=raw[(raw.code==code)&(raw['query']==0)].groupby('seed').error.mean()
                assert np.allclose(w[code//15],p)
a=pd.read_csv(root/'confirm.csv').groupby(['seed','weight']).error.mean().unstack()
print('Fresh twists',a.mean())
print('Fresh twists paired vs zero',ci(a[.03]-a[0]),ci(a[1]-a[0]))
