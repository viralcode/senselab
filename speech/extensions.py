import json,numpy as np,csv
from pathlib import Path
a=json.load(open('split.json'));v=a['validation'];n=a['train'];t=a['test']
y=np.fromfile('data/y',dtype='u1')[n+v:]
rows=list(csv.DictReader(open('predictions.csv')))[v:]
sp=np.unique([r['speaker'] for r in rows],return_inverse=True)[1]
rng=np.random.default_rng(81)
samples=rng.integers(0,max(sp)+1,(10000,max(sp)+1))
den=np.bincount(sp)[samples].sum(1)
def ci(d):
    bs=np.bincount(sp,weights=d)[samples].sum(1)/den
    return [round(float(i),3) for i in 100*np.array([d.mean(),*np.percentile(bs,[2.5,97.5])])]
keys=['beliefs2','transformer','hybrid_transformer','dense','hybrid_dense','vote']
p={k:np.fromfile('data/'+k+'.bin').reshape(-1,10)[v:] for k in keys}
q={k:(s.argmax(1)==y).astype(float) for k,s in p.items()}
comparisons={k:ci(q['hybrid_transformer']-q[k]) for k in keys if k!='hybrid_transformer'}
c=np.load('claim-scores.npz')
target=np.eye(10)[y]
def balanced(x):
    right=(x==target)
    return (right[np.arange(t),y]+right[target==0].reshape(t,9).mean(1))/2
paired=c['paired'][v:]
for k,val in [('support',c['support'][v:]>=.5),('thresholded_base',p['beliefs2']>=json.load(open('claims.json'))['threshold'])]:
    comparisons['paired_minus_'+k]=ci(balanced(paired>=.5)-balanced(val))
unc=(paired>.35)&(paired<.65)
comparisons['uncertain_true']=int(unc[target==1].sum())
comparisons['uncertain_false']=int(unc[target==0].sum())
print(comparisons)
Path('paired-comparisons.json').write_text(json.dumps(comparisons,indent=2))
np.savez_compressed('extra-predictions.npz',**p,y=y)
