"""Descriptive paired uncertainty. Resample held-out text blocks within each work."""
from model import *
r=data();key=np.array([x[0] for x in r])
audit=dict(np.load('audit.npz'));audit.update(dict(np.load('within.npz')))
te=audit.pop('test');c=audit.pop('choices')
tr,idx=split(key)
assert np.array_equal(idx,te) and not np.intersect1d(te,tr).size
assert np.all(key[te,None]==key[c]) and np.all((c==te[:,None]).sum(1)==1)
assert np.all(np.diff(np.sort(c,axis=1),axis=1)>0)
assert np.isin(c,te).all()
for col in [4,5]:
 trainset={r[i][col].lower() for i in tr}
 print('test halves also seen on training side',col,sum(r[i][col].lower() in trainset for i in te))
print("Group  n  TF-IDF  LSA  Shared  Isolated  Pool  Within  Linked   (percent)")
methods='tfidf lsa shared isolated pool within linked'.split()
blocks=[]
for k in np.unique(key):
 ix=np.flatnonzero(key==k)
 subset=set(te[key[te]==k])
 b=[np.searchsorted(te,x) for x in np.array_split(ix,max(5,len(ix)//10)) if x[0] in subset]
 blocks.append(b)
assert sum(len(x) for b in blocks for x in b)==len(te)
for cut in (1,5):
 perf={m:np.mean([a<=cut for name,a in audit.items() if name.startswith(m)],axis=0) for m in methods}
 print('Top',cut)
 for k in ['ALL']+list(dict.fromkeys(key)):
  ix=np.arange(len(te)) if k=='ALL' else np.flatnonzero(key[te]==k)
  print(k,len(ix),*(f'{100*p[ix].mean():.3f}' for p in perf.values()))
 print('macro',*(round(100*np.mean([p[key[te]==k].mean() for k in np.unique(key)]),3) for p in perf.values()))
 rng=np.random.default_rng(792)
 names=['shared','isolated','pool','within']
 delta=np.stack([perf['linked']-perf[m] for m in names],axis=1)
 n=4000;sums=np.zeros((n,len(names)+1))
 for b in blocks:
  x=np.array([[*delta[ix].sum(0),len(ix)] for ix in b])
  draws=rng.integers(len(b),size=(n,len(b)))
  sums+=x[draws].sum(1)
 for name,v,ci in zip(names,delta.mean(0)*100,np.percentile(sums[:,:-1]*100/sums[:,[-1]],[2.5,97.5],axis=0).T):
  print('linked less',name,round(float(v),3),np.round(ci,3))
