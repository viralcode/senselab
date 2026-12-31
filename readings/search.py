"""Use the all-data refit to find candidate continuations in selected works."""
import argparse
from model import *
def search(prompt,works):
 rows=data()
 m=dict(np.load('linked.npz',allow_pickle=False))
 tf=vec().set_params(vocabulary={str(w):i for i,w in enumerate(m['terms'])})
 tf.idf_=m['idf']
 a=tf.transform([r[4] for r in rows]);d=tf.transform([r[5] for r in rows])
 q=tf.transform([prompt])
 if not q.nnz:raise SystemExit('No recognized content words. Try a longer English phrase.')
 z=normalize(q@m['components'].T);y=normalize(d@m['components'].T)
 ix,w=peers(q,a)
 print('Closest training openings:',', '.join(f'{rows[i][0]} #{i}' for i in ix[0]))
 prior=graph(ix,w,len(rows),False,'linked')@embedding(m,m['x'])
 # Equivalent to features() for one query against the entire index.
 pro=d.multiply(q).tocsr()
 inp=np.stack([np.asarray(pro.sum(1)).ravel(),np.diff(pro.indptr),pro.max(axis=1).toarray().ravel(),(y@z.T).ravel(),np.log1p(np.diff(d.indptr))],axis=1).astype(F)
 values=score(inp[None,:,:],prior,y,np.arange(len(rows))[None,:],m)[0]
 for k in works or list(dict.fromkeys(r[0] for r in rows)):
  idx=np.array([i for i,s in enumerate(rows) if s[0]==k])
  if not len(idx):print('Unknown work',k);continue
  best=idx[values[idx].argmax()]
  print(k,'#'+str(best),*rows[best][1:4],round(float(values[best]),3))
  print(rows[best][5])
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('prompt');p.add_argument('works',nargs='*')
 args=p.parse_args();search(args.prompt,args.works)
